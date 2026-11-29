//! Delete rows, compact the table and clean up old versions.

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{ArrayRef, AsArray, Float64Array, Int64Array};
use arrow::datatypes::{Field, Int64Type, Schema};
use futures::stream;
use lance::Dataset;
use lance_nd::datafusion::functions::core::expr_fn::get_field;
use lance_nd::datafusion::logical_expr::{col, lit};
use lance_nd::{
    CompactOptions, NdWriter, WriteOptions, cleanup_old_versions, compact, delete, delete_expr,
    scan,
};
use nd_arrow_array::{Attributes, Dimensions, NdArrowArray, NdRecordBatch};

fn variable(name: &str, array: ArrayRef) -> (Field, NdArrowArray) {
    let dims = Dimensions::try_new([(format!("{name}_dim"), array.len())]).unwrap();
    let field = Field::new(name, array.data_type().clone(), true);
    (field, NdArrowArray::try_new(array, dims).unwrap())
}

/// Row `id` with the global attribute `id = r<id>`. Even rows have a large
/// `temp` with units `degF` in rows divisible by 4, else `degC`.
fn row(id: i64) -> NdRecordBatch {
    let mut variables = vec![variable("id", Arc::new(Int64Array::from(vec![id])))];
    if id % 2 == 0 {
        let values = Float64Array::from_iter_values((0..5000).map(|i| (id * 10_000 + i) as f64));
        let (field, temp) = variable("temp", Arc::new(values));
        let units = if id % 4 == 0 { "degF" } else { "degC" };
        variables.push((
            field,
            temp.with_attributes(Attributes::new().with("units", units)),
        ));
    }
    let (fields, arrays): (Vec<_>, Vec<_>) = variables.into_iter().unzip();
    NdRecordBatch::try_new_inferred(Arc::new(Schema::new(fields)), arrays)
        .unwrap()
        .with_attributes(Attributes::new().with("id", format!("r{id}")))
}

/// A table of `rows` rows, one fragment per row.
async fn table(dir: &tempfile::TempDir, rows: i64, stats: bool) -> Dataset {
    let uri = dir.path().join("table.lance").to_str().unwrap().to_string();
    let options = WriteOptions {
        stats,
        max_rows_per_group: 1,
        target_fragment_bytes: 1,
        ..Default::default()
    };
    let mut writer = NdWriter::create(&uri, &options).await.unwrap();
    writer
        .write(stream::iter((0..rows).map(|id| Ok(row(id)))))
        .await
        .unwrap();
    writer.finish().await.unwrap()
}

async fn ids(dataset: &Dataset) -> Vec<i64> {
    let rows = scan(dataset).try_collect().await.unwrap();
    rows.iter()
        .map(|row| {
            let id = row.column_by_name("id").expect("an id");
            id.values().as_primitive::<Int64Type>().value(0)
        })
        .collect()
}

/// The ids of the rows in order: a compaction does not keep the row order.
async fn sorted_ids(dataset: &Dataset) -> Vec<i64> {
    let mut ids = ids(dataset).await;
    ids.sort_unstable();
    ids
}

#[tokio::test]
async fn delete_by_global_attribute() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 4, false).await;
    let version = dataset.version().version;
    let deleted = delete(&mut dataset, "__global_attrs__.id = 'r1'")
        .await
        .unwrap();
    assert_eq!(deleted, 1);
    assert_eq!(ids(&dataset).await, [0, 2, 3]);
    assert!(dataset.version().version > version);
    let reopened = Dataset::open(dataset.uri()).await.unwrap();
    assert_eq!(ids(&reopened).await, [0, 2, 3]);
}

#[tokio::test]
async fn delete_expr_by_variable_attribute() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 6, false).await;
    let units = get_field(get_field(col("temp"), "attrs"), "units");
    let deleted = delete_expr(&mut dataset, units.eq(lit("degF")))
        .await
        .unwrap();
    assert_eq!(deleted, 2);
    assert_eq!(ids(&dataset).await, [1, 2, 3, 5]);
}

#[tokio::test]
async fn delete_without_match() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 3, false).await;
    let deleted = delete(&mut dataset, "__global_attrs__.id = 'nope'")
        .await
        .unwrap();
    assert_eq!(deleted, 0);
    assert_eq!(ids(&dataset).await, [0, 1, 2]);
}

#[tokio::test]
async fn bad_predicate_fails() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 3, false).await;
    assert!(delete(&mut dataset, "nope = 1").await.is_err());
    assert_eq!(ids(&dataset).await, [0, 1, 2]);
}

#[tokio::test]
async fn compact_merges_fragments_and_drops_deleted_rows() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 12, true).await;
    assert_eq!(dataset.get_fragments().len(), 12);
    delete(&mut dataset, "__global_attrs__.id IN ('r3', 'r4', 'r7')")
        .await
        .unwrap();
    // Lance drops a fragment when each of its rows is deleted.
    assert_eq!(dataset.get_fragments().len(), 9);
    let mut expected: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();

    let metrics = compact(&mut dataset, &CompactOptions::default())
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 9);
    // The rows without `temp` fall within the group of the rows with it.
    assert_eq!(dataset.get_fragments().len(), 1);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 0);
    let mut rows: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    let key = |row: &NdRecordBatch| format!("{:?}", row.attributes());
    rows.sort_by_key(key);
    expected.sort_by_key(key);
    assert_eq!(rows.len(), expected.len());
    for (row, want) in rows.iter().zip(&expected) {
        assert_eq!(row.schema(), want.schema());
        assert_eq!(row.columns(), want.columns());
        assert_eq!(row.attributes(), want.attributes());
    }

    // The stats still prune after the compaction.
    let filter = get_field(col("temp"), "values").gt(lit(100_000.0));
    let pruned = scan(&dataset)
        .filter_expr(filter)
        .try_collect()
        .await
        .unwrap();
    let pruned: Vec<i64> = pruned
        .iter()
        .map(|row| {
            row.column_by_name("id")
                .unwrap()
                .values()
                .as_primitive::<Int64Type>()
                .value(0)
        })
        .collect();
    assert_eq!(pruned, [10]);
}

#[tokio::test]
async fn compact_merges_a_large_variable_with_nulls_and_gaps() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("table.lance").to_str().unwrap().to_string();
    let options = WriteOptions {
        max_rows_per_group: 1,
        target_fragment_bytes: 1,
        ..Default::default()
    };
    // Each tenth row lacks `psal`, the others hold 100,000 values with nulls.
    let rows = (0..40i64).map(|id| {
        let mut variables = vec![variable("id", Arc::new(Int64Array::from(vec![id])))];
        if id % 10 != 0 {
            let values = (0..100_000).map(|i| (i % 7 != 0).then_some((id * i) as f32));
            let array: ArrayRef = Arc::new(arrow::array::Float32Array::from_iter(values));
            variables.push(variable("psal", array));
        }
        let (fields, arrays): (Vec<_>, Vec<_>) = variables.into_iter().unzip();
        Ok(NdRecordBatch::try_new_inferred(Arc::new(Schema::new(fields)), arrays).unwrap())
    });
    let mut writer = NdWriter::create(&uri, &options).await.unwrap();
    writer.write(stream::iter(rows)).await.unwrap();
    let mut dataset = writer.finish().await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 40);
    let expected: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();

    compact(&mut dataset, &CompactOptions::default())
        .await
        .unwrap();
    // Lance 14 cannot read this back from a fragment of many small batches.
    assert_eq!(dataset.get_fragments().len(), 1);
    let rows: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    assert_eq!(rows.len(), expected.len());
    for (row, want) in rows.iter().zip(&expected) {
        assert_eq!(row.schema(), want.schema());
        assert_eq!(row.columns(), want.columns());
    }
}

#[tokio::test]
async fn compact_splits_a_large_fragment_by_size() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("table.lance").to_str().unwrap().to_string();
    let mut writer = NdWriter::create(&uri, &WriteOptions::default())
        .await
        .unwrap();
    // Rows of one kind: each has `temp`, so the writer makes one fragment.
    writer
        .write(stream::iter((0..12).map(|id| Ok(row(2 * id)))))
        .await
        .unwrap();
    let mut dataset = writer.finish().await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    let expected: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();

    // Far below the size of one row: each row becomes a fragment.
    let options = CompactOptions {
        target_fragment_bytes: 16,
        small_fragment_bytes: 8,
        ..Default::default()
    };
    let metrics = compact(&mut dataset, &options).await.unwrap();
    assert_eq!(metrics.fragments_removed, 1);
    assert_eq!(dataset.get_fragments().len(), 12);
    let rows: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    assert_eq!(rows.len(), expected.len());
    for (row, want) in rows.iter().zip(&expected) {
        assert_eq!(row.columns(), want.columns());
        assert_eq!(row.attributes(), want.attributes());
    }
}

#[tokio::test]
async fn compact_keeps_fragments_near_the_target() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 12, false).await;
    let options = CompactOptions {
        target_fragment_bytes: 1,
        small_fragment_bytes: 0,
        ..Default::default()
    };
    let metrics = compact(&mut dataset, &options).await.unwrap();
    assert_eq!(metrics.fragments_removed, 0);
    assert_eq!(dataset.get_fragments().len(), 12);
}

#[tokio::test]
async fn cleanup_removes_old_versions() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 6, false).await;
    delete(&mut dataset, "__global_attrs__.id = 'r0'")
        .await
        .unwrap();
    compact(&mut dataset, &CompactOptions::default())
        .await
        .unwrap();
    let stats = cleanup_old_versions(&dataset, Duration::ZERO)
        .await
        .unwrap();
    assert!(stats.old_versions > 0, "{stats:?}");
    assert!(stats.bytes_removed > 0, "{stats:?}");
    assert_eq!(sorted_ids(&dataset).await, [1, 2, 3, 4, 5]);
    let reopened = Dataset::open(dataset.uri()).await.unwrap();
    assert_eq!(sorted_ids(&reopened).await, [1, 2, 3, 4, 5]);
}

#[tokio::test]
async fn compact_rewrites_a_fragment_with_deleted_rows() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("table.lance").to_str().unwrap().to_string();
    let mut writer = NdWriter::create(&uri, &WriteOptions::default())
        .await
        .unwrap();
    // Rows of one kind: each has `temp`, so the writer makes one fragment.
    writer
        .write(stream::iter((0..8).map(|id| Ok(row(2 * id)))))
        .await
        .unwrap();
    let mut dataset = writer.finish().await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 1);
    delete(&mut dataset, "__global_attrs__.id IN ('r4', 'r10')")
        .await
        .unwrap();
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 2);

    let metrics = compact(&mut dataset, &CompactOptions::default())
        .await
        .unwrap();
    assert_eq!(metrics.fragments_removed, 1);
    assert_eq!(dataset.get_fragments().len(), 1);
    assert_eq!(dataset.count_deleted_rows().await.unwrap(), 0);
    assert_eq!(ids(&dataset).await, [0, 2, 6, 8, 12, 14]);
}

#[tokio::test]
async fn delete_by_value() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 4, false).await;
    let deleted = delete(&mut dataset, "array_has(temp.values, 20001.0)")
        .await
        .unwrap();
    assert_eq!(deleted, 1);
    assert_eq!(ids(&dataset).await, [0, 1, 3]);
}

/// Row `id` of variable family `family`: 100 variables of one value each,
/// which no other family has.
fn family_row(id: i64, family: i64) -> NdRecordBatch {
    let (fields, arrays): (Vec<_>, Vec<_>) = (0..100)
        .map(|j| {
            let values = Int64Array::from(vec![id * 1000 + j]);
            variable(&format!("f{family}_v{j}"), Arc::new(values))
        })
        .unzip();
    NdRecordBatch::try_new_inferred(Arc::new(Schema::new(fields)), arrays)
        .unwrap()
        .with_attributes(Attributes::new().with("id", format!("r{id}")))
}

/// The top-level column names of each fragment.
fn fragment_columns(dataset: &Dataset) -> Vec<std::collections::HashSet<String>> {
    fn ids(field: &lance_core::datatypes::Field, out: &mut Vec<i32>) {
        out.push(field.id);
        field.children.iter().for_each(|child| ids(child, out));
    }
    let mut owner = std::collections::HashMap::new();
    for field in &dataset.schema().fields {
        let mut all = Vec::new();
        ids(field, &mut all);
        for id in all {
            owner.insert(id, field.name.clone());
        }
    }
    dataset
        .get_fragments()
        .iter()
        .map(|fragment| {
            fragment
                .metadata()
                .files
                .iter()
                .flat_map(|file| file.fields.iter())
                .filter_map(|id| owner.get(id).cloned())
                .collect()
        })
        .collect()
}

#[tokio::test]
async fn compact_merges_similar_fragments_from_anywhere() {
    let dir = tempfile::tempdir().unwrap();
    let uri = dir.path().join("table.lance").to_str().unwrap().to_string();
    let options = WriteOptions {
        max_rows_per_group: 1,
        target_fragment_bytes: 1,
        ..Default::default()
    };
    // Six families, two rows each, in turn: no two neighbors are alike.
    let rows: Vec<_> = (0..12).map(|id| Ok(family_row(id, id % 6))).collect();
    let mut writer = NdWriter::create(&uri, &options).await.unwrap();
    writer.write(stream::iter(rows)).await.unwrap();
    let mut dataset = writer.finish().await.unwrap();
    assert_eq!(dataset.get_fragments().len(), 12);
    let mut expected: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();

    let options = CompactOptions::default();
    let metrics = compact(&mut dataset, &options).await.unwrap();
    assert_eq!(metrics.fragments_removed, 12);
    let fragments = fragment_columns(&dataset);
    assert!(
        fragments.len() < 12 && fragments.len() > 1,
        "{} fragments",
        fragments.len()
    );
    for family in 0..6 {
        let holders = fragments
            .iter()
            .filter(|columns| columns.contains(&format!("f{family}_v0")))
            .count();
        assert_eq!(holders, 1, "the rows of family {family} share one fragment");
    }
    // At most 4 times the widest old fragment: 4 families and the attributes.
    assert!(fragments.iter().all(|columns| columns.len() <= 4 * 101));

    let mut rows: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    let key = |row: &NdRecordBatch| format!("{:?}", row.attributes());
    rows.sort_by_key(key);
    expected.sort_by_key(key);
    assert_eq!(rows.len(), expected.len());
    for (row, want) in rows.iter().zip(&expected) {
        assert_eq!(row.columns(), want.columns());
        assert_eq!(row.attributes(), want.attributes());
    }
}

#[tokio::test]
async fn compact_removes_deleted_rows_of_wide_fragments() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table(&dir, 6, false).await;
    delete(&mut dataset, "__global_attrs__.id = 'r2'")
        .await
        .unwrap();
    let options = CompactOptions::default();
    compact(&mut dataset, &options).await.unwrap();
    let mut found = ids(&dataset).await;
    found.sort_unstable();
    assert_eq!(found, [0, 1, 3, 4, 5]);
}
