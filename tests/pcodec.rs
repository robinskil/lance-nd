//! Pcodec for floating point values, Zstandard for integer, time and
//! attribute values, and the Lance file version of a table.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Float32Array, Float64Array, Int32Array, RecordBatchIterator, StringArray,
    TimestampNanosecondArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use futures::stream;
use lance::Dataset;
use lance::dataset::{WriteMode as LanceWriteMode, WriteParams};
use lance_file::version::LanceFileVersion;
use lance_nd::{
    ColumnOptions, CompactOptions, Compression, Error, FORMAT_VERSION, WriteMode, WriteOptions,
    append, column_defaults, compact, encode_rows, scan, set_column_defaults, widen, write,
};
use nd_arrow_array::{Attributes, Dimensions, NdArrowArray, NdRecordBatch};

const COMPRESSION: &str = "lance-encoding:compression";
const LEVEL: &str = "lance-encoding:compression-level";

fn ordered() -> WriteOptions {
    WriteOptions {
        max_open_groups: 1,
        ..Default::default()
    }
}

fn uri(dir: &tempfile::TempDir) -> String {
    dir.path().join("table.lance").to_str().unwrap().to_string()
}

/// One row with a 1-D variable per entry of `variables`, and a string attribute.
fn row(variables: Vec<(&str, ArrayRef)>) -> NdRecordBatch {
    let mut fields = Vec::new();
    let mut arrays = Vec::new();
    for (name, values) in variables {
        let dims = Dimensions::try_new([(format!("{name}_dim"), values.len())]).unwrap();
        fields.push(Field::new(name, values.data_type().clone(), true));
        let attributes = Attributes::new().with("units", "m");
        arrays.push(
            NdArrowArray::try_new(values, dims)
                .unwrap()
                .with_attributes(attributes),
        );
    }
    NdRecordBatch::try_new_inferred(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// A row with the Float64 variable `f` and the Int32 variable `i`.
fn mixed(base: f64) -> NdRecordBatch {
    row(vec![
        (
            "f",
            Arc::new(Float64Array::from_iter_values(
                (0..1000).map(|i| base + i as f64 * 0.25),
            )),
        ),
        ("i", Arc::new(Int32Array::from_iter_values(0..1000))),
    ])
}

fn rows(
    batches: Vec<NdRecordBatch>,
) -> impl futures::Stream<Item = lance_nd::Result<NdRecordBatch>> {
    stream::iter(batches.into_iter().map(Ok))
}

/// The data types and the metadata `key` of the leaf fields of `field`.
fn leaves(field: &Field, key: &str) -> Vec<(DataType, Option<String>)> {
    match field.data_type() {
        DataType::Struct(children) => children.iter().flat_map(|c| leaves(c, key)).collect(),
        DataType::List(item) => leaves(item, key),
        data_type => vec![(data_type.clone(), field.metadata().get(key).cloned())],
    }
}

/// The metadata `key` of the float leaves and of the other leaves of column `name`.
fn split_leaves(
    dataset: &Dataset,
    name: &str,
    key: &str,
) -> (Vec<Option<String>>, Vec<Option<String>>) {
    let schema = Schema::from(dataset.schema());
    let all = leaves(schema.field_with_name(name).unwrap(), key);
    let (floats, others): (Vec<_>, Vec<_>) = all.into_iter().partition(|(t, _)| t.is_floating());
    (
        floats.into_iter().map(|(_, v)| v).collect(),
        others.into_iter().map(|(_, v)| v).collect(),
    )
}

/// The metadata `key` of each leaf of column `name`, by its path, such as
/// `values.item` or `attrs.units`.
fn by_path(dataset: &Dataset, name: &str, key: &str) -> Vec<(String, Option<String>)> {
    fn walk(field: &Field, path: String, key: &str, out: &mut Vec<(String, Option<String>)>) {
        match field.data_type() {
            DataType::Struct(children) => {
                for child in children {
                    let path = match path.is_empty() {
                        true => child.name().clone(),
                        false => format!("{path}.{}", child.name()),
                    };
                    walk(child, path, key, out);
                }
            }
            DataType::List(item) => walk(item, format!("{path}.item"), key, out),
            _ => out.push((path, field.metadata().get(key).cloned())),
        }
    }
    let schema = Schema::from(dataset.schema());
    let mut out = Vec::new();
    walk(
        schema.field_with_name(name).unwrap(),
        String::new(),
        key,
        &mut out,
    );
    out.sort();
    out
}

fn some(codec: &str) -> Option<String> {
    Some(codec.to_string())
}

/// The Lance file version of the table and of each of its data files.
fn file_versions(dataset: &Dataset) -> (String, Vec<String>) {
    let table = dataset
        .manifest()
        .data_storage_format
        .lance_file_format()
        .to_string();
    let files = dataset
        .get_fragments()
        .iter()
        .flat_map(|fragment| fragment.metadata().files.clone())
        .map(|file| format!("{}.{}", file.file_major_version, file.file_minor_version))
        .collect();
    (table, files)
}

fn assert_version(dataset: &Dataset, version: &str) {
    let (table, files) = file_versions(dataset);
    assert_eq!(table, version);
    assert!(!files.is_empty());
    assert!(files.iter().all(|file| file == version), "files: {files:?}");
}

/// A lance-nd table with Lance file version 2.2, one fragment per row.
async fn table_v2_2(dir: &tempfile::TempDir, batches: &[NdRecordBatch]) -> Dataset {
    let batch = encode_rows(batches).unwrap();
    let mut metadata = batch.schema().metadata().clone();
    metadata.insert("lance_nd:format".to_string(), FORMAT_VERSION.to_string());
    let schema = Arc::new(batch.schema().as_ref().clone().with_metadata(metadata));
    let batch = batch.with_schema(schema.clone()).unwrap();
    let params = WriteParams {
        mode: LanceWriteMode::Create,
        data_storage_version: Some(LanceFileVersion::V2_2),
        max_rows_per_file: 1,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    Dataset::write(reader, uri(dir).as_str(), Some(params))
        .await
        .unwrap()
}

#[tokio::test]
async fn new_tables_use_pcodec_for_float_values() {
    let dir = tempfile::tempdir().unwrap();
    let written = vec![mixed(1.0), mixed(2.0)];
    let dataset = write(&uri(&dir), rows(written.clone()), &ordered())
        .await
        .unwrap();

    assert_version(&dataset, "2.3");
    assert_eq!(
        column_defaults(&dataset).unwrap().compression,
        Some(Compression::Pcodec { level: None })
    );
    // Integer, time and attribute leaves get zstd. Lance selects the encoding of strings.
    let expected = |values: &str| {
        vec![
            ("attrs.units".to_string(), some("zstd")),
            ("dim_names.item".to_string(), None),
            ("dim_sizes.item".to_string(), some("zstd")),
            ("values.item".to_string(), some(values)),
        ]
    };
    assert_eq!(by_path(&dataset, "f", COMPRESSION), expected("pcodec"));
    assert_eq!(by_path(&dataset, "i", COMPRESSION), expected("zstd"));

    let read: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    assert_eq!(read.len(), 2);
    for (read, written) in read.iter().zip(&written) {
        for name in ["f", "i"] {
            assert_eq!(
                read.column_by_name(name).unwrap().values(),
                written.column_by_name(name).unwrap().values()
            );
        }
    }
}

#[tokio::test]
async fn strings_and_global_attributes_keep_the_lance_encoding() {
    let dir = tempfile::tempdir().unwrap();
    let mut batch = row(vec![
        ("flag", Arc::new(StringArray::from(vec!["R", "D", "A"]))),
        (
            "time",
            Arc::new(TimestampNanosecondArray::from(vec![0i64, 600, 1200])),
        ),
    ]);
    batch = batch.with_attributes(Attributes::new().with("title", "a").with("count", 3i64));
    let dataset = write(&uri(&dir), rows(vec![batch.clone()]), &ordered())
        .await
        .unwrap();
    let leaves = by_path(&dataset, "flag", COMPRESSION);
    assert!(
        leaves.contains(&("values.item".to_string(), None)),
        "{leaves:?}"
    );
    let leaves = by_path(&dataset, "time", COMPRESSION);
    assert!(
        leaves.contains(&("values.item".to_string(), some("zstd"))),
        "{leaves:?}"
    );
    let global = by_path(&dataset, "__global_attrs__", COMPRESSION);
    assert!(global.contains(&("title".to_string(), None)), "{global:?}");

    let read: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    for name in ["flag", "time"] {
        assert_eq!(
            read[0].column_by_name(name).unwrap().values(),
            batch.column_by_name(name).unwrap().values()
        );
    }
}

#[tokio::test]
async fn pcodec_level_goes_to_float_values_only() {
    let dir = tempfile::tempdir().unwrap();
    let defaults =
        ColumnOptions::default().with_compression(Compression::Pcodec { level: Some(4) });
    let options = WriteOptions {
        column_defaults: Some(defaults.clone()),
        ..ordered()
    };
    let dataset = write(&uri(&dir), rows(vec![mixed(1.0)]), &options)
        .await
        .unwrap();
    assert_eq!(column_defaults(&dataset).unwrap(), defaults);
    let (floats, others) = split_leaves(&dataset, "f", LEVEL);
    assert_eq!(floats, vec![Some("4".to_string())]);
    assert!(others.iter().all(Option::is_none), "{others:?}");
}

#[tokio::test]
async fn an_explicit_compression_wins() {
    let dir = tempfile::tempdir().unwrap();
    let zstd = ColumnOptions::default().with_compression(Compression::Zstd { level: None });
    let options = WriteOptions {
        column_defaults: Some(zstd.clone()),
        column_options: [(
            "i".to_string(),
            ColumnOptions::default().with_compression(Compression::None),
        )]
        .into(),
        ..ordered()
    };
    let dataset = write(&uri(&dir), rows(vec![mixed(1.0)]), &options)
        .await
        .unwrap();
    assert_eq!(column_defaults(&dataset).unwrap(), zstd);
    let (floats, others) = split_leaves(&dataset, "f", COMPRESSION);
    assert!(
        floats
            .iter()
            .chain(&others)
            .all(|v| v.as_deref() == Some("zstd"))
    );
    let (_, others) = split_leaves(&dataset, "i", COMPRESSION);
    assert!(others.iter().all(|v| v.as_deref() == Some("none")));
}

#[tokio::test]
async fn options_without_compression_match_the_stored_default() {
    let dir = tempfile::tempdir().unwrap();
    let options = WriteOptions {
        column_defaults: Some(ColumnOptions::default()),
        mode: WriteMode::Append,
        ..ordered()
    };
    let mut dataset = write(&uri(&dir), rows(vec![mixed(1.0)]), &options)
        .await
        .unwrap();
    append(&mut dataset, rows(vec![mixed(2.0)]), &options)
        .await
        .unwrap();
    assert_eq!(dataset.count_rows(None).await.unwrap(), 2);
}

#[tokio::test]
async fn a_v2_2_table_keeps_its_file_version() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table_v2_2(&dir, &[mixed(1.0), mixed(2.0)]).await;
    assert_eq!(column_defaults(&dataset).unwrap(), ColumnOptions::default());

    append(&mut dataset, rows(vec![mixed(3.0)]), &ordered())
        .await
        .unwrap();
    assert_version(&dataset, "2.2");
    let (floats, _) = split_leaves(&dataset, "f", COMPRESSION);
    assert!(floats.iter().all(Option::is_none), "{floats:?}");

    let stats = compact(&mut dataset, &CompactOptions::default())
        .await
        .unwrap();
    assert!(stats.fragments_removed > 0, "{stats:?}");
    assert_version(&dataset, "2.2");
    assert_eq!(dataset.count_rows(None).await.unwrap(), 3);
}

#[tokio::test]
async fn pcodec_fails_on_a_v2_2_table() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = table_v2_2(&dir, &[mixed(1.0)]).await;
    let pcodec = ColumnOptions::default().with_compression(Compression::Pcodec { level: None });

    let error = set_column_defaults(&mut dataset, &pcodec)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)), "{error}");

    let options = WriteOptions {
        column_options: [("g".to_string(), pcodec)].into(),
        ..ordered()
    };
    let g = row(vec![("g", Arc::new(Float32Array::from(vec![1.0f32])))]);
    let error = append(&mut dataset, rows(vec![g]), &options)
        .await
        .unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)), "{error}");
    assert_eq!(dataset.count_rows(None).await.unwrap(), 1);
}

#[tokio::test]
async fn an_overwrite_moves_the_table_to_v2_3() {
    let dir = tempfile::tempdir().unwrap();
    table_v2_2(&dir, &[mixed(1.0)]).await;
    let options = WriteOptions {
        mode: WriteMode::Overwrite,
        ..ordered()
    };
    let dataset = write(&uri(&dir), rows(vec![mixed(2.0)]), &options)
        .await
        .unwrap();
    assert_version(&dataset, "2.3");
    let (floats, _) = split_leaves(&dataset, "f", COMPRESSION);
    assert_eq!(floats, vec![Some("pcodec".to_string())]);
}

#[tokio::test]
async fn a_widen_to_float_gets_pcodec() {
    let dir = tempfile::tempdir().unwrap();
    let mut dataset = write(&uri(&dir), rows(vec![mixed(1.0)]), &ordered())
        .await
        .unwrap();
    widen(&mut dataset, "i", &DataType::Float64).await.unwrap();
    let leaves = by_path(&dataset, "i", COMPRESSION);
    assert!(
        leaves.contains(&("values.item".to_string(), some("pcodec"))),
        "{leaves:?}"
    );
    assert!(
        leaves.contains(&("attrs.units".to_string(), some("zstd"))),
        "{leaves:?}"
    );
    let read: Vec<NdRecordBatch> = scan(&dataset).try_collect().await.unwrap();
    let expected: ArrayRef = Arc::new(Float64Array::from_iter_values((0..1000).map(f64::from)));
    assert_eq!(read[0].column_by_name("i").unwrap().values(), &expected);
}
