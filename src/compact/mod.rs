//! Compact a table: merge small fragments, split large fragments and
//! remove deleted rows.
//!
//! - [`source`] reads the facts of the fragments from the manifest.
//! - [`plan`] decides which fragments to write again together.
//! - [`rewrite`] streams the rows of one task to new fragments.
//! - [`compact`] runs the tasks and commits them in one table version.

mod plan;
mod rewrite;
mod source;

use std::sync::Arc;

use futures::{StreamExt, stream};
use lance::Dataset;
use lance::dataset::CommitBuilder;
use lance::dataset::transaction::{Operation, RewriteGroup, Transaction};
use lance::table::format::Fragment;
use lance_core::utils::tokio::get_num_compute_intensive_cpus;

use self::plan::{Limits, Piece, plan};
use self::rewrite::{TASK_MEMORY, rewrite};
use self::source::{Sources, bare_manifest};
use crate::error::Result;
use crate::format::{check_format, upgrade_format};

/// What a [`compact`] changed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompactionStats {
    /// Fragments that the compaction replaced.
    pub fragments_removed: usize,
    /// New fragments.
    pub fragments_added: usize,
    /// Data and deletion files that the new version no longer uses.
    pub files_removed: usize,
    /// New data files.
    pub files_added: usize,
}

impl CompactionStats {
    fn of(groups: &[RewriteGroup]) -> Self {
        let mut stats = Self::default();
        for group in groups {
            let files = |f: &Fragment| f.files.len() + usize::from(f.deletion_file.is_some());
            stats.fragments_removed += group.old_fragments.len();
            stats.files_removed += group.old_fragments.iter().map(files).sum::<usize>();
            stats.fragments_added += group.new_fragments.len();
            stats.files_added += group.new_fragments.len();
        }
        stats
    }
}

/// Options for [`compact`].
#[derive(Debug, Clone)]
pub struct CompactOptions {
    /// The size of a fragment on disk that a compaction aims for. A
    /// fragment above twice this size is split. The default is 128 MiB.
    pub target_fragment_bytes: u64,
    /// A fragment whose live rows are below this size on disk is small: a
    /// compaction merges it with the small fragments of its group. Deleted
    /// rows do not count. The default is 64 MiB.
    pub small_fragment_bytes: u64,
    /// A fragment with at least this fraction of deleted rows is rewritten
    /// without them. The default is 0.1. A value above 1 never rewrites a
    /// fragment for its deleted rows.
    pub deleted_fraction: f32,
    /// Two groups with other variables merge only when they have at most
    /// this number of variables together. The default is 64.
    pub max_group_variables: usize,
    /// The memory that all groups in rewrite use together. Each group
    /// streams its rows to a new fragment and holds about two read steps
    /// and a write buffer, so this sets how many groups run at the same
    /// time, at most one per core. The default is 4 GiB.
    pub memory_limit: u64,
}

impl Default for CompactOptions {
    fn default() -> Self {
        Self {
            target_fragment_bytes: 128 << 20,
            small_fragment_bytes: 64 << 20,
            deleted_fraction: 0.1,
            max_group_variables: 64,
            memory_limit: 4 << 30,
        }
    }
}

impl CompactOptions {
    /// The limits of the plan.
    fn limits(&self) -> Limits {
        Limits {
            target: self.target_fragment_bytes.max(1),
            small_bytes: self.small_fragment_bytes,
            deleted_fraction: self.deleted_fraction,
            max_variables: self.max_group_variables,
        }
    }

    /// The number of tasks that rewrite at the same time.
    fn parallel_tasks(&self) -> usize {
        let fit = (self.memory_limit / TASK_MEMORY as u64).max(1);
        fit.min(get_num_compute_intensive_cpus() as u64) as usize
    }
}

/// Merge small fragments, split large fragments and remove deleted rows.
///
/// 1. The small fragments with the same variables are one group. A
///    fragment is small when its live rows are below
///    [`CompactOptions::small_fragment_bytes`] on disk.
/// 2. A group joins a group that holds each of its variables.
/// 3. Two groups that share a variable merge when they have at most
///    [`CompactOptions::max_group_variables`] variables together. The
///    groups that share the most variables merge first.
/// 4. The fragments of each group stream to new fragments of the target
///    size, without their deleted rows.
///
/// A fragment without a fragment to merge with stays as it is. The rows do
/// not keep their order.
///
/// The plan uses the size of each fragment on disk, from the manifest, so
/// it reads no data. Each group of
/// fragments that need work becomes fragments of about the same size, near
/// the target. A row is never split, so a row larger than the target is a
/// fragment on its own. Each group streams its rows to one new fragment at
/// a time, and closes it when its rows reach the target. Groups rewrite in
/// parallel within [`CompactOptions::memory_limit`]. Without work to do, the
/// table keeps its version.
#[tracing::instrument(skip_all, fields(uri = %dataset.uri()), err)]
pub async fn compact(dataset: &mut Dataset, options: &CompactOptions) -> Result<CompactionStats> {
    check_format(dataset)?;
    let sources = Sources::read(dataset).await?;
    let limits = options.limits();
    let tasks = plan(&sources.pieces, &sources.variables, &limits);
    if tasks.is_empty() {
        return Ok(CompactionStats::default());
    }
    upgrade_format(dataset).await?;
    let read_version = dataset.version().version;
    let groups = run(dataset, &sources, tasks, &limits, options.parallel_tasks()).await?;
    if groups.is_empty() {
        return Ok(CompactionStats::default());
    }
    let stats = CompactionStats::of(&groups);
    commit(dataset, groups, read_version).await?;
    tracing::info!(
        version = dataset.version().version,
        fragments_removed = stats.fragments_removed,
        fragments_added = stats.fragments_added,
        "compacted the table"
    );
    Ok(stats)
}

/// Rewrite each task of `tasks`, at most `parallel` at the same time. A
/// task that makes no fewer fragments gives no group.
async fn run(
    dataset: &Dataset,
    sources: &Sources,
    tasks: Vec<Vec<usize>>,
    limits: &Limits,
    parallel: usize,
) -> Result<Vec<RewriteGroup>> {
    let shared = Arc::new(dataset.clone());
    let manifest = Arc::new(bare_manifest(dataset));
    let target = limits.target;
    let rewrites = tasks.into_iter().map(|task| {
        let old: Vec<Fragment> = task.iter().map(|&i| sources.fragments[i].clone()).collect();
        let pieces: Vec<Piece> = task.iter().map(|&i| sources.pieces[i]).collect();
        let columns: Vec<Vec<usize>> = task.iter().map(|&i| sources.columns[i].clone()).collect();
        let forced = pieces.iter().any(|piece| limits.rewrites(piece));
        let (dataset, manifest) = (shared.clone(), manifest.clone());
        // A task of its own, so that each rewrite decodes on its own core.
        tokio::spawn(async move {
            let new = rewrite(&dataset, &manifest, &old, &pieces, &columns, target, forced).await?;
            Ok::<_, crate::Error>((old, new))
        })
    });
    let mut done = stream::iter(rewrites).buffered(parallel);
    let mut groups = Vec::new();
    while let Some(result) = done.next().await {
        let (old_fragments, new_fragments) = result??;
        if let Some(new_fragments) = new_fragments {
            groups.push(RewriteGroup {
                old_fragments,
                new_fragments,
            });
        }
    }
    Ok(groups)
}

/// Commit `groups` as one new version of the table of `dataset`.
async fn commit(
    dataset: &mut Dataset,
    mut groups: Vec<RewriteGroup>,
    read_version: u64,
) -> Result<()> {
    // New fragments need ids that no other writer takes.
    let count: usize = groups.iter().map(|g| g.new_fragments.len()).sum();
    let reserve = Operation::ReserveFragments {
        num_fragments: count as u32,
    };
    let reserved = CommitBuilder::new(Arc::new(dataset.clone()))
        .execute(Transaction::new(read_version, reserve, None))
        .await?;
    let end = u64::from(reserved.manifest().max_fragment_id.unwrap_or(0)) + 1;
    let ids = end - count as u64..end;
    for (fragment, id) in groups
        .iter_mut()
        .flat_map(|g| g.new_fragments.iter_mut())
        .zip(ids)
    {
        fragment.id = id;
    }
    let rewrite = Operation::Rewrite {
        groups,
        rewritten_indices: Vec::new(),
        frag_reuse_index: None,
    };
    *dataset = CommitBuilder::new(Arc::new(reserved))
        .execute(Transaction::new(read_version, rewrite, None))
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use arrow::array::{AsArray, Int64Array};
    use arrow::datatypes::{DataType, Field, Int64Type, Schema};

    use super::*;

    /// Writes rows with ids from `first` to the table at `uri`: one fragment
    /// per row when `per_row`, else one fragment. Row `id` has `values`
    /// Float32 values in `psal`, or no `psal` when `values` is 0.
    async fn psal_write(
        uri: &str,
        values: &[usize],
        first: usize,
        append: bool,
        per_row: bool,
    ) -> Dataset {
        use futures::stream;
        use nd_arrow_array::{Dimensions, NdArrowArray, NdRecordBatch};

        // No compression: the tests count on the size of the values on disk.
        let uncompressed = crate::WriteOptions {
            column_defaults: Some(
                crate::ColumnOptions::default().with_compression(crate::Compression::None),
            ),
            ..Default::default()
        };
        let options = if per_row {
            crate::WriteOptions {
                max_rows_per_group: 1,
                target_fragment_bytes: 1,
                ..uncompressed
            }
        } else {
            uncompressed
        };
        let rows: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let id = (first + i) as i64;
                let mut fields = vec![Field::new("id", DataType::Int64, true)];
                let id_array: arrow::array::ArrayRef = Arc::new(Int64Array::from(vec![id]));
                let mut arrays = vec![
                    NdArrowArray::try_new(id_array, Dimensions::try_new([("id_dim", 1)]).unwrap())
                        .unwrap(),
                ];
                if count > 0 {
                    let psal: arrow::array::ArrayRef = Arc::new(
                        arrow::array::Float32Array::from_iter_values((0..count).map(|i| i as f32)),
                    );
                    fields.push(Field::new("psal", DataType::Float32, true));
                    arrays.push(
                        NdArrowArray::try_new(
                            psal,
                            Dimensions::try_new([("level", count)]).unwrap(),
                        )
                        .unwrap(),
                    );
                }
                Ok(NdRecordBatch::try_new_inferred(Arc::new(Schema::new(fields)), arrays).unwrap())
            })
            .collect();
        let mut writer = if append {
            crate::NdWriter::append(uri, &options).await.unwrap()
        } else {
            crate::NdWriter::create(uri, &options).await.unwrap()
        };
        writer.write(stream::iter(rows)).await.unwrap();
        writer.finish().await.unwrap()
    }

    fn table_uri(dir: &tempfile::TempDir) -> String {
        dir.path().join("table.lance").to_str().unwrap().to_string()
    }

    /// A table of one fragment per row, see [`psal_write`].
    async fn psal_table(dir: &tempfile::TempDir, values: &[usize]) -> Dataset {
        psal_write(&table_uri(dir), values, 0, false, true).await
    }

    async fn read_ids(dataset: &Dataset) -> Vec<i64> {
        let rows: Vec<_> = crate::scan(dataset).try_collect().await.unwrap();
        rows.iter()
            .map(|row| {
                let id = row.column_by_name("id").unwrap();
                id.values().as_primitive::<Int64Type>().value(0)
            })
            .collect()
    }

    /// Options with a target of 4 MiB.
    fn small_target() -> CompactOptions {
        CompactOptions {
            target_fragment_bytes: 4 << 20,
            small_fragment_bytes: 2 << 20,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn compaction_cuts_fragments_at_the_target() {
        let dir = tempfile::tempdir().unwrap();
        // 20 rows of 1 MB: 5 fragments of at most 4 MB.
        let mut dataset = psal_table(&dir, &[250_000; 20]).await;
        let stats = compact(&mut dataset, &small_target()).await.unwrap();
        assert_eq!(stats.fragments_removed, 20);
        assert_eq!(dataset.get_fragments().len(), 5);
        assert_eq!(read_ids(&dataset).await, (0..20).collect::<Vec<_>>());

        // A second compaction cannot make fewer fragments, so it commits nothing.
        let version = dataset.version().version;
        let stats = compact(&mut dataset, &small_target()).await.unwrap();
        assert_eq!(stats.fragments_removed, 0);
        assert_eq!(dataset.version().version, version);
    }

    #[tokio::test]
    async fn compaction_keeps_fragments_near_the_target() {
        let dir = tempfile::tempdir().unwrap();
        // Each row has 3 MB, above half the target.
        let mut dataset = psal_table(&dir, &[750_000; 3]).await;
        let version = dataset.version().version;
        let stats = compact(&mut dataset, &small_target()).await.unwrap();
        assert_eq!(stats.fragments_removed, 0);
        assert_eq!(dataset.get_fragments().len(), 3);
        assert_eq!(dataset.version().version, version);
    }

    #[tokio::test]
    async fn compaction_splits_a_fragment_above_the_target() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(&dir);
        // One fragment of 10 MB, then a small fragment.
        psal_write(&uri, &[250_000; 10], 0, false, false).await;
        let mut dataset = psal_write(&uri, &[10], 10, true, false).await;
        assert_eq!(dataset.get_fragments().len(), 2);

        let stats = compact(&mut dataset, &small_target()).await.unwrap();
        // The small fragment has no small fragment to merge with, so it stays.
        assert_eq!(stats.fragments_removed, 1);
        // A fragment of 10 MB is above twice the target: 2 even parts.
        assert_eq!(dataset.get_fragments().len(), 3);
        let mut ids = read_ids(&dataset).await;
        ids.sort_unstable();
        assert_eq!(ids, (0..11).collect::<Vec<_>>());

        let version = dataset.version().version;
        compact(&mut dataset, &small_target()).await.unwrap();
        assert_eq!(dataset.version().version, version);
    }

    /// Compact `dataset` and check that it reads back the same rows. A
    /// compaction does not keep the row order, so the rows compare by id.
    async fn compact_and_compare(dataset: &mut Dataset) -> CompactionStats {
        let by_id = |rows: &mut Vec<nd_arrow_array::NdRecordBatch>| {
            rows.sort_by_key(|row| {
                let id = row.column_by_name("id").unwrap();
                id.values().as_primitive::<Int64Type>().value(0)
            });
        };
        let mut want: Vec<nd_arrow_array::NdRecordBatch> =
            crate::scan(dataset).try_collect().await.unwrap();
        let stats = compact(dataset, &CompactOptions::default()).await.unwrap();
        let mut rows: Vec<nd_arrow_array::NdRecordBatch> =
            crate::scan(dataset).try_collect().await.unwrap();
        by_id(&mut want);
        by_id(&mut rows);
        assert_eq!(rows.len(), want.len());
        for (row, want) in rows.iter().zip(&want) {
            assert_eq!(row.schema(), want.schema());
            assert_eq!(row.columns(), want.columns());
        }
        stats
    }

    /// A new fragment has several batches. These row layouts with absent
    /// variables and large lists check that compaction output reads.
    #[tokio::test]
    async fn compaction_batch_layouts_read_back() {
        let big = 250_000;
        let huge = 1_200_000;
        let layouts: Vec<Vec<usize>> = vec![
            (0..30).map(|i| if i % 2 == 0 { 0 } else { big }).collect(),
            (0..200)
                .map(|i| if i % 9 == 0 { 0 } else { 10_000 })
                .collect(),
            (0..40)
                .map(|i| match i % 8 {
                    0 => 0,
                    3 => huge,
                    _ => 20_000,
                })
                .collect(),
            [vec![0; 5], vec![big; 15]].concat(),
            [vec![huge], vec![5_000; 60], vec![0; 3]].concat(),
            [vec![big; 9], vec![0], vec![30_000; 7]].concat(),
        ];
        for values in layouts {
            let dir = tempfile::tempdir().unwrap();
            let mut dataset = psal_table(&dir, &values).await;
            compact_and_compare(&mut dataset).await;
        }
    }

    #[tokio::test]
    async fn compaction_reads_many_small_rows_in_steps() {
        let dir = tempfile::tempdir().unwrap();
        let uri = table_uri(&dir);
        psal_write(&uri, &[10; 3000], 0, false, false).await;
        let mut dataset = psal_write(&uri, &[10], 3000, true, false).await;
        let predicate = "array_has(id.values, 5) OR array_has(id.values, 1500)";
        let deleted = crate::delete(&mut dataset, predicate).await.unwrap();
        assert_eq!(deleted, 2);
        let want = read_ids(&dataset).await;

        let stats = compact(&mut dataset, &CompactOptions::default())
            .await
            .unwrap();
        assert_eq!(stats.fragments_removed, 2);
        assert_eq!(dataset.get_fragments().len(), 1);
        assert_eq!(read_ids(&dataset).await, want);
    }
}
