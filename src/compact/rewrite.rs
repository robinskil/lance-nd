//! The rewrite of one task of a compaction: the live rows of its fragments
//! stream to new fragments.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use futures::{StreamExt, TryStreamExt};
use lance::Dataset;
use lance::table::format::{Fragment, Manifest};
use lance_core::datatypes::Schema as LanceSchema;

use super::plan::Piece;
use super::source::{open_narrow, project_positions};
use crate::error::Result;
use crate::schema::{conform_batch, fill_hidden_nulls};
use crate::stream::FragmentStream;
use crate::write::table_file_version;

/// The bytes on disk of the rows of one read step in a compaction. Unit
/// tests use a small step, so that they read in several steps.
const READ_STEP_BYTES: usize = if cfg!(test) { 1 << 20 } else { 64 << 20 };

/// The memory that Lance buffers for the open fragment of a group.
const WRITE_BUFFER_MEMORY: usize = 32 << 20;

/// The most rows of one read step in a compaction. Each step pays a fixed
/// cost for each column, so a table of many columns needs large steps.
const MAX_STEP_ROWS: u32 = 8192;

/// The memory that one rewrite holds: two read steps and a write buffer.
pub(super) const TASK_MEMORY: usize = 2 * READ_STEP_BYTES + WRITE_BUFFER_MEMORY;

/// The number of new fragments for `bytes` in `rows` rows: the nearest to
/// `bytes / target`, at least one, at most one per row.
fn outputs(bytes: u64, rows: u64, target: u64) -> u64 {
    let count = (bytes as f64 / target as f64).round() as u64;
    count.clamp(1, rows.max(1))
}

/// The live rows of `fragments`, written again as new fragments without
/// ids, each of about the same size.
///
/// The new fragments hold only the top-level columns that `fragments` hold,
/// as a writer writes them. The others read as null. `columns` has the
/// top-level positions of the columns of each fragment: a fragment is read
/// with only its own columns, as a read of all columns takes a time that
/// grows with the columns of the table. `manifest` is the manifest of
/// `dataset` without its schema.
///
/// Each fragment streams in read steps of about [`READ_STEP_BYTES`] on
/// disk. Each row counts as the mean row of its fragment on disk, and a new
/// fragment closes at each multiple of the mean size of the new fragments.
///
/// Returns `None` when the new fragments are not fewer than `fragments`. A
/// group is always kept when it is `forced`, with a fragment that needs a
/// rewrite on its own, or when an old fragment is above `target`.
pub(super) async fn rewrite(
    dataset: &Dataset,
    manifest: &Manifest,
    fragments: &[Fragment],
    pieces: &[Piece],
    columns: &[Vec<usize>],
    target: u64,
    forced: bool,
) -> Result<Option<Vec<Fragment>>> {
    let mut union: Vec<usize> = columns
        .iter()
        .flatten()
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    union.sort_unstable();
    let lance_schema = project_positions(dataset.schema(), &union);
    let mut writer = PartWriter {
        dataset,
        arrow_schema: Arc::new(Schema::from(&lance_schema)),
        lance_schema,
        stream: None,
    };

    let bytes: f64 = pieces.iter().map(Piece::live_bytes).sum();
    let rows: u64 = pieces.iter().map(Piece::live_rows).sum();
    let count = outputs(bytes as u64, rows, target);
    // Cut at each multiple of the mean part size, so the parts come out even.
    let part_bytes = bytes / count as f64;
    // Float sums miss an exact cut by a tiny amount, which would add a row.
    let slack = part_bytes * 1e-9;
    let mut cuts = 1;
    let mut written = 0.0;
    let mut new_fragments = Vec::new();
    for ((fragment, piece), own) in fragments.iter().zip(pieces).zip(columns) {
        let row_bytes = piece.row_bytes().max(f64::MIN_POSITIVE);
        let step = ((READ_STEP_BYTES as f64 / row_bytes) as u32).clamp(1, MAX_STEP_ROWS);
        let projection = project_positions(dataset.schema(), own);
        let (live, reader) = open_narrow(dataset, manifest, fragment, &projection).await?;
        let mut next = 0;
        while next < live {
            let end = next.saturating_add(step).min(live);
            let mut stream = reader.read_range(next..end, end - next).await?.buffered(1);
            next = end;
            while let Some(mut batch) = stream.try_next().await? {
                while batch.num_rows() > 0 {
                    let take = if cuts < count {
                        let left = part_bytes * cuts as f64 - written - slack;
                        ((left / row_bytes).ceil() as usize).clamp(1, batch.num_rows())
                    } else {
                        batch.num_rows()
                    };
                    writer.write(&batch.slice(0, take)).await?;
                    written += row_bytes * take as f64;
                    batch = batch.slice(take, batch.num_rows() - take);
                    if cuts < count && written + slack >= part_bytes * cuts as f64 {
                        new_fragments.extend(writer.close().await?);
                        cuts += 1;
                    }
                }
            }
        }
    }
    new_fragments.extend(writer.close().await?);
    // An old fragment above the target becomes smaller fragments: that is work.
    let split = pieces.iter().any(|piece| piece.bytes > target);
    // Without fewer fragments, a next compaction would do the same work
    // again. Lance cleanup removes the unused files.
    if !forced && !split && new_fragments.len() >= fragments.len() {
        return Ok(None);
    }
    Ok(Some(new_fragments))
}

/// Streams rows to new fragments of one schema.
struct PartWriter<'a> {
    dataset: &'a Dataset,
    lance_schema: LanceSchema,
    arrow_schema: SchemaRef,
    /// The write of the open fragment.
    stream: Option<FragmentStream>,
}

impl PartWriter<'_> {
    /// `part` with the columns and the null rules of the new fragments.
    fn conform(&self, part: &RecordBatch) -> Result<RecordBatch> {
        let batch = conform_batch(part, &self.arrow_schema)?;
        let columns = self
            .arrow_schema
            .fields()
            .iter()
            .zip(batch.columns())
            .map(|(field, column)| fill_hidden_nulls(column, field))
            .collect::<Result<Vec<_>>>()?;
        Ok(RecordBatch::try_new(self.arrow_schema.clone(), columns)?)
    }

    /// Stream the rows of `part` to the open fragment. Opens a fragment
    /// when none is open.
    async fn write(&mut self, part: &RecordBatch) -> Result<()> {
        if part.num_rows() == 0 {
            return Ok(());
        }
        let batch = self.conform(part)?;
        let stream = self.stream.get_or_insert_with(|| {
            FragmentStream::open(
                self.dataset.uri().to_string(),
                self.arrow_schema.clone(),
                self.lance_schema.clone(),
                self.dataset.store_params().cloned(),
                WRITE_BUFFER_MEMORY,
                table_file_version(self.dataset),
            )
        });
        stream.send(batch).await
    }

    /// Close the open fragment and wait for it. Gives no fragment when
    /// none is open.
    async fn close(&mut self) -> Result<Vec<Fragment>> {
        match self.stream.take() {
            Some(stream) => stream.close().await?,
            None => Ok(Vec::new()),
        }
    }
}

impl Drop for PartWriter<'_> {
    /// Stop the write of an open fragment. Its rows are never committed.
    fn drop(&mut self) {
        if let Some(stream) = &self.stream {
            stream.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outputs_follow_the_target() {
        assert_eq!(outputs(1000, 100, 100), 10);
        assert_eq!(outputs(1040, 100, 100), 10);
        assert_eq!(outputs(10, 100, 100), 1);
        assert_eq!(outputs(1000, 3, 100), 3);
        assert_eq!(outputs(0, 0, 100), 1);
    }
}
