//! The groups of a writer. A group is one open fragment: the rows that go
//! to it and its data files. The rule of [`crate::group`] selects the
//! group of a row.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchOptions};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use lance::table::format::Fragment;
use tokio::task::JoinHandle;

use crate::error::{Error, Result};
use crate::group::{best_group, is_variable};
use crate::schema::{conform_batch, merge_field};
use crate::stream::FragmentStream;

/// The size in memory of the small held batches that a group merges into
/// one batch.
const MERGE_HELD_BYTES: usize = 1 << 20;

/// The most data files of one fragment. Each open file has its own write
/// buffer, and a read opens each file of the columns that it needs.
pub(super) const MAX_FILES: usize = 8;

/// The rows of one open fragment: the rows in its data files, and the rows
/// that the writer holds in memory until it writes them.
#[derive(Default)]
pub(super) struct Group {
    /// The columns of all rows: in the data files and held.
    names: HashSet<String>,
    /// The number of `names` that are variables.
    variables: usize,
    /// The columns of the data files.
    written: HashSet<String>,
    files: Vec<OpenFile>,
    /// The rows in the data files and their size in memory.
    rows: usize,
    written_bytes: usize,
    /// The rows that the writer holds, with their sizes in memory.
    held: Vec<(RecordBatch, usize)>,
    held_bytes: usize,
    /// The Arrow memory of the held batches: with their offsets, buffer
    /// capacity and the fixed cost of each array.
    held_memory: usize,
    /// The number of held batches that are merged or large. The batches
    /// after them are small and wait for a merge.
    merged: usize,
    /// The count of rows of the writer when the group got its last row.
    last_row: u64,
}

/// A data file that takes rows.
struct OpenFile {
    stream: FragmentStream,
    /// The columns of the file.
    schema: SchemaRef,
    /// The Arrow memory of all rows sent to the file.
    sent: usize,
}

impl OpenFile {
    /// The bytes that Lance buffers for the file: at most the rows sent to
    /// it, and at most its buffer size.
    fn buffered(&self) -> usize {
        self.sent.min(self.stream.buffer_bytes())
    }
}

impl Group {
    /// The size in memory of all rows of the fragment.
    pub fn bytes(&self) -> usize {
        self.written_bytes + self.held_bytes
    }

    /// The size in memory of the rows in the data files.
    pub fn written_bytes(&self) -> usize {
        self.written_bytes
    }

    /// The Arrow memory of the held rows, which the memory limit counts.
    pub fn held_memory(&self) -> usize {
        self.held_memory
    }

    /// The bytes that Lance buffers for the data files.
    pub fn buffer_bytes(&self) -> usize {
        self.files.iter().map(OpenFile::buffered).sum()
    }

    /// The number of data files.
    pub fn files(&self) -> usize {
        self.files.len()
    }

    /// The columns of all rows.
    pub fn names(&self) -> &HashSet<String> {
        &self.names
    }

    /// The columns of `batch` that the group lacks.
    pub fn new_names(&self, batch: &RecordBatch) -> HashSet<String> {
        let schema = batch.schema();
        let names = schema.fields().iter().map(|field| field.name());
        let new = names.filter(|name| !self.names.contains(*name));
        new.cloned().collect()
    }

    /// `true` when the group can get one more data file, also after the
    /// file of its held columns.
    pub fn can_grow(&self) -> bool {
        let pending = usize::from(self.names.len() > self.written.len());
        self.files.len() + pending < MAX_FILES
    }

    /// Hold `batch` of `bytes` in memory until the writer writes it. `row`
    /// is the count of rows of the writer after `batch`.
    pub fn hold(&mut self, batch: RecordBatch, bytes: usize, row: u64) -> Result<()> {
        self.last_row = row;
        self.add_names(&batch);
        self.held_memory += batch.get_array_memory_size();
        self.held.push((batch, bytes));
        self.held_bytes += bytes;
        self.merge_small()
    }

    /// Merge the small held batches after the last merge into one batch,
    /// when they reach [`MERGE_HELD_BYTES`]. Each small batch has a fixed
    /// cost per array and its own schema, which a merge removes.
    fn merge_small(&mut self) -> Result<()> {
        let small = &self.held[self.merged..];
        let bytes: usize = small.iter().map(|(_, bytes)| bytes).sum();
        if bytes < MERGE_HELD_BYTES {
            return Ok(());
        }
        if small.len() > 1 {
            let schema = union_schema(small.iter().map(|(batch, _)| batch))?;
            let parts = small
                .iter()
                .map(|(batch, _)| conform_batch(batch, &schema))
                .collect::<Result<Vec<_>>>()?;
            let merged = concat_batches(&schema, &parts)?;
            let freed: usize = small.iter().map(|(b, _)| b.get_array_memory_size()).sum();
            self.held_memory = self.held_memory - freed + merged.get_array_memory_size();
            self.held.truncate(self.merged);
            self.held.push((merged, bytes));
        }
        self.merged = self.held.len();
        Ok(())
    }

    /// The held rows. The group then holds none.
    pub fn take_held(&mut self) -> Vec<(RecordBatch, usize)> {
        self.held_bytes = 0;
        self.held_memory = 0;
        self.merged = 0;
        std::mem::take(&mut self.held)
    }

    /// Set the columns of the group to the columns of `rows`, for a new
    /// fragment of these rows.
    pub fn reset_names<'a>(&mut self, rows: impl IntoIterator<Item = &'a RecordBatch>) {
        self.names.clear();
        self.variables = 0;
        for batch in rows {
            self.add_names(batch);
        }
    }

    fn add_names(&mut self, batch: &RecordBatch) {
        let schema = batch.schema();
        for field in schema.fields() {
            if self.names.insert(field.name().clone()) {
                self.variables += usize::from(is_variable(field.name()));
            }
        }
    }

    /// Add a data file for the columns of `schema`, which the data files
    /// lack: new top-level columns, or new children of a struct that they
    /// have. The rows in the data files get nulls in the new file.
    pub async fn add_file(&mut self, mut stream: FragmentStream, schema: SchemaRef) -> Result<()> {
        let mut sent = 0;
        if self.rows > 0 {
            let options = RecordBatchOptions::new().with_row_count(Some(self.rows));
            let empty = Arc::new(Schema::empty());
            let rows = RecordBatch::try_new_with_options(empty, Vec::new(), &options)?;
            let nulls = conform_batch(&rows, &schema)?;
            sent = nulls.get_array_memory_size();
            stream.send(nulls).await?;
        }
        for field in schema.fields() {
            self.written.insert(field.name().clone());
        }
        self.files.push(OpenFile {
            stream,
            schema,
            sent,
        });
        Ok(())
    }

    /// Stream `batches` of `bytes` in memory to each data file, as one
    /// merged batch per file. A file gets nulls for its columns that a batch
    /// lacks. Waits when a file write is slower than the rows.
    pub async fn send(&mut self, batches: &[RecordBatch], bytes: usize) -> Result<()> {
        for file in &mut self.files {
            let parts = batches
                .iter()
                .map(|batch| conform_batch(batch, &file.schema))
                .collect::<Result<Vec<_>>>()?;
            let merged = match parts.len() {
                1 => parts.into_iter().next().expect("one part"),
                _ => concat_batches(&file.schema, &parts)?,
            };
            file.sent += merged.get_array_memory_size();
            file.stream.send(merged).await?;
        }
        self.rows += batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        self.written_bytes += bytes;
        Ok(())
    }

    /// The parts of the staged fields that the data files of the group
    /// lack, see [`missing`]. `None` when a field of the group differs from
    /// its staged field in another way than new struct children.
    pub fn missing_parts<'a>(
        &self,
        staged: impl Fn(&str) -> Option<&'a FieldRef>,
    ) -> Option<Vec<FieldRef>> {
        let mut parts = Vec::new();
        for name in &self.names {
            let written: Vec<&Field> = self
                .files
                .iter()
                .filter_map(|file| file.schema.field_with_name(name).ok())
                .collect();
            if let Some(part) = missing(&written, staged(name)?)? {
                parts.push(Arc::new(part));
            }
        }
        Some(parts)
    }

    /// End the data files. The task completes them and gives one fragment
    /// with all of them. `None` without data files. The group keeps its
    /// held rows and its columns.
    pub fn close_files(&mut self) -> Option<JoinHandle<Result<Vec<Fragment>>>> {
        if self.files.is_empty() {
            return None;
        }
        self.rows = 0;
        self.written_bytes = 0;
        self.written.clear();
        let files: Vec<AbortOnDrop> = std::mem::take(&mut self.files)
            .into_iter()
            .map(|file| AbortOnDrop(file.stream.close()))
            .collect();
        Some(tokio::spawn(async move {
            let mut fragment: Option<Fragment> = None;
            for mut file in files {
                let part = one_fragment((&mut file.0).await??)?;
                match fragment.as_mut() {
                    None => fragment = Some(part),
                    Some(fragment) if fragment.physical_rows == part.physical_rows => {
                        fragment.files.extend(part.files);
                    }
                    Some(_) => return Err(invalid("data files with different row counts")),
                }
            }
            Ok(fragment.into_iter().collect())
        }))
    }

    /// Stop the writes of the data files. Their rows are never committed.
    pub fn abort(&self) {
        for file in &self.files {
            file.stream.abort();
        }
    }
}

/// The write of a data file, which stops when the value is dropped.
struct AbortOnDrop(JoinHandle<Result<Vec<Fragment>>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn invalid(message: &str) -> Error {
    Error::InvalidTable(format!("a fragment write gave {message}"))
}

/// The only fragment of `fragments`: a data file stream writes one file.
fn one_fragment(mut fragments: Vec<Fragment>) -> Result<Fragment> {
    match (fragments.pop(), fragments.is_empty()) {
        (Some(fragment), true) => Ok(fragment),
        _ => Err(invalid("more or less than one data file")),
    }
}

/// The index of the group that `batch` joins, or `None` for a new group. A
/// group gets new variables only up to `max_variables`. A group that can
/// get no more data files takes only a row without new columns.
pub(super) fn choose(groups: &[Group], batch: &RecordBatch, max_variables: usize) -> Option<usize> {
    let schema = batch.schema();
    let names = schema.fields().iter().map(|field| field.name());
    let own: Vec<&String> = names.filter(|name| is_variable(name)).collect();
    let fits = |group: &Group| group.can_grow() || group.new_names(batch).is_empty();
    let eligible: Vec<usize> = (0..groups.len()).filter(|&i| fits(&groups[i])).collect();
    let count = |group: &Group| {
        own.iter()
            .filter(|name| group.names.contains(**name))
            .count()
    };
    let shared: Vec<usize> = eligible.iter().map(|&i| count(&groups[i])).collect();
    // A full group takes no new variables, so only a row inside it joins.
    let width = |group: &Group| match group.can_grow() {
        true => group.variables,
        false => usize::MAX / 2,
    };
    let widths: Vec<usize> = eligible.iter().map(|&i| width(&groups[i])).collect();
    let best = best_group(&shared, &widths, own.len(), max_variables)?;
    Some(eligible[best])
}

/// The part of the staged field `staged` that the `written` parts of the
/// field lack: `Some(None)` when they hold all of it, and `None` when they
/// differ in another way than new struct children. The parts of a struct
/// can be in several data files, each with some of its children.
fn missing(written: &[&Field], staged: &Field) -> Option<Option<Field>> {
    if written.is_empty() {
        return Some(Some(staged.clone()));
    }
    if written
        .iter()
        .any(|field| field.is_nullable() != staged.is_nullable())
    {
        return None;
    }
    let DataType::Struct(children) = staged.data_type() else {
        let same = written
            .iter()
            .all(|field| field.data_type() == staged.data_type());
        return same.then_some(None);
    };
    let mut parts = Vec::new();
    for child in children {
        let mut written_children = Vec::new();
        for field in written {
            let DataType::Struct(fields) = field.data_type() else {
                return None;
            };
            written_children.extend(fields.find(child.name()).map(|(_, f)| f.as_ref()));
        }
        if let Some(part) = missing(&written_children, child)? {
            parts.push(part);
        }
    }
    let gone = written.iter().any(|field| match field.data_type() {
        DataType::Struct(fields) => fields.iter().any(|f| children.find(f.name()).is_none()),
        _ => true,
    });
    if gone {
        return None;
    }
    match parts.is_empty() {
        true => Some(None),
        false => Some(Some(
            staged
                .clone()
                .with_data_type(DataType::Struct(parts.into())),
        )),
    }
}

/// The union of the fields of `batches`, with the children of each struct.
fn union_schema<'a>(batches: impl Iterator<Item = &'a RecordBatch>) -> Result<SchemaRef> {
    let mut fields: Vec<Field> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for batch in batches {
        for field in batch.schema().fields() {
            match at.get(field.name()) {
                Some(&index) => fields[index] = merge_field(&fields[index], field, field.name())?,
                None => {
                    at.insert(field.name().clone(), fields.len());
                    fields.push(field.as_ref().clone());
                }
            }
        }
    }
    Ok(Arc::new(Schema::new(fields)))
}

/// The index of the `eligible` group that got its last row the longest
/// time ago.
pub(super) fn least_recent(groups: &[Group], eligible: impl Fn(&Group) -> bool) -> Option<usize> {
    (0..groups.len())
        .filter(|&index| eligible(&groups[index]))
        .min_by_key(|&index| groups[index].last_row)
}

/// The index of the open fragment to close for memory: the most buffered
/// bytes times the rows since its last row, as of row `now`. A busy
/// fragment has few idle rows, so it rarely closes, and a small idle
/// fragment frees little, so it closes after a large one.
pub(super) fn costliest(groups: &[Group], now: u64) -> Option<usize> {
    let candidates: Vec<(usize, usize, u64)> = (0..groups.len())
        .filter(|&index| groups[index].files() > 0)
        .map(|index| {
            let group = &groups[index];
            (index, group.buffer_bytes(), now - group.last_row)
        })
        .collect();
    most_idle_memory(&candidates)
}

/// The index of `candidates`, each an index, its buffered bytes and its
/// idle rows, with the most bytes times idle rows. A tie goes to the most
/// idle one.
fn most_idle_memory(candidates: &[(usize, usize, u64)]) -> Option<usize> {
    let score = |&(_, bytes, idle): &(usize, usize, u64)| (bytes as u128 * u128::from(idle), idle);
    candidates
        .iter()
        .max_by_key(|candidate| score(candidate))
        .map(|&(index, _, _)| index)
}

/// The index of the group with the most `size`.
pub(super) fn largest(groups: &[Group], size: impl Fn(&Group) -> usize) -> Option<usize> {
    (0..groups.len()).max_by_key(|&index| size(&groups[index]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_fragment_closes_last() {
        // The busy fragment 0 has the most memory, but no idle rows.
        let candidates = [(0, 100 << 20, 0), (1, 1 << 20, 50), (2, 8 << 20, 10)];
        assert_eq!(most_idle_memory(&candidates), Some(2));
    }

    #[test]
    fn a_large_idle_fragment_closes_before_a_small_older_one() {
        let candidates = [(0, 1 << 10, 1000), (1, 32 << 20, 100)];
        assert_eq!(most_idle_memory(&candidates), Some(1));
    }

    #[test]
    fn a_tie_closes_the_most_idle_fragment() {
        let candidates = [(0, 0, 5), (1, 0, 9)];
        assert_eq!(most_idle_memory(&candidates), Some(1));
        assert_eq!(most_idle_memory(&[]), None);
    }
}
