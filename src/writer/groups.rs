//! The groups of a writer. A group is one open fragment: the rows that go
//! to it and its data files. The rule of [`crate::group`] selects the
//! group of a row.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchOptions};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use lance::table::format::Fragment;
use tokio::task::JoinHandle;

use crate::error::{Error, Result};
use crate::group::{best_group, is_variable};
use crate::schema::conform_batch;
use crate::stream::FragmentStream;

/// The most data files of one fragment. Each open file has its own write
/// buffer, and a read opens each file of the columns that it needs.
const MAX_FILES: usize = 8;

/// An open fragment and its rows.
#[derive(Default)]
pub(super) struct Group {
    /// The columns of all data files.
    names: HashSet<String>,
    /// The number of columns that are variables.
    variables: usize,
    files: Vec<OpenFile>,
    rows: usize,
    /// The size in memory of the rows.
    bytes: usize,
}

/// A data file that takes rows.
struct OpenFile {
    stream: FragmentStream,
    /// The columns of the file.
    schema: SchemaRef,
}

impl Group {
    /// The size in memory of the rows of the group.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The number of columns of all data files.
    pub fn columns(&self) -> usize {
        self.names.len()
    }

    /// The columns of `batch` that no data file of the group has.
    pub fn new_names(&self, batch: &RecordBatch) -> HashSet<String> {
        let schema = batch.schema();
        let names = schema.fields().iter().map(|field| field.name());
        let new = names.filter(|name| !self.names.contains(*name));
        new.cloned().collect()
    }

    /// `true` when the group can get one more data file.
    pub fn can_grow(&self) -> bool {
        self.files.len() < MAX_FILES
    }

    /// Add a data file for the columns of `schema`, which the group lacks:
    /// new top-level columns, or new children of a struct that it has.
    /// The rows that the group already has get nulls in the new file.
    pub async fn add_file(&mut self, mut stream: FragmentStream, schema: SchemaRef) -> Result<()> {
        if self.rows > 0 {
            let options = RecordBatchOptions::new().with_row_count(Some(self.rows));
            let empty = Arc::new(Schema::empty());
            let rows = RecordBatch::try_new_with_options(empty, Vec::new(), &options)?;
            stream.send(conform_batch(&rows, &schema)?).await?;
        }
        for field in schema.fields() {
            if self.names.insert(field.name().clone()) {
                self.variables += usize::from(is_variable(field.name()));
            }
        }
        self.files.push(OpenFile { stream, schema });
        Ok(())
    }

    /// Stream `batch` of `bytes` in memory to each data file. A file gets
    /// nulls for its columns that `batch` lacks. Waits when a file write is
    /// slower than the rows.
    pub async fn send(&mut self, batch: &RecordBatch, bytes: usize) -> Result<()> {
        for file in &mut self.files {
            let part = conform_batch(batch, &file.schema)?;
            file.stream.send(part).await?;
        }
        self.rows += batch.num_rows();
        self.bytes += bytes;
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
            let held: Vec<&Field> = self
                .files
                .iter()
                .filter_map(|file| file.schema.field_with_name(name).ok())
                .collect();
            if let Some(part) = missing(&held, staged(name)?)? {
                parts.push(Arc::new(part));
            }
        }
        Some(parts)
    }

    /// End the data files. The task completes them and gives one fragment
    /// with all of them.
    pub fn close(self) -> JoinHandle<Result<Vec<Fragment>>> {
        let files: Vec<AbortOnDrop> = self
            .files
            .into_iter()
            .map(|file| AbortOnDrop(file.stream.close()))
            .collect();
        tokio::spawn(async move {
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
        })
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

/// The part of the staged field `staged` that the `held` parts of the
/// field lack: `Some(None)` when they hold all of it, and `None` when they
/// differ in another way than new struct children. The parts of a struct
/// can be in several data files, each with some of its children.
fn missing(held: &[&Field], staged: &Field) -> Option<Option<Field>> {
    if held.is_empty() {
        return Some(Some(staged.clone()));
    }
    if held
        .iter()
        .any(|field| field.is_nullable() != staged.is_nullable())
    {
        return None;
    }
    let DataType::Struct(children) = staged.data_type() else {
        let same = held
            .iter()
            .all(|field| field.data_type() == staged.data_type());
        return same.then_some(None);
    };
    let mut parts = Vec::new();
    for child in children {
        let mut held_children = Vec::new();
        for field in held {
            let DataType::Struct(fields) = field.data_type() else {
                return None;
            };
            held_children.extend(fields.find(child.name()).map(|(_, f)| f.as_ref()));
        }
        if let Some(part) = missing(&held_children, child)? {
            parts.push(part);
        }
    }
    let gone = held.iter().any(|field| match field.data_type() {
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

/// The index of the group with the most bytes in memory.
pub(super) fn largest(groups: &[Group]) -> Option<usize> {
    (0..groups.len()).max_by_key(|&index| groups[index].bytes())
}
