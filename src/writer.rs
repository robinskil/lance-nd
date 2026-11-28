//! Write nd record batches in several calls and commit them once.

use std::collections::{HashMap, HashSet, VecDeque};
use std::pin::pin;
use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchIterator};
use arrow::datatypes::{FieldRef, Schema, SchemaRef};
use futures::{FutureExt, Stream};
use lance::Dataset;
use lance::dataset::fragment::write::FragmentCreateBuilder;
use lance::dataset::transaction::{Operation, Transaction};
use lance::dataset::{CommitBuilder, WriteMode as LanceWriteMode, WriteParams};
use lance::table::format::Fragment;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::writer::FileWriterOptions;
use nd_arrow_array::NdRecordBatch;
use nd_arrow_array::extension::{GLOBAL_ATTRIBUTES_FIELD, is_global_attributes_field};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::cast::Casting;
use crate::encode::{RowDecoder, encode_rows};
use crate::error::{Error, Result};
use crate::format::check_format;
use crate::memory::{MEMORY_COLUMN, add_memory, memory_sum};
use crate::options::ColumnOptions;
use crate::schema::{conform_batch, holds, merge_field};
use crate::stats::{STATS_PREFIX, is_stats_name};
use crate::store::{StorageOptions, open_dataset, store_params};
use crate::widen::{commit_schema, promotions, widen_all};
use crate::write::{
    FILE_VERSION, WriteMode, WriteOptions, next_group, prepare_batch, table_defaults,
    table_has_stats,
};

/// A writer that makes all its rows visible in one commit.
///
/// [`NdWriter::write`] streams rows to an open Lance fragment file. Lance
/// writes a page when a column buffer is full, so the writer holds about
/// [`WriteOptions::write_buffer_bytes`] in memory per open file, not a full
/// fragment. The writer holds the first rows of a file up to that size, and
/// then opens the file with the columns of these rows. A row with other
/// columns closes the file. The other columns of a row are absent. A file
/// closes when its rows reach [`WriteOptions::target_fragment_bytes`] in
/// memory. Up to [`WriteOptions::write_parallelism`] closed files complete
/// at the same time. Readers do not see the fragments.
/// [`NdWriter::finish`] writes the rest and commits all of them in one new
/// table version, in the order of the rows. With
/// [`WriteOptions::group_variables`], the writer keeps one open file per
/// group of rows with similar variables, so the fragments are full size and
/// narrow, but the table does not keep the row order. The writer must run
/// on a Tokio runtime.
///
/// An append writer adds new fields to the table before it writes the first
/// fragment with them, so readers can see new empty columns before
/// [`NdWriter::finish`]. `finish` then commits a plain append.
///
/// A writer that is aborted or dropped commits nothing, and stops its
/// fragment writes. Its data files stay until a Lance cleanup removes them. One exception: under
/// [`Casting::Promote`], a write that widens the table first commits the
/// rows written before it. With [`WriteOptions::defer_promotion`], these
/// commits and the widen are detached Lance versions that readers do not
/// see, and `finish` makes the last one the table version.
pub struct NdWriter {
    uri: String,
    /// The table at the start, for an append or an overwrite.
    base: Option<Dataset>,
    /// `true` when `finish` replaces the table.
    overwrite: bool,
    /// The version of the table when the writer starts.
    start_version: Option<u64>,
    /// `true` after a deferred widen: each commit is then a detached version.
    detached: bool,
    defaults: ColumnOptions,
    /// `true` when the rows get stats.
    stats: bool,
    options: WriteOptions,
    /// The table schema with all staged fields, as Arrow and as Lance, with
    /// the fields in the same order.
    schema: Option<(Schema, LanceSchema)>,
    /// The position of each top-level field of `schema`, by name.
    index: HashMap<String, usize>,
    /// Rows with similar variables and their open file: one group, or one
    /// per variable group with [`WriteOptions::group_variables`].
    groups: Vec<Group>,
    /// A count of the changes of the staged schema.
    generation: u64,
    /// Closed files that complete, in the order of their rows.
    pending: VecDeque<JoinHandle<Result<Vec<Fragment>>>>,
    fragments: Vec<Fragment>,
    /// The error of a failed fragment write. `finish` then fails too.
    failed: Option<Arc<Error>>,
}

impl NdWriter {
    /// A writer for a new table at `uri`.
    ///
    /// `options.mode` is [`WriteMode::Create`], which fails when the table
    /// exists, or [`WriteMode::Overwrite`], which replaces the table at
    /// [`NdWriter::finish`].
    #[tracing::instrument(skip_all, fields(uri = %uri, mode = ?options.mode), err)]
    pub async fn create(uri: &str, options: &WriteOptions) -> Result<Self> {
        let existing = open_existing(uri, &options.storage_options).await?;
        let overwrite = match options.mode {
            WriteMode::Create if existing.is_some() => {
                return Err(Error::TableExists(uri.to_string()));
            }
            WriteMode::Create => false,
            WriteMode::Overwrite => true,
            WriteMode::Append => {
                return Err(Error::InvalidArgument(
                    "use NdWriter::append to append to a table".to_string(),
                ));
            }
        };
        Ok(Self {
            uri: uri.to_string(),
            start_version: existing.as_ref().map(|dataset| dataset.version().version),
            detached: false,
            base: existing,
            overwrite,
            defaults: options.column_defaults.clone().unwrap_or_default(),
            stats: options.stats,
            options: options.clone(),
            schema: None,
            index: HashMap::new(),
            groups: Vec::new(),
            generation: 0,
            pending: VecDeque::new(),
            fragments: Vec::new(),
            failed: None,
        })
    }

    /// A writer that appends to the table at `uri`. Fails when the table
    /// does not exist. `options.mode` is ignored.
    #[tracing::instrument(skip_all, fields(uri = %uri), err)]
    pub async fn append(uri: &str, options: &WriteOptions) -> Result<Self> {
        let dataset = open_existing(uri, &options.storage_options)
            .await?
            .ok_or_else(|| Error::TableNotFound(uri.to_string()))?;
        check_format(&dataset)?;
        let defaults = table_defaults(&dataset, options)?;
        let stats = table_has_stats(&dataset);
        let schema = (Schema::from(dataset.schema()), dataset.schema().clone());
        let index = name_index(&schema.0);
        Ok(Self {
            uri: uri.to_string(),
            start_version: Some(dataset.version().version),
            detached: false,
            base: Some(dataset),
            overwrite: false,
            defaults,
            stats,
            options: options.clone(),
            schema: Some(schema),
            index,
            groups: Vec::new(),
            generation: 0,
            pending: VecDeque::new(),
            fragments: Vec::new(),
            failed: None,
        })
    }

    /// Write a stream of rows, without a commit. Each nd record batch is one row.
    ///
    /// The writer encodes the rows in groups, see [`WriteOptions`]. A group
    /// that fails a check, for example a type change, is rejected: the
    /// writer returns the error and stays usable, and the groups before it
    /// stay written. A failed fragment write makes the writer fail:
    /// [`NdWriter::finish`] then commits nothing.
    pub async fn write(&mut self, rows: impl Stream<Item = Result<NdRecordBatch>>) -> Result<()> {
        self.check()?;
        let mut rows = pin!(rows);
        while let Some(group) = next_group(&mut rows, &self.options).await? {
            // One batch per run of rows with the same variables: a batch of
            // the union of all variables costs a column for each variable.
            let batches = runs(&group)
                .into_iter()
                .map(encode_rows)
                .collect::<Result<Vec<_>>>()?;
            for batch in &batches {
                self.promote(batch).await?;
            }
            let batches = batches
                .into_iter()
                .map(|batch| {
                    let table = self.staged_view(&batch.schema());
                    prepare_batch(
                        batch,
                        &self.defaults,
                        &self.options,
                        self.stats,
                        table.as_ref(),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            self.push(batches).await?;
        }
        Ok(())
    }

    /// The staged fields that `schema` names, or `None` before the first
    /// row. A lookup by name in the full schema takes a time linear in its
    /// fields.
    fn staged_view(&self, schema: &Schema) -> Option<Schema> {
        let (arrow, _) = self.schema.as_ref()?;
        let fields: Vec<FieldRef> = schema
            .fields()
            .iter()
            .filter_map(|field| self.index.get(field.name()))
            .map(|&position| arrow.fields()[position].clone())
            .collect();
        Some(Schema::new_with_metadata(fields, arrow.metadata().clone()))
    }

    /// Set the staged schema and its index.
    fn set_schema(&mut self, arrow: Schema, lance: LanceSchema) {
        self.generation += 1;
        self.index = name_index(&arrow);
        self.schema = Some((arrow, lance));
    }

    /// Write the rows of an encoded record batch, without a commit.
    ///
    /// `batch` holds nd columns and an optional `__global_attrs__` column,
    /// as [`crate::encode_rows`] gives them. The writer checks the
    /// columns, but it does not decode the rows. A batch that fails a check
    /// is rejected as a whole, and the writer stays usable. A failed
    /// fragment write makes the writer fail.
    pub async fn write_batch(&mut self, batch: RecordBatch) -> Result<()> {
        self.check()?;
        self.write_encoded(batch).await
    }

    fn check(&self) -> Result<()> {
        match &self.failed {
            Some(error) => Err(Error::WriterFailed(error.clone())),
            None => Ok(()),
        }
    }

    fn fail_on(&mut self, result: Result<()>) -> Result<()> {
        result.map_err(|error| {
            let error = Arc::new(error);
            self.failed = Some(error.clone());
            Error::WriterFailed(error)
        })
    }

    async fn write_encoded(&mut self, batch: RecordBatch) -> Result<()> {
        if let Some(field) = batch.schema().fields().iter().find(|field| {
            is_stats_name(field.name())
                || (field.name() == GLOBAL_ATTRIBUTES_FIELD && !is_global_attributes_field(field))
        }) {
            return Err(Error::SchemaMismatch(format!(
                "variable name '{}' is reserved, also each name that starts with {STATS_PREFIX}",
                field.name()
            )));
        }
        // Fails for a column that is not an nd column or the global attributes.
        RowDecoder::try_new(&batch)?;
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let batch = nullable_global_attributes(batch)?;
        self.promote(&batch).await?;
        let table = self.staged_view(&batch.schema());
        let batch = prepare_batch(
            batch,
            &self.defaults,
            &self.options,
            self.stats,
            table.as_ref(),
        )?;
        self.push(vec![batch]).await
    }

    /// Widen the variables of `batch` in the table as [`Casting::Promote`]
    /// needs. The staged fragments use the old field ids that a widen
    /// replaces, so the rows written so far are committed first.
    async fn promote(&mut self, batch: &RecordBatch) -> Result<()> {
        if self.options.casting != Casting::Promote {
            return Ok(());
        }
        let Some(table) = self.staged_view(&batch.schema()) else {
            return Ok(());
        };
        let widenings = promotions(batch, &table);
        if widenings.is_empty() {
            return Ok(());
        }
        let result = async {
            if self.options.defer_promotion && self.start_version.is_some() && !self.detached {
                tracing::warn!(
                    uri = %self.uri,
                    "defer_promotion: no other writer may write to the table until finish"
                );
                self.detached = true;
            }
            let staged = self.groups.iter().any(|group| group.bytes() > 0)
                || !self.pending.is_empty()
                || !self.fragments.is_empty();
            if staged || self.base.is_none() {
                self.commit().await?;
            }
            let dataset = self.base.as_mut().expect("a committed table");
            widen_all(dataset, &widenings, self.detached)
                .boxed()
                .await?;
            let schema = (Schema::from(dataset.schema()), dataset.schema().clone());
            self.set_schema(schema.0, schema.1);
            Ok(())
        }
        .await;
        self.fail_on(result)
    }

    /// Grow the staged schema with `batches`, then stream them to their
    /// files.
    ///
    /// A schema conflict changes nothing, so it only rejects `batches`. A
    /// failed fragment write makes the writer fail.
    async fn push(&mut self, batches: Vec<RecordBatch>) -> Result<()> {
        self.grow(&batches)?;
        for batch in batches {
            let result = self.add(batch).boxed().await;
            self.fail_on(result)?;
        }
        Ok(())
    }

    /// Stream `batch` to the file of its group.
    async fn add(&mut self, batch: RecordBatch) -> Result<()> {
        let bytes = memory_sum(&batch) as usize;
        let index = match self.group_for(&batch) {
            Some(index) => index,
            None => {
                // In row order, the rows of the last group come first.
                while !self.options.group_variables && !self.groups.is_empty() {
                    self.flush(0).await?;
                }
                self.groups.push(Group::default());
                self.groups.len() - 1
            }
        };
        // An open file has a fixed schema: new columns need a new file.
        if self.groups[index].file.is_some()
            && (self.groups[index].new_columns(&batch) != Some(0) || self.stale(index))
        {
            self.close(index).await?;
        }
        let target = self.options.target_fragment_bytes;
        let group = &mut self.groups[index];
        group.add_names(&batch);
        if group.file.is_some() {
            self.send(index, batch, bytes).await?;
        } else {
            group.staged.push((batch, bytes));
            group.staged_bytes += bytes;
            if group.staged_bytes >= self.options.write_buffer_bytes.min(target) {
                self.open(index).await?;
            }
        }
        if self.groups[index]
            .file
            .as_ref()
            .is_some_and(|file| file.bytes >= target)
        {
            self.close(index).await?;
        }
        // Too many groups: write the largest group.
        while self.groups.len() > self.options.max_open_groups.max(1) {
            let largest = (0..self.groups.len())
                .max_by_key(|&index| self.groups[index].bytes())
                .expect("a group");
            self.flush(largest).await?;
        }
        Ok(())
    }

    /// The index of the group for `batch`: the group that `batch` adds the
    /// fewest new columns to. In row order, only the last group can fit.
    fn group_for(&self, batch: &RecordBatch) -> Option<usize> {
        let first = match self.options.group_variables {
            true => 0,
            false => self.groups.len().saturating_sub(1),
        };
        (first..self.groups.len())
            .filter_map(|index| Some((self.groups[index].new_columns(batch)?, index)))
            .min()
            .map(|(_, index)| index)
    }

    /// `true` when the open file of the group at `index` has a field that
    /// differs from the staged schema, for example a struct with a new child.
    fn stale(&mut self, index: usize) -> bool {
        let Some(file) = self.groups[index].file.as_mut() else {
            return false;
        };
        let Some((arrow, _)) = self.schema.as_ref() else {
            return false;
        };
        if file.generation == self.generation {
            return false;
        }
        let same = file.schema.fields().iter().all(|field| {
            self.index
                .get(field.name())
                .is_some_and(|&position| arrow.fields()[position] == *field)
        });
        if same {
            file.generation = self.generation;
        }
        !same
    }

    /// Add the fields of `batches` that the staged schema lacks. The time is
    /// linear in the fields of `batches`, plus one copy of the field list
    /// when the schema grows. A conflict changes nothing.
    fn grow(&mut self, batches: &[RecordBatch]) -> Result<()> {
        if self.schema.is_none() {
            let Some((first, rest)) = batches.split_first() else {
                return Ok(());
            };
            let arrow = first.schema().as_ref().clone();
            let lance = LanceSchema::try_from(&arrow)?;
            self.set_schema(arrow, lance);
            return self.grow(rest);
        }
        let (arrow, lance) = self.schema.as_ref().expect("a staged schema");
        // New top-level fields, and merged versions of staged fields.
        let mut added: Vec<FieldRef> = Vec::new();
        let mut added_at: HashMap<String, usize> = HashMap::new();
        let mut changed: HashMap<usize, FieldRef> = HashMap::new();
        for batch in batches {
            for field in batch.schema().fields() {
                let name = field.name();
                if let Some(&at) = added_at.get(name) {
                    if !holds(added[at].data_type(), field.data_type()) {
                        added[at] = Arc::new(merge_field(&added[at], field, name)?);
                    }
                } else if let Some(&position) = self.index.get(name) {
                    let current = changed.get(&position).unwrap_or(&arrow.fields()[position]);
                    if !holds(current.data_type(), field.data_type()) {
                        let merged = Arc::new(merge_field(current, field, name)?);
                        changed.insert(position, merged);
                    }
                } else {
                    added_at.insert(name.clone(), added.len());
                    added.push(field.clone());
                }
            }
        }
        if added.is_empty() && changed.is_empty() {
            return Ok(());
        }
        // All fallible steps first, so that a conflict changes nothing.
        // A merge leaves the new fields without ids, which set_field_id assigns.
        let added_lance = LanceSchema {
            fields: Vec::new(),
            metadata: Default::default(),
        }
        .merge(&Schema::new(added.clone()))?;
        let changed_lance = changed
            .iter()
            .map(|(&position, field)| {
                let current = LanceSchema {
                    fields: vec![lance.fields[position].clone()],
                    metadata: Default::default(),
                };
                let merged = current.merge(&Schema::new(vec![field.clone()]))?;
                let field = merged.fields.into_iter().next().expect("one field");
                Ok((position, field))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut fields: Vec<FieldRef> = arrow.fields().iter().cloned().collect();
        for (&position, field) in &changed {
            fields[position] = field.clone();
        }
        let first_added = fields.len();
        fields.extend(added.iter().cloned());
        let arrow = Schema::new_with_metadata(fields, arrow.metadata().clone());
        let max_field_id = self.base_max_field_id();
        let (_, mut lance) = self.schema.take().expect("a staged schema");
        for (position, field) in changed_lance {
            lance.fields[position] = field;
        }
        lance.fields.extend(added_lance.fields);
        lance.set_field_id(max_field_id);
        for (offset, field) in added.iter().enumerate() {
            self.index
                .insert(field.name().clone(), first_added + offset);
        }
        self.schema = Some((arrow, lance));
        self.generation += 1;
        Ok(())
    }

    /// Open a fragment file for the group at `index`, with the columns of
    /// the group, and stream the staged rows of the group to it.
    #[tracing::instrument(level = "debug", skip_all, fields(columns = self.groups[index].names.len()))]
    async fn open(&mut self, index: usize) -> Result<()> {
        self.evolve().await?;
        let positions = self.positions(&self.groups[index].names)?;
        let (arrow, lance) = self.schema.as_ref().expect("a staged row has a schema");
        let fields: Vec<FieldRef> = positions
            .iter()
            .map(|&position| arrow.fields()[position].clone())
            .collect();
        let present = Arc::new(Schema::new_with_metadata(fields, arrow.metadata().clone()));
        // A struct keeps all its children: Lance 11 cannot read a
        // fragment whose struct has fewer children than the table.
        let projected = LanceSchema {
            fields: positions
                .iter()
                .map(|&position| lance.fields[position].clone())
                .collect(),
            metadata: lance.metadata.clone(),
        };
        // Lance splits the buffer over the columns: keep a useful page size.
        let buffer = (self.options.write_buffer_bytes as u64)
            .max(positions.len() as u64 * MIN_COLUMN_BUFFER);
        let params = WriteParams {
            mode: LanceWriteMode::Append,
            data_storage_version: Some(FILE_VERSION),
            store_params: store_params(&self.options.storage_options),
            file_writer_options: Some(FileWriterOptions {
                data_cache_bytes: Some(buffer),
                ..Default::default()
            }),
            ..Default::default()
        };
        let uri = self.uri.clone();
        let (sender, mut receiver) = mpsc::channel::<RecordBatch>(FILE_QUEUE);
        let schema = present.clone();
        let task = tokio::spawn(async move {
            // Lance reads the batches on a thread that can block.
            let batches = std::iter::from_fn(move || receiver.blocking_recv().map(Ok));
            let reader = RecordBatchIterator::new(batches, schema);
            let fragments = FragmentCreateBuilder::new(&uri)
                .schema(&projected)
                .write_params(&params)
                .write_fragments(reader)
                .await?;
            Ok(fragments)
        });
        let group = &mut self.groups[index];
        group.file = Some(OpenFile {
            sender,
            task,
            memory: present.index_of(MEMORY_COLUMN).is_ok(),
            schema: present,
            bytes: 0,
            generation: self.generation,
        });
        group.staged_bytes = 0;
        for (batch, bytes) in std::mem::take(&mut group.staged) {
            self.send(index, batch, bytes).await?;
        }
        Ok(())
    }

    /// Stream `batch` to the open file of the group at `index`. Waits when
    /// the file write is slower than the rows.
    async fn send(&mut self, index: usize, batch: RecordBatch, bytes: usize) -> Result<()> {
        let group = &mut self.groups[index];
        let file = group.file.as_mut().expect("an open file");
        let mut conformed = conform_batch(&batch, &file.schema)?;
        // The size of each row with the absent columns of this file.
        if file.memory {
            conformed = add_memory(&conformed)?;
        }
        file.bytes += bytes;
        if file.sender.send(conformed).await.is_ok() {
            return Ok(());
        }
        // The file write stopped: its result holds the error.
        let file = group.file.take().expect("an open file");
        drop(file.sender);
        file.task.await??;
        Err(Error::InvalidArgument(
            "a fragment write stopped before the end of its rows".to_string(),
        ))
    }

    /// Close the open file of the group at `index`. The file completes in
    /// the background. Wait for the oldest file when too many complete.
    async fn close(&mut self, index: usize) -> Result<()> {
        let group = &mut self.groups[index];
        let Some(file) = group.file.take() else {
            return Ok(());
        };
        tracing::debug!(bytes = file.bytes, "close a fragment file");
        // The next file of the group gets only the columns of its own rows.
        group.names.clear();
        group.widest = 0;
        drop(file.sender);
        self.pending.push_back(file.task);
        while self.pending.len() > self.options.write_parallelism.max(1) {
            self.wait_oldest().await?;
        }
        Ok(())
    }

    /// Write all rows of the group at `index` and remove the group.
    async fn flush(&mut self, index: usize) -> Result<()> {
        if self.groups[index].file.is_none() && !self.groups[index].staged.is_empty() {
            self.open(index).await?;
        }
        self.close(index).await?;
        self.groups.remove(index);
        Ok(())
    }

    /// The positions in the staged schema of the columns `names`, in the
    /// order of the staged schema.
    fn positions(&self, names: &HashSet<String>) -> Result<Vec<usize>> {
        let mut positions = names
            .iter()
            .map(|name| {
                self.index
                    .get(name)
                    .copied()
                    .ok_or_else(|| Error::InvalidTable(format!("no staged field '{name}'")))
            })
            .collect::<Result<Vec<usize>>>()?;
        positions.sort_unstable();
        Ok(positions)
    }

    /// Add the staged fields that the table lacks to the table, and take the
    /// field ids of the table. Fragments then always use the ids of the table.
    ///
    /// A Project commit adds the fields: Lance validates a Merge commit, also
    /// that of `add_columns`, in a time that grows with the square of the
    /// schema fields.
    async fn evolve(&mut self) -> Result<()> {
        let (Some(base), Some((_, lance))) = (self.base.as_mut(), self.schema.as_ref()) else {
            return Ok(());
        };
        // A commit makes a table version, which a detached write must not
        // do. The final commit then adds the new fields.
        if self.overwrite || self.detached {
            return Ok(());
        }
        // New fields, also new struct children, get ids above those of the table.
        if lance.max_field_id() <= base.schema().max_field_id() {
            return Ok(());
        }
        commit_schema(base, lance.clone(), false).boxed().await?;
        let schema = (Schema::from(base.schema()), base.schema().clone());
        self.set_schema(schema.0, schema.1);
        Ok(())
    }

    /// Wait for the oldest fragment write and keep its fragments.
    async fn wait_oldest(&mut self) -> Result<()> {
        let Some(task) = self.pending.pop_front() else {
            return Ok(());
        };
        let fragments = task.await??;
        self.fragments.extend(fragments);
        Ok(())
    }

    /// The highest field id of the table that this writer appends to.
    fn base_max_field_id(&self) -> Option<i32> {
        match (&self.base, self.overwrite) {
            (Some(dataset), false) => Some(dataset.manifest.max_field_id()),
            _ => None,
        }
    }

    /// Commit all written rows in one new table version.
    ///
    /// Without rows, a new table or an overwrite fails, and an append returns
    /// the table unchanged.
    #[tracing::instrument(skip_all, fields(uri = %self.uri), err)]
    pub async fn finish(mut self) -> Result<Dataset> {
        if let Some(error) = &self.failed {
            return Err(Error::WriterFailed(error.clone()));
        }
        // Boxed without its type: the commit future is large, and its full
        // type would exceed the compiler's layout and Send depth for callers.
        let dataset = self.commit().boxed().await?;
        match (self.detached, self.start_version) {
            (true, Some(start)) => publish(dataset, start).boxed().await,
            _ => Ok(dataset),
        }
    }

    /// Commit the staged rows. The writer then appends to the new version.
    #[tracing::instrument(level = "debug", skip_all, fields(uri = %self.uri))]
    async fn commit(&mut self) -> Result<Dataset> {
        while !self.groups.is_empty() {
            self.flush(0).boxed().await?;
        }
        while !self.pending.is_empty() {
            self.wait_oldest().await?;
        }
        let Some((_, schema)) = self.schema.clone().filter(|_| !self.fragments.is_empty()) else {
            return match (&self.base, self.overwrite) {
                (Some(dataset), false) => Ok(dataset.clone()),
                _ => Err(Error::InvalidArgument(format!(
                    "no rows to create the table at {}",
                    self.uri
                ))),
            };
        };
        let fragments = std::mem::take(&mut self.fragments);
        let dataset = match (self.base.take(), self.overwrite) {
            (None, overwrite) => {
                // Another writer can create the table after `create`.
                let storage_options = &self.options.storage_options;
                if !overwrite && open_existing(&self.uri, storage_options).await?.is_some() {
                    return Err(Error::TableExists(self.uri.clone()));
                }
                let operation = overwrite_operation(numbered(fragments, 0), schema);
                let mut builder =
                    CommitBuilder::new(self.uri.as_str()).with_storage_format(FILE_VERSION);
                if let Some(params) = store_params(storage_options) {
                    builder = builder.with_store_params(params);
                }
                builder
                    .execute(Transaction::new(0, operation, None))
                    .await?
            }
            (Some(base), true) => {
                let version = base.version().version;
                let operation = overwrite_operation(numbered(fragments, 0), schema);
                CommitBuilder::new(Arc::new(base))
                    .with_detached(self.detached)
                    .execute(Transaction::new(version, operation, None))
                    .await?
            }
            // No new fields: new rows only, which Lance merges with concurrent appends.
            (Some(base), false) if schema.max_field_id() == base.schema().max_field_id() => {
                commit_rows(base, fragments, &schema, self.detached)
                    .boxed()
                    .await?
            }
            // New fields of a detached write: commit the schema, then the rows.
            (Some(mut base), false) => {
                commit_schema(&mut base, schema.clone(), self.detached)
                    .boxed()
                    .await?;
                commit_rows(base, fragments, &schema, self.detached)
                    .boxed()
                    .await?
            }
        };
        tracing::info!(version = dataset.version().version, "committed the rows");
        self.base = Some(dataset.clone());
        self.overwrite = false;
        self.set_schema(Schema::from(dataset.schema()), dataset.schema().clone());
        Ok(dataset)
    }

    /// Drop all written rows without a commit. Stops the fragment writes
    /// that run. A drop of the writer does the same.
    pub fn abort(self) {}
}

impl Drop for NdWriter {
    /// Stop the fragment writes that run. Their rows are never committed.
    fn drop(&mut self) {
        let open = self.groups.iter().filter_map(|group| group.file.as_ref());
        for task in open.map(|file| &file.task).chain(&self.pending) {
            task.abort();
        }
    }
}

/// The position of each top-level field of `schema`, by name.
fn name_index(schema: &Schema) -> HashMap<String, usize> {
    schema
        .fields()
        .iter()
        .enumerate()
        .map(|(position, field)| (field.name().clone(), position))
        .collect()
}

/// `rows` split into runs of consecutive rows with the same variables, in
/// the order of the rows.
fn runs(rows: &[NdRecordBatch]) -> Vec<&[NdRecordBatch]> {
    let mut runs = Vec::new();
    let mut start = 0;
    for end in 1..=rows.len() {
        if end == rows.len() || rows[end].schema() != rows[start].schema() {
            runs.push(&rows[start..end]);
            start = end;
        }
    }
    runs
}

/// The most columns of a fragment, as a multiple of its widest batch. A
/// fragment then holds at most this many absent values per value.
const CLUSTER_WIDTH: usize = 4;

/// The columns that a fragment can always hold, also with narrow batches.
const CLUSTER_MIN_COLUMNS: usize = 64;

/// The most columns of a fragment whose widest batch has `widest` columns.
fn cluster_limit(widest: usize) -> usize {
    (CLUSTER_WIDTH * widest).max(CLUSTER_MIN_COLUMNS)
}

/// The batches that wait in the queue of an open file.
const FILE_QUEUE: usize = 2;

/// The least bytes that Lance buffers per column of an open file.
const MIN_COLUMN_BUFFER: u64 = 256 << 10;

/// Rows with similar variables, with the union of their columns.
#[derive(Default)]
struct Group {
    names: HashSet<String>,
    widest: usize,
    /// The first rows of the next file, with their sizes in memory.
    staged: Vec<(RecordBatch, usize)>,
    staged_bytes: usize,
    file: Option<OpenFile>,
}

impl Group {
    /// The columns of `batch` that the group lacks, or `None` when the
    /// union then passes [`cluster_limit`].
    fn new_columns(&self, batch: &RecordBatch) -> Option<usize> {
        let schema = batch.schema();
        let new = schema
            .fields()
            .iter()
            .filter(|field| !self.names.contains(field.name()))
            .count();
        let limit = cluster_limit(self.widest.max(batch.num_columns()));
        (self.names.len() + new <= limit).then_some(new)
    }

    fn add_names(&mut self, batch: &RecordBatch) {
        let schema = batch.schema();
        for field in schema.fields() {
            if !self.names.contains(field.name()) {
                self.names.insert(field.name().clone());
            }
        }
        self.widest = self.widest.max(batch.num_columns());
    }

    /// The size in memory of the rows that are not in a closed file.
    fn bytes(&self) -> usize {
        self.staged_bytes + self.file.as_ref().map_or(0, |file| file.bytes)
    }
}

/// A fragment file that a task writes from a queue of batches.
struct OpenFile {
    sender: mpsc::Sender<RecordBatch>,
    task: JoinHandle<Result<Vec<Fragment>>>,
    /// The columns of the file.
    schema: SchemaRef,
    /// `true` when the file has the memory column.
    memory: bool,
    /// The size in memory of the rows in the file.
    bytes: usize,
    /// The generation of the staged schema that `schema` agrees with.
    generation: u64,
}

/// `batch` with a nullable `__global_attrs__` field, as [`crate::encode_rows`]
/// gives it. Lance fills new attributes of older fragments with nulls, and
/// a read fails when the field is not nullable.
fn nullable_global_attributes(batch: RecordBatch) -> Result<RecordBatch> {
    let schema = batch.schema();
    let Some((index, field)) = schema.column_with_name(GLOBAL_ATTRIBUTES_FIELD) else {
        return Ok(batch);
    };
    if field.is_nullable() {
        return Ok(batch);
    }
    let mut fields: Vec<FieldRef> = schema.fields().iter().cloned().collect();
    fields[index] = Arc::new(field.clone().with_nullable(true));
    let schema = Schema::new_with_metadata(fields, schema.metadata().clone());
    Ok(RecordBatch::try_new(
        Arc::new(schema),
        batch.columns().to_vec(),
    )?)
}

/// The most tries of a row commit that a concurrent commit preempts.
const MAX_COMMIT_ATTEMPTS: usize = 10;

/// Commit `fragments` as new rows of `base`, with the fields of `staged`.
///
/// The commit is an `Update` with new fragments only. Lance merges it with
/// concurrent appends, deletes and compactions. A concurrent schema change,
/// for example a widen, makes Lance reject it. Then the writer checks that
/// the table still has each field of the fragments, and tries again. A
/// `detached` commit makes a detached version, which has no concurrent commits.
#[tracing::instrument(level = "debug", skip_all, fields(fragments = fragments.len()))]
async fn commit_rows(
    mut base: Dataset,
    fragments: Vec<Fragment>,
    staged: &LanceSchema,
    detached: bool,
) -> Result<Dataset> {
    for attempt in 1..=MAX_COMMIT_ATTEMPTS {
        check_fields(&base, &fragments, staged)?;
        let operation = Operation::Update {
            removed_fragment_ids: Vec::new(),
            updated_fragments: Vec::new(),
            new_fragments: fragments.clone(),
            fields_modified: Vec::new(),
            compacted_sstables: Vec::new(),
            fields_for_preserving_frag_bitmap: Vec::new(),
            update_mode: None,
            inserted_rows_filter: None,
            updated_fragment_offsets: None,
            mem_wal_dir_id: None,
        };
        let version = base.version().version;
        match CommitBuilder::new(Arc::new(base.clone()))
            .with_detached(detached)
            .execute(Transaction::new(version, operation, None))
            .await
        {
            Ok(dataset) => return Ok(dataset),
            Err(lance::Error::RetryableCommitConflict { .. })
                if attempt < MAX_COMMIT_ATTEMPTS && !detached =>
            {
                tracing::debug!(attempt, "a concurrent commit preempted the rows, try again");
                base.checkout_latest().await?;
            }
            Err(error) => return Err(error.into()),
        }
    }
    unreachable!("the last attempt returns")
}

/// Make the detached version `staged` the table version, in one Restore
/// commit. Fails and commits nothing when the table changed after
/// `start_version`.
#[tracing::instrument(level = "debug", skip_all, fields(uri = %staged.uri()), err)]
async fn publish(mut staged: Dataset, start_version: u64) -> Result<Dataset> {
    let latest = staged.latest_version_id().await?;
    if latest != start_version {
        return Err(Error::CommitConflict {
            retryable: false,
            source: Box::new(lance::Error::invalid_input(format!(
                "with defer_promotion, the table must stay at version {start_version} \
                 until finish, but another writer committed version {latest}, \
                 nothing is committed"
            ))),
        });
    }
    // A Restore does not conflict with a concurrent commit, it replaces it.
    staged.restore().await?;
    tracing::info!(
        version = staged.version().version,
        "committed the rows and the widens"
    );
    Ok(staged)
}

/// Fails when `table` lacks a field that the data files of `fragments` hold.
/// A widen gives a variable new field ids, so rows with the old ids would
/// read as absent.
fn check_fields(table: &Dataset, fragments: &[Fragment], staged: &LanceSchema) -> Result<()> {
    let ids: HashSet<i32> = table.schema().field_ids().into_iter().collect();
    let lost = fragments
        .iter()
        .flat_map(|fragment| fragment.files.iter())
        .flat_map(|file| file.fields.iter())
        .find(|id| **id >= 0 && !ids.contains(*id));
    match lost {
        Some(id) => Err(Error::SchemaMismatch(format!(
            "the table changed or dropped '{}' during the write, nothing is committed",
            staged
                .field_path(*id)
                .unwrap_or_else(|_| format!("field {id}"))
        ))),
        None => Ok(()),
    }
}

/// Give the fragments ids from `first_id` on. Lance assigns ids only for appends.
fn numbered(mut fragments: Vec<Fragment>, first_id: u64) -> Vec<Fragment> {
    for (id, fragment) in (first_id..).zip(&mut fragments) {
        fragment.id = id;
    }
    fragments
}

fn overwrite_operation(fragments: Vec<Fragment>, schema: LanceSchema) -> Operation {
    Operation::Overwrite {
        fragments,
        schema,
        config_upsert_values: None,
        initial_bases: None,
    }
}

/// The table at `uri`, or `None` when it does not exist.
pub(crate) async fn open_existing(uri: &str, options: &StorageOptions) -> Result<Option<Dataset>> {
    match open_dataset(uri, options).await {
        Ok(dataset) => Ok(Some(dataset)),
        Err(lance::Error::DatasetNotFound { .. }) => Ok(None),
        Err(error) => Err(error.into()),
    }
}
