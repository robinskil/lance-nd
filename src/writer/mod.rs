//! Write nd record batches in several calls and commit them once.

mod commit;
mod groups;
mod staged;

use std::collections::VecDeque;
use std::pin::pin;
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::{FieldRef, Schema};
use futures::{FutureExt, Stream};
use lance::Dataset;
use lance::dataset::CommitBuilder;
use lance::dataset::transaction::Transaction;
use lance::table::format::Fragment;
use lance_file::version::LanceFileVersion;
use nd_arrow_array::NdRecordBatch;
use nd_arrow_array::extension::{GLOBAL_ATTRIBUTES_FIELD, is_global_attributes_field};
use tokio::task::JoinHandle;

pub(crate) use self::commit::open_existing;
use self::commit::{commit_rows, numbered, overwrite_operation, publish};
use self::groups::{Group, MAX_FILES, choose, costliest, largest, least_recent};
use self::staged::StagedSchema;
use crate::cast::Casting;
use crate::encode::{RowDecoder, encode_rows};
use crate::error::{Error, Result};
use crate::format::upgrade_format;
use crate::memory::batch_memory;
use crate::options::ColumnOptions;
use crate::stats::{STATS_PREFIX, is_stats_name};
use crate::store::store_params;
use crate::stream::FragmentStream;
use crate::widen::{commit_schema, promotions, widen_all};
use crate::write::{
    FILE_VERSION, WriteMode, WriteOptions, check_file_version, new_table_defaults, next_group,
    prepare_batch, table_defaults, table_file_version, table_has_stats,
};

/// The most bytes in memory of the held rows that the writer merges into
/// one batch. A merge copies the rows, so a chunk keeps that copy small.
const MERGE_BYTES: usize = 16 << 20;

/// The most write buffers of the size of a quarter of the memory limit:
/// a few busy fragments can each use that much.
const BUFFER_SHARES: usize = 4;

/// The bytes that Lance buffers per column of a later data file of a
/// fragment.
const EXTRA_COLUMN_BUFFER: usize = 1 << 20;

/// A writer that makes all its rows visible in one commit.
///
/// [`NdWriter::write`] holds rows in memory per open fragment, and streams
/// them to Lance when the rows and the write buffers of the open data files
/// pass [`WriteOptions::memory_limit`], or when a fragment reaches its size.
/// The new columns of the held rows of a fragment then go to one new data
/// file. Lance writes a page when a column buffer is full, so the writer
/// never holds a full fragment. The rule of [`crate::group`] selects the
/// fragment of a
/// row: a row joins a fragment that holds each of its variables, and its
/// other variables are absent. A row with new variables joins the fragment
/// that it shares the most variables with, up to
/// [`WriteOptions::max_group_variables`], and the fragment gets a new data
/// file for these variables. Else the row starts a new fragment. The writer
/// keeps up to [`WriteOptions::max_open_groups`] fragments open, so the
/// table does not keep the row order. A fragment closes when its rows reach
/// [`WriteOptions::target_fragment_bytes`] in memory. Up to
/// [`WriteOptions::write_parallelism`] closed fragments complete at the
/// same time. Readers do not see the fragments. [`NdWriter::finish`] closes
/// the rest and commits all of them in one new table version. The writer
/// must run on a Tokio runtime.
///
/// A shared append writer, the default, adds new fields to the table before
/// it writes the first data file with them, so readers can see new empty
/// columns before [`NdWriter::finish`]. Under [`Casting::Promote`], a write
/// that widens the table first commits the rows written before it. With
/// [`WriteOptions::exclusive`], these commits are detached Lance versions
/// that readers do not see, and `finish` makes the last one the table
/// version: the write is one commit.
///
/// A writer that is aborted or dropped commits no rows, and stops its
/// fragment writes. Its data files stay until a Lance cleanup removes them.
pub struct NdWriter {
    uri: String,
    /// The table at the start, for an append or an overwrite.
    base: Option<Dataset>,
    /// `true` when `finish` replaces the table.
    overwrite: bool,
    /// The version of the table when the writer starts.
    start_version: Option<u64>,
    /// `true` for an exclusive writer of an existing table: each commit is
    /// then a detached version until `finish`.
    detached: bool,
    defaults: ColumnOptions,
    /// The Lance file version of the data files.
    file_version: LanceFileVersion,
    /// `true` when the rows get stats.
    stats: bool,
    options: WriteOptions,
    /// The table schema with all staged fields.
    staged: StagedSchema,
    /// The open fragments and their rows.
    groups: Vec<Group>,
    /// Closed fragments that complete.
    pending: VecDeque<JoinHandle<Result<Vec<Fragment>>>>,
    fragments: Vec<Fragment>,
    /// The error of a failed fragment write. `finish` then fails too.
    failed: Option<Arc<Error>>,
    /// The count of rows that the writer has held.
    rows: u64,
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
            detached: options.exclusive && existing.is_some(),
            base: existing,
            overwrite,
            defaults: new_table_defaults(options.column_defaults.as_ref()),
            file_version: FILE_VERSION,
            stats: options.stats,
            options: options.clone(),
            staged: StagedSchema::default(),
            groups: Vec::new(),
            pending: VecDeque::new(),
            fragments: Vec::new(),
            failed: None,
            rows: 0,
        })
    }

    /// A writer that appends to the table at `uri`. Fails when the table
    /// does not exist. `options.mode` is ignored.
    #[tracing::instrument(skip_all, fields(uri = %uri), err)]
    pub async fn append(uri: &str, options: &WriteOptions) -> Result<Self> {
        let mut dataset = open_existing(uri, &options.storage_options)
            .await?
            .ok_or_else(|| Error::TableNotFound(uri.to_string()))?;
        upgrade_format(&mut dataset).await?;
        let defaults = table_defaults(&dataset, options)?;
        let file_version = table_file_version(&dataset);
        check_file_version(
            file_version,
            std::iter::once(&defaults).chain(options.column_options.values()),
        )?;
        let stats = table_has_stats(&dataset);
        let staged = StagedSchema::of(&dataset);
        Ok(Self {
            uri: uri.to_string(),
            start_version: Some(dataset.version().version),
            detached: options.exclusive,
            base: Some(dataset),
            overwrite: false,
            defaults,
            file_version,
            stats,
            options: options.clone(),
            staged,
            groups: Vec::new(),
            pending: VecDeque::new(),
            fragments: Vec::new(),
            failed: None,
            rows: 0,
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
                    let table = self.staged.view(&batch.schema());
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
        let table = self.staged.view(&batch.schema());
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
        let Some(table) = self.staged.view(&batch.schema()) else {
            return Ok(());
        };
        let widenings = promotions(batch, &table);
        if widenings.is_empty() {
            return Ok(());
        }
        let result = async {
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
            self.staged.set_table(dataset);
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
        self.staged.grow(&batches, self.base_max_field_id())?;
        for batch in batches {
            let result = self.add(batch).boxed().await;
            self.fail_on(result)?;
        }
        Ok(())
    }

    /// Hold `batch` in the group of the rule of [`crate::group`]. A group
    /// writes its rows when they reach the fragment size, and the writer
    /// writes rows when its memory passes [`WriteOptions::memory_limit`].
    async fn add(&mut self, batch: RecordBatch) -> Result<()> {
        let bytes = batch_memory(&batch) as usize;
        let max_variables = self.options.max_group_variables;
        let index = match choose(&self.groups, &batch, max_variables) {
            Some(index) => index,
            None => self.new_group().await?,
        };
        self.rows += batch.num_rows() as u64;
        self.groups[index].hold(batch, bytes, self.rows)?;
        if self.groups[index].bytes() >= self.options.target_fragment_bytes {
            self.write_held(index).await?;
        }
        self.keep_within_limit().await
    }

    /// The index of a new group. Above the limit of groups, the writer
    /// first writes and closes the group that got its last row the longest
    /// time ago, so that a busy group keeps its fragment.
    async fn new_group(&mut self) -> Result<usize> {
        while self.groups.len() >= self.options.max_open_groups.max(1) {
            let idle = least_recent(&self.groups, |_| true).expect("a group");
            self.flush(idle).await?;
        }
        self.groups.push(Group::default());
        Ok(self.groups.len() - 1)
    }

    /// The memory of the writer: the Arrow memory of the held rows and the
    /// Lance buffers.
    fn memory(&self) -> usize {
        let group = |group: &Group| group.held_memory() + group.buffer_bytes();
        self.groups.iter().map(group).sum()
    }

    /// Write held rows, and then close fragments, until the memory of the
    /// writer is within [`WriteOptions::memory_limit`]. A write of the most
    /// held rows frees the most memory without a close. Then the fragment
    /// with the most buffered bytes times idle rows closes, see
    /// [`costliest`]. One fragment always stays open, so that a small limit
    /// does not close a fragment per row.
    async fn keep_within_limit(&mut self) -> Result<()> {
        while self.memory() > self.options.memory_limit {
            let held = largest(&self.groups, Group::held_memory)
                .filter(|&index| self.groups[index].held_memory() > 0);
            let open = self.groups.iter().filter(|group| group.files() > 0).count();
            if let Some(index) = held {
                self.write_held(index).await?;
            } else if open > 1 {
                let costliest = costliest(&self.groups, self.rows);
                self.flush(costliest.expect("an open fragment")).await?;
            } else {
                break;
            }
        }
        Ok(())
    }

    /// Write the held rows of the group at `index` to its open fragment, in
    /// merged chunks of at most [`MERGE_BYTES`]. The fragment stays open
    /// for the next rows. It closes at [`WriteOptions::target_fragment_bytes`],
    /// and the rows after it go to a new fragment of the group.
    async fn write_held(&mut self, index: usize) -> Result<()> {
        let target = self.options.target_fragment_bytes;
        let mut held: VecDeque<(RecordBatch, usize)> = self.groups[index].take_held().into();
        self.prepare_files(index, &held).await?;
        while !held.is_empty() {
            // A chunk does not pass the size of the fragment.
            let room = target.saturating_sub(self.groups[index].written_bytes());
            let limit = MERGE_BYTES.min(room);
            let mut chunk = Vec::new();
            let mut bytes = 0;
            while let Some(&(_, size)) = held.front() {
                if !chunk.is_empty() && bytes + size > limit {
                    break;
                }
                let (batch, size) = held.pop_front().expect("a held batch");
                chunk.push(batch);
                bytes += size;
            }
            self.groups[index].send(&chunk, bytes).await?;
            if self.groups[index].written_bytes() >= target {
                self.close_fragment(index).await?;
                // The next fragment gets only the columns of its own rows.
                self.groups[index].reset_names(held.iter().map(|(batch, _)| batch));
                self.prepare_files(index, &held).await?;
            }
        }
        Ok(())
    }

    /// Give the data files of the group at `index` the columns that its
    /// `held` rows need, in one new data file: new top-level columns and new
    /// struct children. Closes the fragment first when a column changed in
    /// another way, or when the fragment can get no more data files.
    async fn prepare_files(
        &mut self,
        index: usize,
        held: &VecDeque<(RecordBatch, usize)>,
    ) -> Result<()> {
        if held.is_empty() {
            return Ok(());
        }
        let group = &self.groups[index];
        let parts = match group.missing_parts(|name| self.staged.field(name)) {
            Some(parts) if parts.is_empty() => return Ok(()),
            Some(parts) if group.files() < MAX_FILES => parts,
            _ => {
                self.close_fragment(index).await?;
                self.groups[index].reset_names(held.iter().map(|(batch, _)| batch));
                let names = self.groups[index].names();
                let fields = names.iter().map(|name| self.staged.field(name).cloned());
                let fields = fields.collect::<Option<Vec<_>>>();
                fields.ok_or_else(|| Error::InvalidTable("no staged field".into()))?
            }
        };
        self.add_file(index, &parts).await
    }

    /// Open a data file with the fields `parts` for the group at `index`.
    #[tracing::instrument(level = "debug", skip_all, fields(columns = parts.len()))]
    async fn add_file(&mut self, index: usize, parts: &[FieldRef]) -> Result<()> {
        self.evolve().await?;
        let (schema, projected) = self.staged.project(parts)?;
        // A busy fragment can use a quarter of the limit. The shared count
        // keeps all fragments together within the limit.
        let share = self.options.memory_limit / BUFFER_SHARES;
        let full = self.options.write_buffer_bytes.min(share.max(1));
        let buffer = match self.groups[index].files() {
            0 => full,
            _ => (parts.len() * EXTRA_COLUMN_BUFFER).min(full),
        };
        let stream = FragmentStream::open(
            self.uri.clone(),
            schema.clone(),
            projected,
            store_params(&self.options.storage_options),
            buffer,
            self.file_version,
        );
        self.groups[index].add_file(stream, schema).await
    }

    /// End the fragment of the group at `index`. Its data files complete
    /// in the background. Wait for the oldest fragment when too many
    /// complete. The group keeps its held rows.
    async fn close_fragment(&mut self, index: usize) -> Result<()> {
        let Some(task) = self.groups[index].close_files() else {
            return Ok(());
        };
        tracing::debug!("close a fragment");
        self.pending.push_back(task);
        while self.pending.len() > self.options.write_parallelism.max(1) {
            self.wait_oldest().await?;
        }
        Ok(())
    }

    /// Write all rows of the group at `index`, close its fragment and
    /// remove the group.
    async fn flush(&mut self, index: usize) -> Result<()> {
        self.write_held(index).await?;
        self.close_fragment(index).await?;
        self.groups.remove(index);
        Ok(())
    }

    /// Add the staged fields that the table lacks to the table, and take the
    /// field ids of the table. Fragments then always use the ids of the table.
    ///
    /// A Project commit adds the fields: Lance validates a Merge commit, also
    /// that of `add_columns`, in a time that grows with the square of the
    /// schema fields.
    async fn evolve(&mut self) -> Result<()> {
        let (Some(base), Some(lance)) = (self.base.as_mut(), self.staged.lance()) else {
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
        self.staged.set_table(base);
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
        let Some(schema) = self
            .staged
            .lance()
            .cloned()
            .filter(|_| !self.fragments.is_empty())
        else {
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
                    .with_storage_format(FILE_VERSION)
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
        self.staged.set_table(&dataset);
        Ok(dataset)
    }

    /// Drop all written rows without a commit. Stops the fragment writes
    /// that run. A drop of the writer does the same.
    pub fn abort(self) {}
}

impl Drop for NdWriter {
    /// Stop the fragment writes that run. Their rows are never committed.
    fn drop(&mut self) {
        for group in &self.groups {
            group.abort();
        }
        for task in &self.pending {
            task.abort();
        }
    }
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
