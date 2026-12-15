//! Write a stream of record batches as Lance fragments.

use arrow::array::{RecordBatch, RecordBatchIterator};
use arrow::datatypes::SchemaRef;
use lance::dataset::fragment::write::FragmentCreateBuilder;
use lance::dataset::{WriteMode, WriteParams};
use lance::io::ObjectStoreParams;
use lance::table::format::Fragment;
use lance_core::datatypes::Schema as LanceSchema;
use lance_file::version::LanceFileVersion;
use lance_file::writer::FileWriterOptions;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::error::{Error, Result};

/// The batches that wait in the queue of a fragment stream.
const QUEUE: usize = 2;

/// The least bytes that Lance buffers per leaf column of a fragment stream.
/// Lance splits its buffer evenly over the leaf columns, also the nested
/// ones, so this keeps a page of a wide file large enough to compress well.
const MIN_LEAF_BUFFER: u64 = 64 << 10;

/// A task that writes the batches of a queue as Lance fragments. Lance
/// writes a page when a column buffer is full, so the task holds about
/// `buffer_bytes` in memory, not a full fragment.
pub(crate) struct FragmentStream {
    sender: mpsc::Sender<RecordBatch>,
    task: JoinHandle<Result<Vec<Fragment>>>,
    /// The bytes that Lance buffers for the file.
    buffer: usize,
}

impl FragmentStream {
    /// Start a write of batches of `schema` to the table at `uri`.
    /// `projected` has the Lance fields of `schema`, with the field ids of
    /// the table. `version` is the Lance file version of the table. Must
    /// run on a Tokio runtime.
    pub(crate) fn open(
        uri: String,
        schema: SchemaRef,
        projected: LanceSchema,
        store_params: Option<ObjectStoreParams>,
        buffer_bytes: usize,
        version: LanceFileVersion,
    ) -> Self {
        let leaves = projected
            .fields_pre_order()
            .filter(|field| field.children.is_empty())
            .count();
        let buffer = (buffer_bytes as u64).max(leaves as u64 * MIN_LEAF_BUFFER);
        let params = WriteParams {
            mode: WriteMode::Append,
            data_storage_version: Some(version),
            // One stream is one data file: Lance must not start a second.
            max_rows_per_file: u32::MAX as usize,
            store_params,
            file_writer_options: Some(FileWriterOptions {
                data_cache_bytes: Some(buffer),
                ..Default::default()
            }),
            ..Default::default()
        };
        let (sender, mut receiver) = mpsc::channel::<RecordBatch>(QUEUE);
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
        Self {
            sender,
            task,
            buffer: buffer as usize,
        }
    }

    /// Add `batch` to the queue. Waits when the write is slower than the
    /// batches. Fails with the error of the write when the write stopped.
    pub(crate) async fn send(&mut self, batch: RecordBatch) -> Result<()> {
        if self.sender.send(batch).await.is_ok() {
            return Ok(());
        }
        // The write stopped: its result holds the error.
        (&mut self.task).await??;
        Err(Error::InvalidArgument(
            "a fragment write stopped before the end of its rows".to_string(),
        ))
    }

    /// The bytes that Lance buffers for the file before it writes pages.
    pub(crate) fn buffer_bytes(&self) -> usize {
        self.buffer
    }

    /// End the stream. The task then completes the fragments.
    pub(crate) fn close(self) -> JoinHandle<Result<Vec<Fragment>>> {
        self.task
    }

    /// Stop the write. Its rows are never committed.
    pub(crate) fn abort(&self) {
        self.task.abort();
    }
}
