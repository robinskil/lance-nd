//! Python bindings for lance-nd.
//!
//! The module `lance_nd._lance_nd` holds the native classes. The Python
//! package `lance_nd` wraps them. The package `nd_arrow_array` converts
//! between xarray datasets and nd record batches.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::datatypes::{DataType, Schema};
use arrow::ffi_stream::ArrowArrayStreamReader;
use arrow::pyarrow::{FromPyArrow, PyArrowType, ToPyArrow};
use futures::stream::BoxStream;
use futures::{StreamExt, stream};
use lance::Dataset;
use lance_datafusion::planner::Planner;
use lance_nd::datafusion::common::DFSchema;
use lance_nd::datafusion::prelude::{SessionConfig, SessionContext};
use lance_nd::encode_rows;
use lance_nd::has_stats;
use lance_nd::{
    ByteStreamSplit, Casting, ColumnOptions, CompactOptions, Compression, NdWriter,
    StructuralEncoding, WriteMode, WriteOptions, scan, take, variables,
};
use nd_arrow_array::NdRecordBatch;
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;
use tokio::runtime::Runtime;

create_exception!(_lance_nd, LanceNdError, PyException);
create_exception!(_lance_nd, TableNotFoundError, LanceNdError);
create_exception!(_lance_nd, TableExistsError, LanceNdError);
create_exception!(_lance_nd, InvalidTableError, LanceNdError);
create_exception!(_lance_nd, SchemaMismatchError, LanceNdError);
create_exception!(_lance_nd, CommitConflictError, LanceNdError);

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(|| Runtime::new().expect("a Tokio runtime"))
}

fn to_py(error: lance_nd::Error) -> PyErr {
    let message = error.to_string();
    // A failed writer raises the class of the error that made it fail.
    let mut cause = &error;
    while let lance_nd::Error::WriterFailed(inner) = cause {
        cause = inner;
    }
    match cause {
        lance_nd::Error::TableNotFound(_) => TableNotFoundError::new_err(message),
        lance_nd::Error::TableExists(_) => TableExistsError::new_err(message),
        lance_nd::Error::InvalidTable(_) => InvalidTableError::new_err(message),
        lance_nd::Error::SchemaMismatch(_) => SchemaMismatchError::new_err(message),
        lance_nd::Error::CommitConflict { .. } => CommitConflictError::new_err(message),
        _ => LanceNdError::new_err(message),
    }
}

fn closed() -> PyErr {
    LanceNdError::new_err("writer is closed")
}

/// Run `future` on the runtime without the GIL.
fn block_on<F: Future + Send>(py: Python<'_>, future: F) -> F::Output
where
    F::Output: Send,
{
    py.detach(|| runtime().block_on(future))
}

/// A writer that makes all its datasets visible in one commit at `finish()`.
#[pyclass(module = "lance_nd._lance_nd")]
struct Writer {
    inner: Mutex<Option<NdWriter>>,
    uri: String,
}

impl Writer {
    fn take(&self) -> PyResult<NdWriter> {
        self.inner.lock().unwrap().take().ok_or_else(closed)
    }

    /// Run `write` on the open writer without the GIL.
    fn run<F>(&self, py: Python<'_>, write: impl FnOnce(NdWriter) -> F) -> PyResult<()>
    where
        F: Future<Output = (NdWriter, lance_nd::Result<()>)> + Send,
    {
        let (writer, result) = block_on(py, write(self.take()?));
        // The writer stays open after a failed write; its finish() then fails.
        *self.inner.lock().unwrap() = Some(writer);
        result.map_err(to_py)
    }
}

/// The record batches of `data`, which has the Arrow C stream or array interface.
fn read_arrow(data: &Bound<'_, PyAny>) -> PyResult<Vec<RecordBatch>> {
    if data.hasattr("__arrow_c_stream__")? {
        ArrowArrayStreamReader::from_pyarrow_bound(data)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| to_py(error.into()))
    } else {
        Ok(vec![RecordBatch::from_pyarrow_bound(data)?])
    }
}

#[pymethods]
impl Writer {
    /// A writer for a new table. `mode` is "create" or "overwrite".
    /// `stats` stores the min and max of each variable per row. `casting`
    /// is "no", "safe", "same_kind" or "promote".
    #[staticmethod]
    #[pyo3(signature = (
        uri,
        mode = "create",
        column_defaults = None,
        column_options = None,
        stats = false,
        target_fragment_bytes = None,
        write_parallelism = None,
        casting = "no",
        storage_options = None,
        exclusive = false,
        max_group_variables = None,
        max_open_groups = None,
        memory_limit = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn create(
        py: Python<'_>,
        uri: String,
        mode: &str,
        column_defaults: Option<&Bound<'_, PyDict>>,
        column_options: Option<&Bound<'_, PyDict>>,
        stats: bool,
        target_fragment_bytes: Option<usize>,
        write_parallelism: Option<usize>,
        casting: &str,
        storage_options: Option<HashMap<String, String>>,
        exclusive: bool,
        max_group_variables: Option<usize>,
        max_open_groups: Option<usize>,
        memory_limit: Option<usize>,
    ) -> PyResult<Self> {
        let mode = match mode {
            "create" => WriteMode::Create,
            "overwrite" => WriteMode::Overwrite,
            other => {
                return Err(PyValueError::new_err(format!(
                    "mode must be 'create' or 'overwrite', not '{other}'"
                )));
            }
        };
        let options = fragment_options(
            WriteOptions {
                mode,
                column_defaults: column_defaults.map(parse_options).transpose()?,
                column_options: parse_column_options(column_options)?,
                stats,
                casting: parse_casting(casting)?,
                exclusive,
                storage_options: storage_options.unwrap_or_default(),
                max_group_variables: max_group_variables
                    .unwrap_or(WriteOptions::default().max_group_variables),
                max_open_groups: max_open_groups.unwrap_or(WriteOptions::default().max_open_groups),
                memory_limit: memory_limit.unwrap_or(WriteOptions::default().memory_limit),
                ..Default::default()
            },
            target_fragment_bytes,
            write_parallelism,
        );
        let writer = block_on(py, NdWriter::create(&uri, &options)).map_err(to_py)?;
        Ok(Self {
            inner: Mutex::new(Some(writer)),
            uri,
        })
    }

    /// A writer that appends to an existing table.
    #[staticmethod]
    #[pyo3(signature = (
        uri,
        column_options = None,
        target_fragment_bytes = None,
        write_parallelism = None,
        casting = "no",
        storage_options = None,
        exclusive = false,
        max_group_variables = None,
        max_open_groups = None,
        memory_limit = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn append(
        py: Python<'_>,
        uri: String,
        column_options: Option<&Bound<'_, PyDict>>,
        target_fragment_bytes: Option<usize>,
        write_parallelism: Option<usize>,
        casting: &str,
        storage_options: Option<HashMap<String, String>>,
        exclusive: bool,
        max_group_variables: Option<usize>,
        max_open_groups: Option<usize>,
        memory_limit: Option<usize>,
    ) -> PyResult<Self> {
        let options = fragment_options(
            WriteOptions {
                column_options: parse_column_options(column_options)?,
                casting: parse_casting(casting)?,
                exclusive,
                storage_options: storage_options.unwrap_or_default(),
                max_group_variables: max_group_variables
                    .unwrap_or(WriteOptions::default().max_group_variables),
                max_open_groups: max_open_groups.unwrap_or(WriteOptions::default().max_open_groups),
                memory_limit: memory_limit.unwrap_or(WriteOptions::default().memory_limit),
                ..Default::default()
            },
            target_fragment_bytes,
            write_parallelism,
        );
        let writer = block_on(py, NdWriter::append(&uri, &options)).map_err(to_py)?;
        Ok(Self {
            inner: Mutex::new(Some(writer)),
            uri,
        })
    }

    /// Write Arrow data in the nd-arrow format, one dataset per row,
    /// without a commit. `data` has the Arrow C stream or array interface.
    fn write(&self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let batches = read_arrow(data)?;
        self.run(py, |mut writer| async move {
            for batch in batches {
                if let Err(error) = writer.write_batch(batch).await {
                    return (writer, Err(error));
                }
            }
            (writer, Ok(()))
        })
    }

    /// Write `rows`, each Arrow data in the nd-arrow format, as one group of
    /// datasets without a commit.
    fn write_rows(&self, py: Python<'_>, rows: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
        let mut decoded = Vec::new();
        for row in &rows {
            for batch in read_arrow(row)? {
                decoded.extend(
                    NdRecordBatch::try_from_record_batch(&batch)
                        .map_err(|error| to_py(error.into()))?,
                );
            }
        }
        self.run(py, |mut writer| async move {
            let result = writer
                .write(stream::iter(decoded.into_iter().map(Ok)))
                .await;
            (writer, result)
        })
    }

    /// Commit all written datasets in one new table version.
    fn finish(&self, py: Python<'_>) -> PyResult<Table> {
        let writer = self.take()?;
        let dataset = block_on(py, writer.finish()).map_err(to_py)?;
        Ok(Table {
            dataset,
            uri: self.uri.clone(),
        })
    }

    /// Drop all written datasets without a commit.
    fn abort(&self) -> PyResult<()> {
        self.take()?.abort();
        Ok(())
    }
}

/// A lance-nd table at one version.
#[pyclass(module = "lance_nd._lance_nd")]
struct Table {
    dataset: Dataset,
    uri: String,
}

#[pymethods]
impl Table {
    /// Open the table at `uri`. `storage_options` are the Lance storage
    /// options, for example the credentials of an object store.
    #[staticmethod]
    #[pyo3(signature = (uri, storage_options = None))]
    fn open(
        py: Python<'_>,
        uri: String,
        storage_options: Option<HashMap<String, String>>,
    ) -> PyResult<Self> {
        let options = storage_options.unwrap_or_default();
        let dataset = block_on(py, lance_nd::open_with(&uri, &options)).map_err(to_py)?;
        Ok(Self { dataset, uri })
    }

    /// The uri of the table.
    #[getter]
    fn uri(&self) -> &str {
        &self.uri
    }

    /// The Lance version of the table.
    #[getter]
    fn version(&self) -> u64 {
        self.dataset.version().version
    }

    /// `true` when the table stores the min and max of each variable per row.
    #[getter]
    fn has_stats(&self) -> bool {
        has_stats(&self.dataset.schema().into())
    }

    /// The number of Lance fragments of the table.
    #[getter]
    fn num_fragments(&self) -> usize {
        self.dataset.get_fragments().len()
    }

    /// The number of datasets in the table.
    fn count_rows(&self, py: Python<'_>) -> PyResult<usize> {
        block_on(py, self.dataset.count_rows(None))
            .map_err(|error| to_py(lance_nd::Error::from(error)))
    }

    /// The names of the variables in the table.
    fn variables(&self) -> PyResult<Vec<String>> {
        let fields = variables(&self.dataset).map_err(to_py)?;
        Ok(fields.iter().map(|f| f.name().clone()).collect())
    }

    /// Read the datasets of the table as a stream of nd record batches.
    ///
    /// `filter` is an exact Lance SQL filter. `prune` is a Lance SQL filter
    /// whose `<variable>.values` parts use the stats to skip datasets.
    #[pyo3(signature = (
        project = None,
        filter = None,
        prune = None,
        limit = None,
        batch_size = None,
        batch_size_bytes = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        py: Python<'_>,
        project: Option<Vec<String>>,
        filter: Option<String>,
        prune: Option<String>,
        limit: Option<usize>,
        batch_size: Option<usize>,
        batch_size_bytes: Option<u64>,
    ) -> PyResult<Scanner> {
        // Python has no DataFusion expressions, so the filters are SQL text.
        let schema = Arc::new(Schema::from(self.dataset.schema()));
        let planner = Planner::new(schema.clone());
        let parse = |sql: &str| {
            planner
                .parse_filter(sql)
                .map_err(|error| to_py(lance_nd::Error::from(error)))
        };
        // Lance coerces literals to the column type, and fails for a literal
        // on `<variable>.values`. DataFusion parses without the coercion, and
        // keeps the case of names as Lance does.
        let config = SessionConfig::new()
            .set_bool("datafusion.sql_parser.enable_ident_normalization", false);
        let context = SessionContext::new_with_config(config);
        let parse_values = |sql: &str| {
            let expr = DFSchema::try_from(schema.as_ref().clone())
                .and_then(|schema| context.parse_sql_expr(sql, &schema));
            expr.map_err(|error| to_py(lance_nd::Error::from(lance::Error::from(error))))
        };
        let mut scanner = scan(&self.dataset);
        if let Some(project) = &project {
            let names: Vec<&str> = project.iter().map(String::as_str).collect();
            scanner = scanner.project(&names);
        }
        if let Some(filter) = &filter {
            scanner = scanner.lance_filter(parse(filter)?);
        }
        if let Some(prune) = &prune {
            scanner = scanner.filter_expr(parse_values(prune)?);
        }
        if let Some(limit) = limit {
            scanner = scanner.limit(limit);
        }
        if let Some(rows) = batch_size {
            scanner = scanner.batch_size(rows);
        }
        if let Some(bytes) = batch_size_bytes {
            scanner = scanner.batch_size_bytes(bytes);
        }
        let rows = block_on(py, scanner.try_into_stream()).map_err(to_py)?;
        Ok(Scanner {
            rows: Mutex::new(Some(rows)),
        })
    }

    /// Read the datasets at `offsets`, in the order given.
    ///
    /// The offset of a dataset is its position in a scan without a filter.
    #[pyo3(signature = (offsets, project = None))]
    fn take(
        &self,
        py: Python<'_>,
        offsets: Vec<u64>,
        project: Option<Vec<String>>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let names: Option<Vec<&str>> = project
            .as_ref()
            .map(|p| p.iter().map(String::as_str).collect());
        let rows = block_on(py, take(&self.dataset, &offsets, names.as_deref())).map_err(to_py)?;
        rows.iter()
            .map(|row| {
                let batch = encode_rows(std::slice::from_ref(row)).map_err(to_py)?;
                to_nd_batch(py, batch)
            })
            .collect()
    }

    /// Change the value type of `variable` to the wider type `to`.
    fn widen(
        &mut self,
        py: Python<'_>,
        variable: String,
        to: PyArrowType<DataType>,
    ) -> PyResult<()> {
        block_on(py, lance_nd::widen(&mut self.dataset, &variable, &to.0)).map_err(to_py)
    }

    /// The versions of the table that still have their files, oldest
    /// first, as `(version, timestamp)` pairs.
    fn versions(&self, py: Python<'_>) -> PyResult<Vec<(u64, std::time::SystemTime)>> {
        let versions = block_on(py, lance_nd::versions(&self.dataset)).map_err(to_py)?;
        Ok(versions
            .into_iter()
            .map(|v| (v.version, v.timestamp))
            .collect())
    }

    /// The table at `version`, to read.
    fn checkout(&self, py: Python<'_>, version: u64) -> PyResult<Self> {
        let dataset = block_on(py, lance_nd::checkout(&self.dataset, version)).map_err(to_py)?;
        Ok(Self {
            dataset,
            uri: self.uri.clone(),
        })
    }

    /// Make the content of `version` the latest version, in a new commit.
    fn restore(&mut self, py: Python<'_>, version: u64) -> PyResult<()> {
        block_on(py, lance_nd::restore(&mut self.dataset, version)).map_err(to_py)
    }

    /// Delete the datasets that match `predicate`, a Lance SQL filter.
    /// Returns the number of deleted datasets.
    fn delete(&mut self, py: Python<'_>, predicate: String) -> PyResult<u64> {
        block_on(py, lance_nd::delete(&mut self.dataset, &predicate)).map_err(to_py)
    }

    /// Merge small fragments, split large fragments and remove deleted datasets.
    #[pyo3(signature = (target_fragment_bytes = None, deleted_fraction = None, memory_limit = None, max_group_variables = None, small_fragment_bytes = None))]
    fn compact(
        &mut self,
        py: Python<'_>,
        target_fragment_bytes: Option<u64>,
        deleted_fraction: Option<f32>,
        memory_limit: Option<u64>,
        max_group_variables: Option<usize>,
        small_fragment_bytes: Option<u64>,
    ) -> PyResult<HashMap<&'static str, usize>> {
        let defaults = CompactOptions::default();
        let options = CompactOptions {
            target_fragment_bytes: target_fragment_bytes.unwrap_or(defaults.target_fragment_bytes),
            deleted_fraction: deleted_fraction.unwrap_or(defaults.deleted_fraction),
            memory_limit: memory_limit.unwrap_or(defaults.memory_limit),
            max_group_variables: max_group_variables.unwrap_or(defaults.max_group_variables),
            small_fragment_bytes: small_fragment_bytes.unwrap_or(defaults.small_fragment_bytes),
        };
        let metrics =
            block_on(py, lance_nd::compact(&mut self.dataset, &options)).map_err(to_py)?;
        Ok(HashMap::from([
            ("fragments_removed", metrics.fragments_removed),
            ("fragments_added", metrics.fragments_added),
            ("files_removed", metrics.files_removed),
            ("files_added", metrics.files_added),
        ]))
    }

    /// Remove the files of the table versions older than `older_than`.
    #[pyo3(signature = (older_than = Duration::from_secs(14 * 24 * 60 * 60)))]
    fn cleanup_old_versions(
        &self,
        py: Python<'_>,
        older_than: Duration,
    ) -> PyResult<HashMap<&'static str, u64>> {
        let stats = block_on(
            py,
            lance_nd::cleanup_old_versions(&self.dataset, older_than),
        )
        .map_err(to_py)?;
        Ok(HashMap::from([
            ("bytes_removed", stats.bytes_removed),
            ("old_versions", stats.old_versions),
        ]))
    }
}

/// A stream of nd record batches, one per dataset of the table.
#[pyclass(module = "lance_nd._lance_nd")]
struct Scanner {
    rows: Mutex<Option<BoxStream<'static, lance_nd::Result<NdRecordBatch>>>>,
}

#[pymethods]
impl Scanner {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The next dataset as an `nd_arrow_array.NdRecordBatch`.
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let mut rows = self.rows.lock().map_err(|_| closed())?;
        let Some(stream) = rows.as_mut() else {
            return Ok(None);
        };
        match block_on(py, stream.next()) {
            Some(row) => {
                let row = row.map_err(to_py)?;
                let batch = encode_rows(&[row]).map_err(to_py)?;
                Ok(Some(to_nd_batch(py, batch)?))
            }
            None => {
                *rows = None;
                Ok(None)
            }
        }
    }
}

/// The one-row `batch` as an `nd_arrow_array.NdRecordBatch`.
fn to_nd_batch(py: Python<'_>, batch: RecordBatch) -> PyResult<Py<PyAny>> {
    static FROM_ARROW: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let from_arrow = FROM_ARROW.get_or_try_init(py, || {
        let class = py.import("nd_arrow_array")?.getattr("NdRecordBatch")?;
        Ok::<_, PyErr>(class.getattr("from_arrow")?.unbind())
    })?;
    let rows = from_arrow.call1(py, (batch.to_pyarrow(py)?,))?;
    Ok(rows.bind(py).get_item(0)?.unbind())
}

/// The whole table as one nd-arrow record batch. For tests only.
#[pyfunction]
fn _scan_batch(py: Python<'_>, uri: String) -> PyResult<PyArrowType<RecordBatch>> {
    let batch = block_on(py, async {
        let dataset = Dataset::open(&uri).await?;
        let rows = scan(&dataset).try_collect().await?;
        encode_rows(&rows)
    })
    .map_err(to_py)?;
    Ok(PyArrowType(batch))
}

/// `options` with the fragment size and the write parallelism, when given.
fn parse_casting(casting: &str) -> PyResult<Casting> {
    match casting {
        "no" => Ok(Casting::No),
        "safe" => Ok(Casting::Safe),
        "same_kind" => Ok(Casting::SameKind),
        "promote" => Ok(Casting::Promote),
        other => Err(invalid(
            "casting",
            other,
            "'no', 'safe', 'same_kind' or 'promote'",
        )),
    }
}

fn fragment_options(
    mut options: WriteOptions,
    target_fragment_bytes: Option<usize>,
    write_parallelism: Option<usize>,
) -> WriteOptions {
    if let Some(bytes) = target_fragment_bytes {
        options.target_fragment_bytes = bytes;
    }
    if let Some(tasks) = write_parallelism {
        options.write_parallelism = tasks;
    }
    options
}

/// Encoding options for each named column.
fn parse_column_options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<HashMap<String, ColumnOptions>> {
    let Some(options) = options else {
        return Ok(HashMap::new());
    };
    options
        .iter()
        .map(|(name, value)| {
            let name: String = name.extract()?;
            let value = value.cast_into::<PyDict>().map_err(|_| {
                PyValueError::new_err(format!("the options of column '{name}' must be a dict"))
            })?;
            Ok((name, parse_options(&value)?))
        })
        .collect()
}

/// Encoding options of one column, with the keys of `ColumnOptions`.
fn parse_options(options: &Bound<'_, PyDict>) -> PyResult<ColumnOptions> {
    let mut parsed = ColumnOptions::default();
    let mut level: Option<i32> = None;
    for (key, value) in options.iter() {
        let key: String = key.extract()?;
        match key.as_str() {
            "compression" => {
                parsed.compression = Some(match value.extract::<String>()?.as_str() {
                    "none" => Compression::None,
                    "lz4" => Compression::Lz4,
                    "zstd" => Compression::Zstd { level: None },
                    "pcodec" => Compression::Pcodec { level: None },
                    other => {
                        return Err(invalid(&key, other, "'none', 'lz4', 'zstd' or 'pcodec'"));
                    }
                });
            }
            "compression_level" => level = Some(value.extract()?),
            "byte_stream_split" => {
                parsed.byte_stream_split = Some(match value.extract::<String>()?.as_str() {
                    "off" => ByteStreamSplit::Off,
                    "on" => ByteStreamSplit::On,
                    "auto" => ByteStreamSplit::Auto,
                    other => return Err(invalid(&key, other, "'off', 'on' or 'auto'")),
                });
            }
            "rle_threshold" => parsed.rle_threshold = Some(value.extract()?),
            "structural_encoding" => {
                parsed.structural_encoding = Some(match value.extract::<String>()?.as_str() {
                    "miniblock" => StructuralEncoding::MiniBlock,
                    "fullzip" => StructuralEncoding::FullZip,
                    other => return Err(invalid(&key, other, "'miniblock' or 'fullzip'")),
                });
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown column option '{other}'"
                )));
            }
        }
    }
    if let Some(level) = level {
        match parsed.compression {
            Some(Compression::Zstd { .. }) => {
                parsed.compression = Some(Compression::Zstd { level: Some(level) });
            }
            Some(Compression::Pcodec { .. }) => {
                parsed.compression = Some(Compression::Pcodec { level: Some(level) });
            }
            _ => {
                return Err(PyValueError::new_err(
                    "compression_level needs compression 'zstd' or 'pcodec'",
                ));
            }
        }
    }
    Ok(parsed)
}

fn invalid(key: &str, value: &str, expected: &str) -> PyErr {
    PyValueError::new_err(format!("{key} must be {expected}, not '{value}'"))
}

#[pymodule]
fn _lance_nd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("LanceNdError", m.py().get_type::<LanceNdError>())?;
    m.add(
        "TableNotFoundError",
        m.py().get_type::<TableNotFoundError>(),
    )?;
    m.add("TableExistsError", m.py().get_type::<TableExistsError>())?;
    m.add("InvalidTableError", m.py().get_type::<InvalidTableError>())?;
    m.add(
        "SchemaMismatchError",
        m.py().get_type::<SchemaMismatchError>(),
    )?;
    m.add(
        "CommitConflictError",
        m.py().get_type::<CommitConflictError>(),
    )?;
    m.add_class::<Writer>()?;
    m.add_class::<Table>()?;
    m.add_class::<Scanner>()?;
    m.add_function(wrap_pyfunction!(_scan_batch, m)?)?;
    Ok(())
}
