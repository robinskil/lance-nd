//! Read a Lance table as a stream of nd record batches.

use arrow::array::{RecordBatch, RecordBatchOptions};
use arrow::datatypes::{Field, Schema};
use std::sync::Arc;

use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use lance::Dataset;
use lance::dataset::ProjectionRequest;
use lance::dataset::scanner::{MaterializationStyle, Scanner};
use lance::deps::datafusion::logical_expr::Expr;
use lance::table::format::Fragment;
use lance_core::utils::tokio::{get_num_compute_intensive_cpus, spawn_cpu};
use nd_arrow_array::NdRecordBatch;
use nd_arrow_array::extension::GLOBAL_ATTRIBUTES_FIELD;

use crate::encode::{RowDecoder, variable_field};
use crate::error::{Error, Result};
use crate::format::check_format;
use crate::prune::prune_filter;
use crate::stats::is_stats_name;

/// The variables of the table, as logical fields typed by their values.
pub fn variables(dataset: &Dataset) -> Result<Vec<Field>> {
    check_format(dataset)?;
    Schema::from(dataset.schema())
        .fields()
        .iter()
        .filter(|f| f.name() != GLOBAL_ATTRIBUTES_FIELD && !is_stats_name(f.name()))
        .map(|f| variable_field(f))
        .collect()
}

/// A scan over the rows of the table.
pub fn scan(dataset: &Dataset) -> NdScanner<'_> {
    NdScanner {
        dataset,
        projection: None,
        filter: None,
        filter_expr: None,
        lance_filter: None,
        fragments: None,
        limit: None,
        batch_size: DEFAULT_BATCH_SIZE,
        batch_size_bytes: DEFAULT_BATCH_SIZE_BYTES,
        batch_readahead: None,
        decode_parallelism: None,
    }
}

/// Default rows in one Lance batch.
const DEFAULT_BATCH_SIZE: usize = 256;

/// Default bytes in one Lance batch. A large row gets a batch of its own.
const DEFAULT_BATCH_SIZE_BYTES: u64 = 32 << 20;

/// A scan that yields one nd record batch per row, in table order.
///
/// Lance reads batches of rows, limited by rows and by bytes. Several
/// batches decode to nd record batches at the same time.
pub struct NdScanner<'a> {
    dataset: &'a Dataset,
    projection: Option<Vec<String>>,
    filter: Option<String>,
    filter_expr: Option<Expr>,
    lance_filter: Option<Expr>,
    fragments: Option<Vec<Fragment>>,
    limit: Option<i64>,
    batch_size: usize,
    batch_size_bytes: u64,
    batch_readahead: Option<usize>,
    decode_parallelism: Option<usize>,
}

impl NdScanner<'_> {
    /// Read only these variables. A row keeps its global attributes.
    /// A row without any of these variables gives a batch without columns,
    /// so an empty list reads only the global attributes.
    ///
    /// Each name must be a whole variable. A nested field, such as
    /// `sst.attrs.units`, gives [`Error::InvalidArgument`] in the scan.
    pub fn project(mut self, variables: &[&str]) -> Self {
        self.projection = Some(variables.iter().map(|v| v.to_string()).collect());
        self
    }

    /// Read only the rows that match a Lance SQL filter.
    ///
    /// A scan cannot have both this filter and a DataFusion filter, see
    /// [`NdScanner::filter_expr`] and [`NdScanner::lance_filter`].
    pub fn filter(mut self, filter: impl Into<String>) -> Self {
        self.filter = Some(filter.into());
        self
    }

    /// Skip the rows that surely have no value that matches `expr`.
    ///
    /// `expr` is a DataFusion filter on the table columns, for example
    /// `get_field(col("lat"), "values").between(lit(17.5), lit(25.4))`. A
    /// part on `<variable>.values` uses the stats of the table, see
    /// [`crate::prune_filter`]. A kept row comes back whole, also with values
    /// outside the filter. A table without stats keeps all rows for a value
    /// part. Each other part, for example on attributes, filters the rows
    /// exactly.
    pub fn filter_expr(mut self, expr: Expr) -> Self {
        self.filter_expr = Some(expr);
        self
    }

    /// Read only the rows that match `expr`, a DataFusion filter on the
    /// Lance table columns.
    ///
    /// Lance gets `expr` with no change, so `expr` must use the table
    /// columns: the nd columns, `__global_attrs__` and the stats columns. With
    /// [`NdScanner::filter_expr`], a row must match both filters.
    pub fn lance_filter(mut self, expr: Expr) -> Self {
        self.lance_filter = Some(expr);
        self
    }

    /// Read only the rows of these fragments, in the order given.
    pub fn fragments(mut self, fragments: Vec<Fragment>) -> Self {
        self.fragments = Some(fragments);
        self
    }

    /// Read at most `limit` rows.
    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit as i64);
        self
    }

    /// The most rows in one Lance batch. The default is 256.
    pub fn batch_size(mut self, rows: usize) -> Self {
        self.batch_size = rows.max(1);
        self
    }

    /// The approximate most bytes in one Lance batch. The default is 32 MiB.
    /// A row larger than this is a batch of its own.
    pub fn batch_size_bytes(mut self, bytes: u64) -> Self {
        self.batch_size_bytes = bytes.max(1);
        self
    }

    /// The most Lance batches that decode at the same time. The default is
    /// the number of compute CPUs of Lance.
    pub fn decode_parallelism(mut self, batches: usize) -> Self {
        self.decode_parallelism = Some(batches.max(1));
        self
    }

    /// The most Lance batches that Lance decodes ahead of the consumer.
    pub fn batch_readahead(mut self, batches: usize) -> Self {
        self.batch_readahead = Some(batches);
        self
    }

    /// The Lance plan of the scan, for example to see which columns the
    /// filter read loads.
    pub async fn explain_plan(&self, verbose: bool) -> Result<String> {
        let (scanner, _) = self.lance_scanner()?;
        Ok(scanner.explain_plan(verbose).await?)
    }

    /// A stream of the selected rows, in table order.
    #[tracing::instrument(level = "debug", skip_all, fields(uri = %self.dataset.uri()), err)]
    pub async fn try_into_stream(self) -> Result<BoxStream<'static, Result<NdRecordBatch>>> {
        let (scanner, rows_only) = self.lance_scanner()?;
        let parallelism = self
            .decode_parallelism
            .unwrap_or_else(get_num_compute_intensive_cpus);
        let batches = scanner.try_into_stream().await?;
        // Decode on the Lance CPU pool. `buffered` keeps the table order.
        Ok(batches
            .map(move |batch| async move {
                let batch = match rows_only {
                    true => batch?.project(&[])?,
                    false => batch?,
                };
                spawn_cpu(move || {
                    RowDecoder::try_new(&batch)?
                        .into_rows()
                        .collect::<Result<Vec<_>>>()
                })
                .await
            })
            .buffered(parallelism)
            .map_ok(|rows| stream::iter(rows.into_iter().map(Ok)))
            .try_flatten()
            .boxed())
    }

    /// The Lance scanner, and `true` when it reads only row ids.
    fn lance_scanner(&self) -> Result<(Scanner, bool)> {
        check_format(self.dataset)?;
        let mut scanner = self.dataset.scan();
        scanner.batch_size(self.batch_size);
        scanner.batch_size_bytes(self.batch_size_bytes);
        let mut rows_only = false;
        if let Some(projection) = &self.projection {
            let columns = projected_columns(self.dataset, projection)?;
            // Lance needs one column, so read the row ids and drop them.
            rows_only = columns.is_empty();
            if rows_only {
                scanner.with_row_id();
            }
            scanner.project(&columns)?;
        }
        if self.filter.is_some() && (self.filter_expr.is_some() || self.lance_filter.is_some()) {
            return Err(Error::InvalidArgument(
                "a scan cannot have both filter and a DataFusion filter".to_string(),
            ));
        }
        let mut filtered = false;
        if let Some(filter) = &self.filter {
            scanner.filter(filter)?;
            filtered = true;
        }
        let pruned = match &self.filter_expr {
            Some(expr) => prune_filter(expr, &Schema::from(self.dataset.schema()))?,
            None => None,
        };
        if let Some(expr) = pruned
            .into_iter()
            .chain(self.lance_filter.clone())
            .reduce(Expr::and)
        {
            scanner.filter_expr(expr);
            filtered = true;
        }
        // Read the filter columns first, then the variables of the matching
        // rows only. Lance reads a struct of lists early by default.
        if filtered {
            scanner.materialization_style(MaterializationStyle::AllLate);
        }
        if let Some(fragments) = &self.fragments {
            scanner.with_fragments(fragments.clone());
        }
        if self.limit.is_some() {
            scanner.limit(self.limit, None)?;
        }
        if let Some(rows) = self.batch_readahead {
            scanner.batch_readahead(rows);
        }
        Ok((scanner, rows_only))
    }

    /// Collect the selected rows.
    pub async fn try_collect(self) -> Result<Vec<NdRecordBatch>> {
        self.try_into_stream().await?.try_collect().await
    }
}

/// The table columns that a projection of `variables` reads: the variables
/// and the global attributes. Fails for a name that is not a whole variable.
fn projected_columns(dataset: &Dataset, variables: &[String]) -> Result<Vec<String>> {
    let schema = dataset.schema();
    let is_column = |name: &str| schema.fields.iter().any(|f| f.name == name);
    if let Some(unknown) = variables
        .iter()
        .find(|v| *v == GLOBAL_ATTRIBUTES_FIELD || is_stats_name(v) || !is_column(v))
    {
        return Err(Error::InvalidArgument(format!(
            "'{unknown}' is not a variable of the table: a projection takes whole variables, not nested fields"
        )));
    }
    let mut columns = variables.to_vec();
    if is_column(GLOBAL_ATTRIBUTES_FIELD) {
        columns.push(GLOBAL_ATTRIBUTES_FIELD.to_string());
    }
    Ok(columns)
}

/// Read the rows at `offsets`, in the order given. An offset can repeat.
///
/// The offset of a row is its position in a scan of the table without a
/// filter, so it counts only the rows that are not deleted. `projection`
/// works as [`NdScanner::project`]: `None` reads all variables.
///
/// The rows are read at once, so the caller limits the offsets of one call
/// to the rows that fit in memory. An offset of
/// [`Dataset::count_rows`] or more gives [`Error::InvalidArgument`].
#[tracing::instrument(level = "debug", skip_all, fields(uri = %dataset.uri(), rows = offsets.len()), err)]
pub async fn take(
    dataset: &Dataset,
    offsets: &[u64],
    projection: Option<&[&str]>,
) -> Result<Vec<NdRecordBatch>> {
    check_format(dataset)?;
    let columns = match projection {
        Some(variables) => {
            let variables: Vec<String> = variables.iter().map(|v| v.to_string()).collect();
            Some(projected_columns(dataset, &variables)?)
        }
        None => None,
    };
    let rows = dataset.count_rows(None).await? as u64;
    if let Some(&offset) = offsets.iter().find(|&&offset| offset >= rows) {
        return Err(Error::InvalidArgument(format!(
            "row offset {offset} is not in the table of {rows} rows"
        )));
    }
    if offsets.is_empty() {
        return Ok(Vec::new());
    }
    let batch = match columns {
        // Lance takes no rows without a column: the rows have no data.
        Some(columns) if columns.is_empty() => RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(offsets.len())),
        )?,
        Some(columns) => {
            let request = ProjectionRequest::try_from_columns(&columns, dataset.schema())?;
            dataset.take(offsets, request).await?
        }
        None => dataset.take(offsets, dataset.schema().clone()).await?,
    };
    spawn_cpu(move || {
        RowDecoder::try_new(&batch)?
            .into_rows()
            .collect::<Result<Vec<_>>>()
    })
    .await
}
