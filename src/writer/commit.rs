//! The commits of a writer: new rows, a new table and a detached version.

use std::collections::HashSet;
use std::sync::Arc;

use lance::Dataset;
use lance::dataset::CommitBuilder;
use lance::dataset::transaction::{Operation, Transaction};
use lance::table::format::Fragment;
use lance_core::datatypes::Schema as LanceSchema;

use crate::error::{Error, Result};
use crate::store::{StorageOptions, open_dataset};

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
pub(super) async fn commit_rows(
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
pub(super) async fn publish(mut staged: Dataset, start_version: u64) -> Result<Dataset> {
    let latest = staged.latest_version_id().await?;
    if latest != start_version {
        return Err(Error::CommitConflict {
            retryable: false,
            source: Box::new(lance::Error::invalid_input(format!(
                "an exclusive writer needs the table to stay at version {start_version} \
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
pub(super) fn numbered(mut fragments: Vec<Fragment>, first_id: u64) -> Vec<Fragment> {
    for (id, fragment) in (first_id..).zip(&mut fragments) {
        fragment.id = id;
    }
    fragments
}

pub(super) fn overwrite_operation(fragments: Vec<Fragment>, schema: LanceSchema) -> Operation {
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
