//! The fragments of a table as a compaction reads them: their sizes, their
//! columns and a reader of only these columns.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use lance::Dataset;
use lance::dataset::fragment::{FileFragment, FragReadConfig, FragmentReader};
use lance::table::format::{Fragment, Manifest};
use lance_core::datatypes::Schema as LanceSchema;

use super::plan::Piece;
use crate::error::Result;
use crate::group::is_variable;

/// The fragments of a table, with the facts that a plan uses.
pub(super) struct Sources {
    pub fragments: Vec<Fragment>,
    /// The size and the row counts of each fragment.
    pub pieces: Vec<Piece>,
    /// The sorted top-level positions of the columns of each fragment.
    pub columns: Vec<Vec<usize>>,
    /// The columns of each fragment that are variables, for the plan.
    pub variables: Vec<Vec<usize>>,
}

impl Sources {
    /// The fragments of `dataset`. Reads the manifest, and the size of a
    /// data file only when the manifest lacks it.
    pub async fn read(dataset: &Dataset) -> Result<Self> {
        let fragments: Vec<Fragment> = dataset.fragments().as_ref().clone();
        let mut pieces = Vec::with_capacity(fragments.len());
        for fragment in &fragments {
            pieces.push(piece_of(dataset, fragment).await?);
        }
        let top_level = top_level_positions(dataset.schema());
        let columns: Vec<Vec<usize>> = fragments
            .iter()
            .map(|fragment| columns_of(fragment, &top_level))
            .collect();
        let fields = &dataset.schema().fields;
        let variable = |position: &usize| is_variable(&fields[*position].name);
        let variables = columns
            .iter()
            .map(|own| own.iter().copied().filter(variable).collect())
            .collect();
        Ok(Self {
            fragments,
            pieces,
            columns,
            variables,
        })
    }
}

/// The manifest of `dataset` without its schema, for [`open_narrow`].
pub(super) fn bare_manifest(dataset: &Dataset) -> Manifest {
    let mut manifest = dataset.manifest.as_ref().clone();
    manifest.schema = LanceSchema {
        fields: Vec::new(),
        metadata: Default::default(),
    };
    manifest
}

/// The size on disk and the row counts of `fragment`.
async fn piece_of(dataset: &Dataset, fragment: &Fragment) -> Result<Piece> {
    let mut bytes = 0;
    for file in &fragment.files {
        bytes += match file.file_size_bytes.get() {
            Some(size) => size.get(),
            None => {
                let path = dataset.data_dir().join(file.path.as_str());
                dataset
                    .object_store(file.base_id)
                    .await?
                    .size(&path)
                    .await?
            }
        };
    }
    let deleted = fragment
        .deletion_file
        .as_ref()
        .and_then(|file| file.num_deleted_rows)
        .unwrap_or(0);
    Ok(Piece {
        bytes,
        rows: fragment.physical_rows.unwrap_or(0) as u64,
        deleted: deleted as u64,
    })
}

/// The top-level position in `schema` of each field id, also of nested fields.
fn top_level_positions(schema: &LanceSchema) -> HashMap<i32, usize> {
    fn visit(field: &lance_core::datatypes::Field, position: usize, map: &mut HashMap<i32, usize>) {
        map.insert(field.id, position);
        for child in &field.children {
            visit(child, position, map);
        }
    }
    let mut map = HashMap::new();
    for (position, field) in schema.fields.iter().enumerate() {
        visit(field, position, &mut map);
    }
    map
}

/// The sorted top-level positions of the columns that the data files of
/// `fragment` hold. A data file lists the ids of leaf fields, not always of
/// their parents. Ids of dropped fields are skipped.
fn columns_of(fragment: &Fragment, top_level: &HashMap<i32, usize>) -> Vec<usize> {
    let columns: HashSet<usize> = fragment
        .files
        .iter()
        .flat_map(|file| file.fields.iter())
        .filter_map(|id| top_level.get(id).copied())
        .collect();
    let mut columns: Vec<usize> = columns.into_iter().collect();
    columns.sort_unstable();
    columns
}

/// `schema` with only the top-level fields at `positions`.
pub(super) fn project_positions(schema: &LanceSchema, positions: &[usize]) -> LanceSchema {
    LanceSchema {
        fields: positions
            .iter()
            .map(|&position| schema.fields[position].clone())
            .collect(),
        metadata: schema.metadata.clone(),
    }
}

/// The live rows of `fragment` and a reader of only the fields of
/// `projection`. `manifest` is the manifest of `dataset` without its schema.
pub(super) async fn open_narrow(
    dataset: &Dataset,
    manifest: &Manifest,
    fragment: &Fragment,
    projection: &LanceSchema,
) -> Result<(u32, FragmentReader)> {
    // Lance looks up each projected struct of a fragment read in the table
    // schema, in a time linear in its columns. A narrow schema avoids that.
    let mut narrow_manifest = manifest.clone();
    narrow_manifest.schema = projection.clone();
    let mut narrow = dataset.clone();
    narrow.manifest = Arc::new(narrow_manifest);
    // A fragment reader, not a scan: a scan plans with the full schema,
    // which takes a time linear in the table columns for each fragment.
    let file_fragment = FileFragment::new(Arc::new(narrow), fragment.clone());
    // The deletion file has the exact count, the manifest may not.
    let live = file_fragment.count_rows(None).await? as u32;
    let reader = file_fragment
        .open(projection, FragReadConfig::default())
        .await?;
    Ok((live, reader))
}
