//! The staged schema of a writer: the table schema with the new fields of
//! the rows that the writer holds.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use lance::Dataset;
use lance_core::datatypes::{Field as LanceField, Schema as LanceSchema};

use crate::error::{Error, Result};
use crate::schema::{holds, merge_field};

/// The table schema with all staged fields.
#[derive(Default)]
pub(super) struct StagedSchema {
    /// The schema as Arrow and as Lance, with the fields in the same order.
    /// `None` before the first row of a new table.
    schema: Option<(Schema, LanceSchema)>,
    /// The position of each top-level field of `schema`, by name.
    index: HashMap<String, usize>,
    /// A count of the changes of the schema.
    generation: u64,
}

impl StagedSchema {
    /// The schema of the table of `dataset`, without staged fields.
    pub fn of(dataset: &Dataset) -> Self {
        let mut staged = Self::default();
        staged.set_table(dataset);
        staged
    }

    /// Replace the schema with the schema of the table of `dataset`.
    pub fn set_table(&mut self, dataset: &Dataset) {
        self.set(Schema::from(dataset.schema()), dataset.schema().clone());
    }

    fn set(&mut self, arrow: Schema, lance: LanceSchema) {
        self.generation += 1;
        self.index = name_index(&arrow);
        self.schema = Some((arrow, lance));
    }

    /// A count that grows with each change of the schema.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The schema as Lance, or `None` before the first row.
    pub fn lance(&self) -> Option<&LanceSchema> {
        self.schema.as_ref().map(|(_, lance)| lance)
    }

    /// The staged top-level field `name`.
    pub fn field(&self, name: &str) -> Option<&FieldRef> {
        let (arrow, _) = self.schema.as_ref()?;
        self.index
            .get(name)
            .map(|&position| &arrow.fields()[position])
    }

    /// The staged fields that `schema` names, or `None` before the first
    /// row. A lookup by name in the full schema takes a time linear in its
    /// fields.
    pub fn view(&self, schema: &Schema) -> Option<Schema> {
        let (arrow, _) = self.schema.as_ref()?;
        let fields: Vec<FieldRef> = schema
            .fields()
            .iter()
            .filter_map(|field| self.index.get(field.name()))
            .map(|&position| arrow.fields()[position].clone())
            .collect();
        Some(Schema::new_with_metadata(fields, arrow.metadata().clone()))
    }

    /// Add the fields of `batches` that the staged schema lacks. The time is
    /// linear in the fields of `batches`, plus one copy of the field list
    /// when the schema grows. A conflict changes nothing.
    pub fn grow(&mut self, batches: &[RecordBatch], max_field_id: Option<i32>) -> Result<()> {
        if self.schema.is_none() {
            let Some((first, rest)) = batches.split_first() else {
                return Ok(());
            };
            let arrow = first.schema().as_ref().clone();
            let lance = LanceSchema::try_from(&arrow)?;
            self.set(arrow, lance);
            return self.grow(rest, max_field_id);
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

    /// The staged fields of `parts` as Arrow and as Lance, in the order of
    /// the schema. A part is a staged top-level field, or a struct with only
    /// some of its children: a data file can hold some children of a struct,
    /// and another data file the others.
    pub fn project(&self, parts: &[FieldRef]) -> Result<(SchemaRef, LanceSchema)> {
        let names: HashSet<String> = parts.iter().map(|part| part.name().clone()).collect();
        let positions = self.positions(&names)?;
        let (_, lance) = self.schema.as_ref().expect("a staged row has a schema");
        let part = |name: &String| parts.iter().find(|part| part.name() == name);
        let fields = positions
            .iter()
            .map(|&position| {
                let field = &lance.fields[position];
                prune(field, part(&field.name).expect("a part of each position"))
            })
            .collect();
        let lance = LanceSchema {
            fields,
            metadata: lance.metadata.clone(),
        };
        Ok((Arc::new(Schema::from(&lance)), lance))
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

/// `field` with only the struct children that `part` names, at each level.
fn prune(field: &LanceField, part: &Field) -> LanceField {
    let mut field = field.clone();
    if let DataType::Struct(children) = part.data_type() {
        field.children = field
            .children
            .iter()
            .filter_map(|child| {
                let (_, part) = children.find(&child.name)?;
                Some(prune(child, part))
            })
            .collect();
    }
    field
}
