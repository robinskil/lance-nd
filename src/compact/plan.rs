//! The plan of a compaction: which fragments to write again together.
//!
//! The plan uses only the size, the row counts and the columns of each
//! fragment, so it reads no data.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use crate::group::best_group;

/// The size of a fragment on disk and its row counts.
#[derive(Debug, Clone, Copy)]
pub(super) struct Piece {
    pub bytes: u64,
    pub rows: u64,
    pub deleted: u64,
}

impl Piece {
    /// The bytes on disk of one row: the rows of a fragment count the same.
    pub fn row_bytes(&self) -> f64 {
        self.bytes as f64 / self.rows.max(1) as f64
    }

    pub fn live_rows(&self) -> u64 {
        self.rows.saturating_sub(self.deleted)
    }

    /// The bytes on disk of the rows that are not deleted.
    pub fn live_bytes(&self) -> f64 {
        self.row_bytes() * self.live_rows() as f64
    }
}

/// The limits of a plan.
#[derive(Debug, Clone, Copy)]
pub(super) struct Limits {
    /// The bytes on disk of a new fragment.
    pub target: u64,
    /// A fragment with fewer live bytes on disk is small.
    pub small_bytes: u64,
    /// The share of deleted rows that makes a fragment need a rewrite.
    pub deleted_fraction: f32,
    /// The most variables of two groups that merge.
    pub max_variables: usize,
}

impl Limits {
    /// `true` when the live rows of `piece` are small enough to merge.
    fn small(&self, piece: &Piece) -> bool {
        piece.live_bytes() < self.small_bytes as f64
    }

    /// `true` when a fragment needs a rewrite on its own: it is above twice
    /// the target with more than one row, or has at least
    /// `deleted_fraction` of its rows deleted.
    pub fn rewrites(&self, piece: &Piece) -> bool {
        let large = piece.bytes > self.target.saturating_mul(2) && piece.rows > 1;
        let deleted = self.deleted_fraction <= 1.0
            && piece.deleted > 0
            && piece.deleted as f32 >= self.deleted_fraction * piece.rows as f32;
        large || deleted
    }
}

/// The tasks of a compaction: each task has the indexes of the fragments
/// that one rewrite writes again together.
///
/// A fragment needs work when it is small or needs a rewrite on its own,
/// see [`Limits`]. A task of one fragment that needs no rewrite of its own
/// is left out: the fragment stays as it is.
pub(super) fn plan(pieces: &[Piece], variables: &[Vec<usize>], limits: &Limits) -> Vec<Vec<usize>> {
    let work = |&i: &usize| limits.small(&pieces[i]) || limits.rewrites(&pieces[i]);
    let candidates: Vec<usize> = (0..pieces.len()).filter(work).collect();
    let mut tasks = Vec::new();
    for group in groups(&candidates, variables, limits.max_variables) {
        tasks.extend(fill(group, pieces, limits.target));
    }
    tasks.retain(|task| task.len() > 1 || limits.rewrites(&pieces[task[0]]));
    tasks
}

/// The fragments with the same or nearly the same columns in a plan.
#[derive(Default)]
struct Group {
    members: Vec<usize>,
    /// The variables of all members.
    variables: HashSet<usize>,
}

/// The `candidates` in groups of fragments with the same or nearly the
/// same `variables`, by the rule of [`crate::group`]. The fragments with
/// the same variables are one member. The widest member comes first, so a
/// narrower member finds the group that holds it.
fn groups(candidates: &[usize], variables: &[Vec<usize>], max_variables: usize) -> Vec<Vec<usize>> {
    let mut sets: HashMap<&[usize], Vec<usize>> = HashMap::new();
    for &i in candidates {
        sets.entry(&variables[i]).or_default().push(i);
    }
    let mut sets: Vec<(&[usize], Vec<usize>)> = sets.into_iter().collect();
    sets.sort_unstable_by_key(|(own, members)| (Reverse(own.len()), members[0]));

    let mut groups: Vec<Group> = Vec::new();
    let mut widths: Vec<usize> = Vec::new();
    // The groups that hold each variable.
    let mut holders: HashMap<usize, Vec<usize>> = HashMap::new();
    for (own, members) in sets {
        let mut shared = vec![0usize; groups.len()];
        for variable in own {
            for &index in holders.get(variable).map_or(&[][..], Vec::as_slice) {
                shared[index] += 1;
            }
        }
        let index = best_group(&shared, &widths, own.len(), max_variables).unwrap_or_else(|| {
            groups.push(Group::default());
            widths.push(0);
            groups.len() - 1
        });
        let group = &mut groups[index];
        group.members.extend(members);
        for variable in own {
            if group.variables.insert(*variable) {
                holders.entry(*variable).or_default().push(index);
                widths[index] += 1;
            }
        }
    }
    groups.into_iter().map(|group| group.members).collect()
}

/// The fragments of `group` in tasks of at most `target` live bytes, in the
/// order of the table.
fn fill(mut group: Vec<usize>, pieces: &[Piece], target: u64) -> Vec<Vec<usize>> {
    group.sort_unstable();
    let mut tasks = Vec::new();
    let mut task = Vec::new();
    let mut bytes = 0.0;
    for i in group {
        let live = pieces[i].live_bytes();
        if !task.is_empty() && bytes + live > target as f64 {
            tasks.push(std::mem::take(&mut task));
            bytes = 0.0;
        }
        task.push(i);
        bytes += live;
    }
    tasks.push(task);
    tasks
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Limits with a target of 100 bytes and small fragments below 50.
    fn limits(deleted_fraction: f32, max_variables: usize) -> Limits {
        Limits {
            target: 100,
            small_bytes: 50,
            deleted_fraction,
            max_variables,
        }
    }

    fn piece(bytes: u64, rows: u64, deleted: u64) -> Piece {
        Piece {
            bytes,
            rows,
            deleted,
        }
    }

    /// The same columns for each of `count` fragments.
    fn same(count: usize) -> Vec<Vec<usize>> {
        vec![vec![0, 1]; count]
    }

    #[test]
    fn plan_merges_small_fragments_and_keeps_others() {
        let pieces = [
            piece(10, 1, 0),
            piece(20, 2, 0),
            piece(100, 5, 0),
            piece(30, 3, 0),
            piece(100, 5, 0),
            piece(10, 1, 0),
            piece(10, 1, 0),
        ];
        // The small fragments merge, also when they are not neighbors.
        assert_eq!(
            plan(&pieces, &same(7), &limits(0.1, 2)),
            [vec![0, 1, 3, 5, 6]]
        );
    }

    #[test]
    fn plan_skips_a_lone_small_fragment() {
        let pieces = [piece(100, 5, 0), piece(10, 1, 0), piece(100, 5, 0)];
        assert!(plan(&pieces, &same(3), &limits(0.1, 2)).is_empty());
    }

    /// Fragments with the base columns 0 to 2 and the `varying` columns.
    fn with_base(varying: &[&[usize]]) -> Vec<Vec<usize>> {
        let fragment = |own: &&[usize]| (0..3).chain(own.iter().copied()).collect();
        varying.iter().map(fragment).collect()
    }

    /// The group of `groups` with the fragment `index`.
    fn group_of(groups: &[Vec<usize>], index: usize) -> Option<&Vec<usize>> {
        groups.iter().find(|group| group.contains(&index))
    }

    #[test]
    fn plan_keeps_kinds_apart_and_merges_a_wider_fragment() {
        let pieces = [piece(10, 1, 0); 6];
        // Two kinds in a mixed order, a fragment with one more column than
        // the first kind, and a fragment with other columns.
        let columns = with_base(&[
            &[20, 21, 22],
            &[30, 31],
            &[20, 21, 22],
            &[30, 31],
            &[20, 21, 22, 23],
            &[40, 41, 42],
        ]);
        // A group has at most 7 columns: a kind and one more column.
        let mut groups = plan(&pieces, &columns, &limits(0.1, 7));
        groups.sort();
        // The fragment 5 has no fragment like it, so it stays as it is.
        assert_eq!(groups, [vec![0, 2, 4], vec![1, 3]]);
    }

    #[test]
    fn plan_always_merges_a_fragment_that_falls_within_a_group() {
        let pieces = [piece(10, 1, 0); 5];
        // The last fragment has 3 of the 90 columns of the first two.
        let wide: Vec<usize> = (0..90).collect();
        let columns = vec![
            wide.clone(),
            vec![200, 201],
            wide,
            vec![200, 201],
            vec![7, 40, 80],
        ];
        // Also when no group may get wider.
        let groups = plan(&pieces, &columns, &limits(0.1, 0));
        assert_eq!(group_of(&groups, 4), Some(&vec![0, 2, 4]));
        assert_eq!(group_of(&groups, 1), Some(&vec![1, 3]));
    }

    #[test]
    fn plan_merges_nothing_when_all_fragments_differ() {
        let pieces = [piece(10, 1, 0); 4];
        let columns = with_base(&[&[20, 21], &[30, 31], &[40, 41], &[50, 51]]);
        assert!(plan(&pieces, &columns, &limits(0.1, 5)).is_empty());
    }

    #[test]
    fn plan_merges_groups_with_shared_columns_up_to_the_limit() {
        let pieces = [piece(10, 1, 0); 4];
        let columns = with_base(&[&[20, 21], &[30, 31], &[40, 41], &[50, 51]]);
        // Two kinds have 7 columns together, three have 9.
        let groups = plan(&pieces, &columns, &limits(0.1, 7));
        assert_eq!(groups, [vec![0, 1], vec![2, 3]]);
        // Fragments without a shared column never merge.
        let columns = vec![vec![0, 1], vec![2, 3]];
        assert!(plan(&pieces[..2], &columns, &limits(0.1, 100)).is_empty());
    }

    #[test]
    fn plan_closes_a_group_at_the_target() {
        let pieces = [piece(40, 1, 0); 5];
        assert_eq!(
            plan(&pieces, &same(5), &limits(0.1, 2)),
            [vec![0, 1], vec![2, 3]]
        );
    }

    #[test]
    fn plan_splits_a_large_fragment_of_several_rows() {
        let pieces = [piece(100, 5, 0), piece(500, 5, 0), piece(500, 1, 0)];
        assert_eq!(plan(&pieces, &same(3), &limits(0.1, 2)), [vec![1]]);
    }

    #[test]
    fn plan_counts_only_live_rows_for_a_small_fragment() {
        // 80 bytes with 5 of 10 rows deleted: 40 live bytes, below 50.
        let pieces = [piece(80, 10, 5), piece(80, 10, 0), piece(10, 1, 0)];
        assert_eq!(plan(&pieces, &same(3), &limits(1.5, 2)), [vec![0, 2]]);
    }

    #[test]
    fn plan_rewrites_deleted_rows() {
        let pieces = [piece(100, 10, 1), piece(100, 10, 0), piece(100, 10, 5)];
        assert_eq!(plan(&pieces, &same(3), &limits(0.1, 2)), [vec![0], vec![2]]);
        assert!(plan(&pieces, &same(3), &limits(1.5, 2)).is_empty());
    }
}
