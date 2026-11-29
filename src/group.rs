//! The rule that puts members in groups. A member is a row for a writer
//! and a set of small fragments for a compaction. A group becomes one
//! fragment or a few fragments.
//!
//! 1. A group has the variables of all its members.
//! 2. A member joins the narrowest group that holds each of its variables.
//! 3. Else it joins the group that it shares the most variables with, when
//!    the two have at most the maximum of variables together.
//! 4. Else it starts a new group.
//!
//! The global attributes and the stats columns are no variables: each row
//! has them, so they tell nothing about how alike two members are.

use nd_arrow_array::extension::GLOBAL_ATTRIBUTES_FIELD;

use crate::stats::is_stats_name;

/// `true` when the top-level column `name` is a variable.
pub(crate) fn is_variable(name: &str) -> bool {
    name != GLOBAL_ATTRIBUTES_FIELD && !is_stats_name(name)
}

/// The index of the group that a member of `own` variables joins, or
/// `None` for a new group. `shared[i]` is the number of variables that the
/// member shares with group `i`, and `widths[i]` the variables of that
/// group. Two groups that fit equally give the first one.
pub(crate) fn best_group(
    shared: &[usize],
    widths: &[usize],
    own: usize,
    max_variables: usize,
) -> Option<usize> {
    let groups = 0..shared.len();
    let inside = groups
        .clone()
        .filter(|&index| shared[index] == own)
        .min_by_key(|&index| (widths[index], index));
    let alike = || {
        groups
            .filter(|&index| shared[index] > 0)
            .filter(|&index| widths[index] + own - shared[index] <= max_variables)
            .max_by_key(|&index| (shared[index], std::cmp::Reverse(index)))
    };
    inside.or_else(alike)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_inside_a_group_joins_the_narrowest_one() {
        // 3 variables, all in a group of 90 and in a group of 10.
        assert_eq!(best_group(&[3, 3], &[90, 10], 3, 0), Some(1));
    }

    #[test]
    fn a_member_with_new_variables_joins_the_most_alike_group_below_the_maximum() {
        // 4 own variables: 6 and 5 variables together with the two groups.
        assert_eq!(best_group(&[2, 3], &[4, 4], 4, 6), Some(1));
        assert_eq!(best_group(&[2, 3], &[4, 4], 4, 5), Some(1));
        assert_eq!(best_group(&[2, 3], &[4, 4], 4, 4), None);
    }

    #[test]
    fn a_member_without_a_shared_variable_starts_a_group() {
        assert_eq!(best_group(&[0], &[2], 2, 100), None);
        assert_eq!(best_group(&[], &[], 2, 100), None);
    }

    #[test]
    fn stats_and_global_attributes_are_no_variables() {
        assert!(is_variable("sst"));
        assert!(!is_variable(GLOBAL_ATTRIBUTES_FIELD));
        assert!(!is_variable(&format!("{}sst", crate::STATS_PREFIX)));
    }
}
