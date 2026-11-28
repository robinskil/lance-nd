//! The rule that tells if a row or a fragment can join a group.

/// The least share of the columns of a member and its group that both
/// hold, for the member to add columns to the group.
pub(crate) const MIN_SHARED: f64 = 0.5;

/// `true` when a member can join a group. `shared` is the number of columns
/// that both hold, and `new` the number that only the member holds, with
/// `group` columns in the group.
///
/// A member without new columns always joins, also when it holds few of
/// the columns of the group. A member with new columns joins only when it
/// shares at least [`MIN_SHARED`] of the columns of both. A group is thus
/// never wider than twice the widest member that added columns.
pub(crate) fn joins(shared: usize, new: usize, group: usize) -> bool {
    new == 0 || shared as f64 >= (group + new) as f64 * MIN_SHARED
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_inside_the_group_always_joins() {
        // 3 columns, all in a group of 90.
        assert!(joins(3, 0, 90));
    }

    #[test]
    fn a_member_with_new_columns_needs_half_shared() {
        // {lon, lat, t} and {lon, lat, t, z}: 3 of 4 shared.
        assert!(joins(3, 1, 3));
        // 15 base and 15 own columns each: 15 of 45 shared.
        assert!(!joins(15, 15, 30));
        // No shared column.
        assert!(!joins(0, 2, 4));
    }
}
