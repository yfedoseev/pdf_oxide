//! The objects a full save has written, for its cross-reference table, and
//! those it leaves out.

use std::collections::HashSet;

/// An object the save wrote: its number, its offset, its generation and
/// whether it is in use.
type Entry = (u32, u64, u16, bool);

/// The entries of the cross-reference table being written, and what may still
/// be added to them.
#[derive(Debug, Default)]
pub(super) struct WrittenObjects {
    pub(super) entries: Vec<Entry>,
    ids: HashSet<u32>,
    left_out: HashSet<u32>,
}

impl WrittenObjects {
    pub(super) fn push(&mut self, entry: Entry) {
        self.ids.insert(entry.0);
        self.entries.push(entry);
    }

    pub(super) fn contains(&self, id: u32) -> bool {
        self.ids.contains(&id)
    }

    /// Leave the objects `ids` of the source out of the file, whatever in the
    /// document names them.
    pub(super) fn leave_out(&mut self, ids: impl IntoIterator<Item = u32>) {
        self.left_out.extend(ids);
    }

    pub(super) fn is_left_out(&self, id: u32) -> bool {
        self.left_out.contains(&id)
    }

    /// Whether object `id` is neither written nor left out.
    pub(super) fn lacks(&self, id: u32) -> bool {
        !self.contains(id) && !self.is_left_out(id)
    }
}
