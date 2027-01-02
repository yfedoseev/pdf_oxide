//! The resources of pages that a save adds objects to.

use crate::object::{Object, ObjectRef};
use std::collections::{BTreeMap, HashMap};

type Dictionary = HashMap<String, Object>;

/// Objects by the names that resources have for them.
pub(super) type NamedObjects = Vec<(String, u32)>;

/// The most bytes, in all, of the copies that one page alone has. More than names a document
/// of real pages has; past them pages share a copy again, and with it their names.
const MAX_BYTES_OF_OWN_COPIES: usize = 64 << 20;

/// The smallest dictionary within a page's own copy that is an object of its own, and the
/// same one for all pages, in bytes.
const LEAST_BYTES_APART: usize = 512;

/// The dictionaries of resources, and of categories of them, that a save writes in place of
/// those of the document, by their object numbers.
///
/// Pages share such dictionaries, and may inherit one (§7.7.3.4, §7.8.3). What is added for
/// a page goes into one copy for all pages that share the source: a copy in each of them
/// would take the size of the dictionary times the number of pages. What an edit draws of a
/// page's own, its flattened annotations, goes into a copy for that page alone: a page that
/// names what was on another would keep that when the other is taken out of the document.
pub(super) struct ExtendedResources {
    copies: BTreeMap<u32, Copy>,
    /// The copies by what they are of, and what only some pages have in them.
    by_source: HashMap<(u32, NamedObjects), u32>,
    /// The resources written in nodes of the page tree, as they are there, and what the
    /// pages' own copies have in common.
    direct: BTreeMap<u32, Dictionary>,
    /// Those of a node of the page tree, by the node.
    of_node: HashMap<ObjectRef, u32>,
    /// What a page's own copy of an object begins with, by that object.
    beginnings: HashMap<u32, Dictionary>,
    /// Whether the page that is saved now gets copies of its own.
    is_apart: bool,
    /// How many more bytes such copies may take.
    room: usize,
}

struct Copy {
    only_for: NamedObjects,
    /// Whether one page alone has it.
    is_own: bool,
    objects: Dictionary,
}

impl Default for ExtendedResources {
    fn default() -> Self {
        Self {
            copies: BTreeMap::new(),
            by_source: HashMap::new(),
            direct: BTreeMap::new(),
            of_node: HashMap::new(),
            beginnings: HashMap::new(),
            is_apart: false,
            room: MAX_BYTES_OF_OWN_COPIES,
        }
    }
}

impl ExtendedResources {
    /// Go on with the next page. `is_apart` is whether what is added to it is of its own.
    pub(super) fn next_page(&mut self, is_apart: bool) {
        self.is_apart = is_apart;
    }

    /// Whether pages share names of their own after all, for want of room.
    pub(super) fn is_full(&self) -> bool {
        self.room == 0
    }

    /// The copy of the dictionary `source` for the pages that are given `only_for`; of a
    /// copy that is for any page, or for these, itself. `make` gives the number of a new
    /// one, and the content of the source where that is not given to it.
    pub(super) fn copy_of(
        &mut self,
        source: ObjectRef,
        only_for: &NamedObjects,
        mut make: impl FnMut(Option<Dictionary>) -> (u32, Dictionary),
    ) -> u32 {
        if self.copies.get(&source.id).is_some_and(|copy| copy.is_own) {
            return source.id;
        }
        if self.is_apart && !self.is_full() {
            return self.own_copy_of(source, &mut make);
        }
        let copied = self.copies.get(&source.id);
        if copied.is_some_and(|copy| only_for.is_empty() || copy.only_for == *only_for) {
            return source.id;
        }
        let key = (source.id, only_for.clone());
        if let Some(copy) = self.by_source.get(&key) {
            return *copy;
        }
        let (id, objects) = make(self.content_of(source));
        let copy = Copy {
            only_for: only_for.clone(),
            is_own: false,
            objects,
        };
        self.copies.insert(id, copy);
        self.by_source.insert(key, id);
        id
    }

    /// The content of an object written by this save.
    fn content_of(&self, object: ObjectRef) -> Option<Dictionary> {
        let copied = self.copies.get(&object.id).map(|copy| &copy.objects);
        copied.or_else(|| self.direct.get(&object.id)).cloned()
    }

    /// A copy of the dictionary `source` for the page that is saved now. The large
    /// dictionaries written in it are objects that all such copies refer to.
    fn own_copy_of(
        &mut self,
        source: ObjectRef,
        make: &mut impl FnMut(Option<Dictionary>) -> (u32, Dictionary),
    ) -> u32 {
        let known = self.beginnings.get(&source.id).cloned();
        let is_first = known.is_none();
        let (id, mut objects) = make(known.or_else(|| self.content_of(source)));
        if is_first {
            let mut names: Vec<&String> = objects.keys().collect();
            names.sort_unstable();
            for name in names.into_iter().cloned().collect::<Vec<_>>() {
                let Some(Object::Dictionary(within)) = objects.get_mut(&name) else {
                    continue;
                };
                let size: usize = within.iter().map(size_of_entry).sum();
                if size >= LEAST_BYTES_APART {
                    let (apart, within) = make(Some(std::mem::take(within)));
                    self.direct.insert(apart, within);
                    objects.insert(name, Object::Reference(ObjectRef::new(apart, 0)));
                }
            }
            self.beginnings.insert(source.id, objects.clone());
        }
        let size = objects.iter().map(size_of_entry).sum();
        self.room = self.room.saturating_sub(size);
        let copy = Copy {
            only_for: NamedObjects::new(),
            is_own: true,
            objects,
        };
        self.copies.insert(id, copy);
        id
    }

    /// The content of the copy `id`, to be changed and [`put`](Self::put) back.
    pub(super) fn take(&mut self, id: u32) -> Dictionary {
        let copy = self.copies.get_mut(&id);
        copy.map(|copy| std::mem::take(&mut copy.objects))
            .unwrap_or_default()
    }

    pub(super) fn put(&mut self, id: u32, objects: Dictionary) {
        if let Some(copy) = self.copies.get_mut(&id) {
            copy.objects = objects;
        }
    }

    /// Make `resources`, which a page has from a node of the page tree and which are written
    /// there, an object that the pages below the node refer to. Returns whether a page
    /// before has the same. `allocate` gives the number of a new one.
    pub(super) fn share_inherited(
        &mut self,
        node: Option<ObjectRef>,
        resources: &mut Object,
        allocate: impl FnOnce() -> u32,
    ) -> bool {
        let Object::Dictionary(found) = resources else {
            return false;
        };
        let known = node.and_then(|node| self.of_node.get(&node).copied());
        let known = known.filter(|known| self.direct.get(known) == Some(found));
        let id = known.unwrap_or_else(|| {
            let id = allocate();
            self.direct.insert(id, std::mem::take(found));
            self.of_node.extend(node.map(|node| (node, id)));
            id
        });
        *resources = Object::Reference(ObjectRef::new(id, 0));
        known.is_some()
    }

    /// The objects to write.
    pub(super) fn into_objects(self) -> impl Iterator<Item = (u32, Object)> {
        let copies = self.copies.into_iter().map(|(id, copy)| (id, copy.objects));
        let objects = self.direct.into_iter().chain(copies);
        objects.map(|(id, objects)| (id, Object::Dictionary(objects)))
    }
}

/// How many bytes an entry of a dictionary takes, as a copy of it does.
fn size_of_entry((name, value): (&String, &Object)) -> usize {
    name.len() + value.deep_size()
}

#[cfg(test)]
#[path = "_tests/extended_resources__tests.rs"]
mod tests;
