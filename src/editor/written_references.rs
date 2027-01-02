//! How a full save names the objects it writes.
//!
//! A reference names an object by its number and its generation (ISO 32000-1:2008 §7.3.10).
//! This reader also reads an object by a generation that is not the one the file gives it, and
//! the save writes each object under one generation. So what it writes is named by that one:
//! copied as it was, the reference would name nothing for other readers. An object that an
//! update deleted is null here as well, and stays so when its number is written again.

use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};
use std::borrow::Cow;
use std::collections::HashMap;

pub(super) struct WrittenReferences {
    /// The generation each object is written under, where it is not 0.
    generations: HashMap<u32, u16>,
    /// The deleted objects, each with the generation its number takes next: a reference with a
    /// lower one names nothing.
    deleted: HashMap<u32, u16>,
}

impl WrittenReferences {
    /// Those of a save of `source` in which `is_staged` objects have other values.
    pub(super) fn of(source: &PdfDocument, is_staged: impl Fn(u32) -> bool) -> Self {
        let generation = |id| (id, source.object_generation(id));
        let ids = source.all_object_ids().into_iter();
        // The generation 65535 may be a faulty table's, and what has it is searched for.
        let is_deleted = |(id, next): &(u32, u16)| *next != u16::MAX && !is_staged(*id);
        Self {
            generations: ids.map(generation).filter(|(_, gen)| *gen != 0).collect(),
            deleted: source
                .xref_table()
                .freed_objects()
                .filter(is_deleted)
                .collect(),
        }
    }

    /// The generation object `id` is written under.
    pub(super) fn generation(&self, id: u32) -> u16 {
        self.generations.get(&id).copied().unwrap_or(0)
    }

    /// What is written where `reference` stands, if it is not that.
    fn instead_of(&self, reference: ObjectRef) -> Option<Object> {
        let ObjectRef { id, gen } = reference;
        let written = self.generation(id);
        if self.deleted.get(&id).is_some_and(|next| gen < *next) {
            return Some(Object::Null);
        }
        (gen != written).then(|| Object::Reference(ObjectRef::new(id, written)))
    }

    fn is_as_written(&self, object: &Object) -> bool {
        match object {
            Object::Reference(r) => self.instead_of(*r).is_none(),
            Object::Array(items) => items.iter().all(|item| self.is_as_written(item)),
            Object::Dictionary(dict) | Object::Stream { dict, .. } => {
                dict.values().all(|value| self.is_as_written(value))
            },
            _ => true,
        }
    }

    fn correct(&self, object: &mut Object) {
        match object {
            Object::Reference(r) => {
                if let Some(instead) = self.instead_of(*r) {
                    *object = instead;
                }
            },
            Object::Array(items) => items.iter_mut().for_each(|item| self.correct(item)),
            Object::Dictionary(dict) | Object::Stream { dict, .. } => {
                dict.values_mut().for_each(|value| self.correct(value));
            },
            _ => {},
        }
    }

    /// `object` with its references as the save names what they read.
    pub(super) fn in_object<'a>(&self, object: &'a Object) -> Cow<'a, Object> {
        if self.is_as_written(object) {
            return Cow::Borrowed(object);
        }
        let mut object = object.clone();
        self.correct(&mut object);
        Cow::Owned(object)
    }
}
