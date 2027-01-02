//! What tells one font from another: a digest of everything the font's dictionary reaches.

use super::{FontGraphTooDeep, PdfDocument};
use crate::cache::MutexExt;
use crate::fonts::global_cache::{FontDigest, FontDigestHasher};
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// The most references that are followed for the fonts of a document. Any number of fonts
/// may reach the same objects, and each follows their references again.
const MAX_FONT_REFERENCES: usize = if cfg!(test) { 100_000 } else { 10_000_000 };

/// How a font is read for its digest.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct FontReading {
    /// The bytes of a stream are hashed with the fast digest of
    /// [`PdfDocument::font_stream_data_digest`]: the font stays with its document.
    pub(super) is_fast: bool,
    /// The bytes of a stream are stood for by their length.
    pub(super) is_skeleton: bool,
}

/// An object as far as it does not depend on the objects it refers to.
struct OwnContent {
    /// Of the object's values, each reference among them given by its place in `references`.
    digest: FontDigest,
    /// The references of the object in the order they are met, each once, and how deep in
    /// the object each was met first.
    references: Vec<(ObjectRef, usize)>,
    /// How deep the object's values are nested.
    depth: usize,
}

/// The objects that the fonts of a document reach, each read once.
#[derive(Default)]
pub(super) struct FontGraphs {
    /// `None` for an object that is nested too deep.
    contents: Mutex<HashMap<(ObjectRef, FontReading), Option<Arc<OwnContent>>>>,
    /// The references followed so far.
    followed: AtomicUsize,
}

impl FontGraphs {
    /// Forgets what was read.
    pub(super) fn clear(&self) {
        self.contents.lock_or_reset().clear();
    }

    /// Notes that `references` are followed, unless the document's fonts have followed as
    /// many as they may.
    fn follow(&self, references: usize) -> Result<(), FontGraphTooDeep> {
        crate::work::add(crate::work::Work::FontReferences, references);
        let followed = self.followed.fetch_add(references, Ordering::Relaxed);
        if followed.saturating_add(references) <= MAX_FONT_REFERENCES {
            return Ok(());
        }
        if followed <= MAX_FONT_REFERENCES {
            log::warn!(
                "the fonts of the document refer to more than {MAX_FONT_REFERENCES} objects; the \
                 others are read one by one"
            );
        }
        self.followed
            .store(MAX_FONT_REFERENCES + 1, Ordering::Relaxed);
        Err(FontGraphTooDeep)
    }
}

/// The reading of one object's values.
struct OwnReading {
    hasher: FontDigestHasher,
    places: HashMap<ObjectRef, u64>,
    references: Vec<(ObjectRef, usize)>,
    depth: usize,
}

impl PdfDocument {
    /// How deep the font identity walk follows a font's graph. A font
    /// reaches its descendant, its descriptor and their streams in a few
    /// levels; a Type3 font's resources go further but stay well inside.
    pub(super) const FONT_HASH_MAX_DEPTH: usize = 24;

    /// The digest of the graph that `font_obj` roots: a canonical encoding of every object
    /// it reaches.
    ///
    /// An object is encoded by its own values, in which a reference is the place it has among
    /// the object's references, and then by those references in their order. One that is
    /// followed for the first time is encoded by the object it names and given the next
    /// ordinal; a later one, to a shared object or in a cycle, by a marker and that ordinal, so
    /// which object a repeated reference names stays part of the identity. Dictionaries are
    /// read in sorted key order, so the same graph at other object numbers encodes the same.
    ///
    /// The values of an object are read once for the document: many fonts may share one
    /// descendant, whose widths are the most there is to read.
    ///
    /// `None` past [`Self::FONT_HASH_MAX_DEPTH`] levels or [`MAX_FONT_REFERENCES`].
    pub(super) fn font_graph_digest(
        &self,
        font_obj: &Object,
        is_skeleton: bool,
    ) -> Option<FontDigest> {
        // A font kept to this document (a subset, a Type 3 font) is never
        // shared through the process-wide cache, so its identity need only
        // tell it apart from this document's other fonts: its streams are
        // hashed with a fast hash instead of SHA-256. Every route that
        // digests a font decides this from the font itself, so a font always
        // encodes the same way.
        let reading = FontReading {
            is_fast: Self::font_is_document_local(font_obj),
            is_skeleton,
        };
        let mut hasher = FontDigestHasher::new();
        hasher.update(&[u8::from(reading.is_fast), u8::from(reading.is_skeleton)]);
        let content = self.own_content(font_obj, None, reading).ok()?;
        self.digest_graph(&content, 0, reading, &mut HashMap::new(), &mut hasher)
            .ok()?;
        Some(hasher.digest())
    }

    /// Feeds `content`, met `depth` levels in, and what it refers to, to `hasher`.
    fn digest_graph(
        &self,
        content: &OwnContent,
        depth: usize,
        reading: FontReading,
        seen: &mut HashMap<ObjectRef, u64>,
        hasher: &mut FontDigestHasher,
    ) -> Result<(), FontGraphTooDeep> {
        if depth + content.depth > Self::FONT_HASH_MAX_DEPTH {
            return Err(FontGraphTooDeep);
        }
        self.font_graphs.follow(content.references.len())?;
        hasher.update(&content.digest.0);
        for &(reference, at) in &content.references {
            if let Some(ordinal) = seen.get(&reference) {
                hasher.update(&[31]);
                hasher.update(&ordinal.to_le_bytes());
                continue;
            }
            seen.insert(reference, seen.len() as u64);
            match self.own_content_of(reference, reading)? {
                Some(content) => {
                    hasher.update(&[30]);
                    self.digest_graph(&content, depth + at + 1, reading, seen, hasher)?;
                },
                None => hasher.update(&[32]),
            }
        }
        Ok(())
    }

    /// The object `reference` names, read once for the document; `None` when it cannot be
    /// loaded.
    fn own_content_of(
        &self,
        reference: ObjectRef,
        reading: FontReading,
    ) -> Result<Option<Arc<OwnContent>>, FontGraphTooDeep> {
        let key = (reference, reading);
        let known = self.font_graphs.contents.lock_or_reset().get(&key).cloned();
        if let Some(known) = known {
            return known.map(Some).ok_or(FontGraphTooDeep);
        }
        // Read where the document holds it: the walk only reads.
        let Ok(object) = self.load_object_shared(reference) else {
            return Ok(None);
        };
        let content = self
            .own_content(&object, Some(reference), reading)
            .ok()
            .map(Arc::new);
        self.font_graphs
            .contents
            .lock_or_reset()
            .insert(key, content.clone());
        content.map(Some).ok_or(FontGraphTooDeep)
    }

    /// Reads the values of `object`, which `origin` names.
    fn own_content(
        &self,
        object: &Object,
        origin: Option<ObjectRef>,
        reading: FontReading,
    ) -> Result<OwnContent, FontGraphTooDeep> {
        let mut own = OwnReading {
            hasher: FontDigestHasher::new(),
            places: HashMap::new(),
            references: Vec::new(),
            depth: 0,
        };
        self.digest_value(object, origin, 0, reading, &mut own)?;
        self.font_graphs.follow(own.references.len())?;
        Ok(OwnContent {
            digest: own.hasher.digest(),
            references: own.references,
            depth: own.depth,
        })
    }

    /// Feeds `value`, `depth` levels into an object, to the hasher of `own`.
    ///
    /// Every value is a type tag followed by its content, every string, name, key and count
    /// length-prefixed, so two different values cannot encode alike.
    ///
    /// A stream's data is encoded as the digest of its raw, still encoded, bytes, which
    /// [`PdfDocument::font_stream_data_digest`] takes once for each stream object. Raw bytes
    /// tell streams apart: different decoded content yields different encoded bytes under
    /// any deterministic filter; the same content stored under two filters only misses a share.
    fn digest_value(
        &self,
        value: &Object,
        origin: Option<ObjectRef>,
        depth: usize,
        reading: FontReading,
        own: &mut OwnReading,
    ) -> Result<(), FontGraphTooDeep> {
        if depth > Self::FONT_HASH_MAX_DEPTH {
            return Err(FontGraphTooDeep);
        }
        own.depth = own.depth.max(depth);
        match value {
            Object::Reference(reference) => {
                let next = own.references.len() as u64;
                let place = *own.places.entry(*reference).or_insert(next);
                if place == next {
                    own.references.push((*reference, depth));
                }
                own.hasher.update(&[33]);
                own.hasher.update(&place.to_le_bytes());
            },
            Object::Dictionary(entries) => {
                own.hasher.update(&[7]);
                self.digest_entries(entries, depth, reading, own)?;
            },
            Object::Array(items) => {
                crate::work::add(crate::work::Work::FontValues, items.len());
                own.hasher.update(&[6]);
                own.hasher.update(&(items.len() as u64).to_le_bytes());
                for item in items {
                    self.digest_value(item, None, depth + 1, reading, own)?;
                }
            },
            Object::Stream { dict, data } => {
                own.hasher.update(&[9]);
                self.digest_entries(dict, depth, reading, own)?;
                if reading.is_skeleton {
                    own.hasher.update(&[10]);
                    own.hasher.update(&(data.len() as u64).to_le_bytes());
                } else {
                    let digest = self.font_stream_data_digest(origin, data, reading.is_fast);
                    own.hasher.update(&digest);
                }
            },
            Object::Null => own.hasher.update(&[0]),
            Object::Boolean(b) => own.hasher.update(&[1, u8::from(*b)]),
            Object::Integer(i) => {
                own.hasher.update(&[2]);
                own.hasher.update(&i.to_le_bytes());
            },
            // The bit pattern, so equal values encode alike; PDF numeric
            // tokens never parse to NaN.
            Object::Real(r) => {
                own.hasher.update(&[3]);
                own.hasher.update(&r.to_bits().to_le_bytes());
            },
            Object::String(s) => {
                own.hasher.update(&[4]);
                own.hasher.update_len_prefixed(s);
            },
            Object::Name(n) => {
                own.hasher.update(&[5]);
                own.hasher.update_len_prefixed(n.as_bytes());
            },
        }
        Ok(())
    }

    /// The entry count, then each key and its value in sorted key order: the order of a
    /// `HashMap` is random.
    fn digest_entries(
        &self,
        entries: &HashMap<String, Object>,
        depth: usize,
        reading: FontReading,
        own: &mut OwnReading,
    ) -> Result<(), FontGraphTooDeep> {
        let mut keys: Vec<&String> = entries.keys().collect();
        keys.sort_unstable();
        own.hasher.update(&(keys.len() as u64).to_le_bytes());
        for key in keys {
            own.hasher.update_len_prefixed(key.as_bytes());
            self.digest_value(&entries[key], None, depth + 1, reading, own)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../_tests/document__font_identity_tests.rs"]
mod tests;
