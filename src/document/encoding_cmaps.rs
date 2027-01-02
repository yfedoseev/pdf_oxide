//! The CMaps that composite fonts name as their `/Encoding`, each read once.

use super::PdfDocument;
use crate::cache::{BoundedEntryCache, MutexExt};
use crate::fonts::cmap::{self, CidCMap};
use crate::fonts::predefined_cmap::predefined_cmap;
use crate::object::{Object, ObjectRef};
use std::sync::{Arc, Mutex};

/// An embedded CMap (ISO 32000-1:2008 §9.7.5.3), as any number of fonts may name it.
#[derive(Debug)]
pub(crate) struct EncodingCMap {
    /// Its mappings, over those of the CMap it uses.
    pub(crate) mappings: Arc<CidCMap>,
    /// The `/WMode` its program sets.
    pub(crate) writing_mode: Option<u8>,
    /// Whether all the CMaps it builds on were read, and not only as many as are followed.
    is_whole: bool,
}

/// What is kept of the CMaps read, by their streams; `None` for one that cannot be read.
#[derive(Debug)]
pub(super) struct EncodingCMaps(Mutex<BoundedEntryCache<ObjectRef, Option<Arc<EncodingCMap>>>>);

impl Default for EncodingCMaps {
    fn default() -> Self {
        /// The most CMaps kept, and the most bytes of them.
        const CMAPS_AND_BYTES: (usize, usize) = (1024, 64 << 20);
        let size = |cmap: &Option<Arc<EncodingCMap>>| {
            cmap.as_ref()
                .map_or(0, |cmap| cmap.mappings.retained_bytes())
        };
        Self(Mutex::new(BoundedEntryCache::with_byte_budget(
            CMAPS_AND_BYTES.0,
            CMAPS_AND_BYTES.1,
            size,
        )))
    }
}

/// The most CMaps that one builds on, one over the other.
const MAX_USE_CMAP_DEPTH: usize = 8;

impl EncodingCMaps {
    /// Forgets what was read.
    pub(super) fn clear(&self) {
        self.0.lock_or_recover().clear();
    }
}

impl PdfDocument {
    /// The CMap in the stream `stream`; `None` when it cannot be read.
    pub(crate) fn encoding_cmap(&self, stream: ObjectRef) -> Option<Arc<EncodingCMap>> {
        self.encoding_cmap_over(stream, MAX_USE_CMAP_DEPTH)
    }

    /// [`Self::encoding_cmap`], over no more than `depth` others.
    fn encoding_cmap_over(&self, stream: ObjectRef, depth: usize) -> Option<Arc<EncodingCMap>> {
        // One that is not whole is the answer for the fonts that name it, and not for a
        // CMap over it, which has as many more to follow as it says itself.
        let is_named = depth == MAX_USE_CMAP_DEPTH;
        let is_usable = |read: &Option<Arc<EncodingCMap>>| {
            is_named || read.as_ref().is_none_or(|read| read.is_whole)
        };
        if let Some(known) = self.encoding_cmaps.0.lock_or_recover().get(&stream) {
            if is_usable(known) {
                return known.clone();
            }
        }
        let read = self.read_encoding_cmap(stream, depth).map(Arc::new);
        if is_usable(&read) {
            let mut kept = self.encoding_cmaps.0.lock_or_recover();
            kept.insert(stream, read.clone());
        }
        read
    }

    fn read_encoding_cmap(&self, stream: ObjectRef, depth: usize) -> Option<EncodingCMap> {
        let object = self.load_object_shared(stream).ok()?;
        let Object::Stream { dict, .. } = &*object else {
            return None;
        };
        let program = self.decode_stream_with_encryption(&object, stream).ok()?;
        crate::work::add(crate::work::Work::EncodingCMapReads, 1);
        let own = cmap::parse_cid_cmap(&program);
        let writing_mode = cmap::parse_wmode_directive_public(&String::from_utf8_lossy(&program));
        let mut is_whole = true;
        // Table 120: a CMap has the mappings of the one it uses, a stream or a predefined
        // one, where it has none of its own. The program may name a predefined one that the
        // dictionary leaves out.
        let base = match dict.get("UseCMap") {
            Some(Object::Reference(_)) if depth == 0 => {
                is_whole = false;
                None
            },
            Some(Object::Reference(base)) => {
                self.encoding_cmap_over(*base, depth - 1).map(|base| {
                    is_whole = base.is_whole;
                    Arc::clone(&base.mappings)
                })
            },
            Some(Object::Name(name)) => predefined_cmap(name),
            _ => None,
        };
        let base = base.or_else(|| predefined_cmap(&cmap::usecmap_operand(&program)?));
        let mappings = match base {
            Some(base) => own.with_shared_base(base),
            None => own,
        };
        Some(EncodingCMap {
            mappings: Arc::new(mappings),
            writing_mode,
            is_whole,
        })
    }
}
