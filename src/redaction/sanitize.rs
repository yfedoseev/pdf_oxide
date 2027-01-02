//! Standalone document sanitization (T10) — the catalog-scrub
//! decision layer (feature-231 §4.6 / §5.1 `sanitize_document`).
//!
//! Cosmetic/legacy redaction left document-level secrets untouched even
//! when the page content was removed: the XMP `/Metadata` stream, the
//! `/Info` dictionary, document JavaScript (`/OpenAction`, `/AA`,
//! `/Names/JavaScript`) and `/Names/EmbeddedFiles` all survived. This
//! module decides *what* to strip from a catalog dictionary; the engine
//! ([`crate::editor::DocumentEditor::sanitize_document`]) resolves the
//! referenced object graph and enforces G6 (no residual objects).
//!
//! It is a pure function with an injected resolver (SOLID-D — the
//! document graph is a dependency, not a hard-coded one), so it is unit
//! testable without a real PDF and reused unchanged by the engine.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::options::RedactionOptions;
use crate::object::Object;

/// Reads the indirect object of a number, shared rather than copied.
pub(crate) type Resolve<'a> = &'a dyn Fn(u32) -> Option<Arc<Object>>;

/// Per-category counts of what the catalog scrub removed (feature-231
/// §5.1 — surfaced so callers can assert the scrub did real work).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SanitizeCounts {
    /// Catalog `/Metadata` (XMP) streams removed (0 or 1).
    pub metadata_streams: usize,
    /// Document JavaScript / action carriers removed
    /// (`/OpenAction`, `/AA`, `/Names/JavaScript`).
    pub javascript: usize,
    /// `/Names/EmbeddedFiles` name-tree roots removed (0 or 1).
    pub embedded_files: usize,
}

impl SanitizeCounts {
    /// Total number of top-level constructs removed.
    pub fn total(&self) -> usize {
        self.metadata_streams + self.javascript + self.embedded_files
    }
}

/// Outcome of [`sanitize_catalog`].
#[derive(Debug, Clone)]
pub struct CatalogScrub {
    /// The catalog with sensitive keys removed. `/Names` is re-emitted
    /// inline (the original `/Names` container, if it was an indirect
    /// object, becomes an orphan root so its bytes cannot survive).
    pub catalog: HashMap<String, Object>,
    /// Object ids the removed keys pointed at (subtree roots). The
    /// engine expands these into the full unreachable subtree and
    /// hard-excludes it from the output (G6 — a secret must not survive
    /// even as a GC-missed orphan).
    pub removed_roots: Vec<u32>,
    /// What was removed, by category.
    pub counts: SanitizeCounts,
}

/// Recursively collect every indirect-reference id reachable *within*
/// `obj` itself (one level of structure — arrays/dicts/streams), without
/// dereferencing. The engine follows these roots through the document.
pub(crate) fn collect_ref_ids(obj: &Object, out: &mut Vec<u32>) {
    match obj {
        Object::Reference(r) => out.push(r.id),
        Object::Array(a) => a.iter().for_each(|o| collect_ref_ids(o, out)),
        Object::Dictionary(d) => d.values().for_each(|o| collect_ref_ids(o, out)),
        Object::Stream { dict, .. } => dict.values().for_each(|o| collect_ref_ids(o, out)),
        _ => {},
    }
}

/// Resolve `obj` to an owned dictionary: inline dicts/streams are taken
/// as-is, a `Reference` is resolved via `resolve` (recording its id as a
/// removed root so the now-replaced container cannot survive).
fn as_owned_dict(
    obj: &Object,
    resolve: &impl Fn(u32) -> Option<Object>,
    roots: &mut Vec<u32>,
) -> Option<HashMap<String, Object>> {
    let mut found = obj.clone();
    let mut seen = HashSet::new();
    loop {
        match found {
            Object::Dictionary(dict) | Object::Stream { dict, .. } => return Some(dict),
            // An object may be a reference to another (§7.3.10).
            Object::Reference(r) if seen.insert(r.id) => {
                roots.push(r.id);
                found = resolve(r.id)?;
            },
            _ => return None,
        }
    }
}

/// Remove document-level sensitive constructs from a catalog dictionary
/// per the enabled [`RedactionOptions`] toggles (feature-231 §4.6):
///
/// * `scrub_metadata`      → `/Metadata` (catalog XMP), `/PieceInfo` (§14.5)
/// * `remove_javascript`   → `/OpenAction`, `/AA`, `/Names/JavaScript`
/// * `remove_embedded_files` → `/AF`, `/Names/EmbeddedFiles`,
///   `/Names/Renditions` and `/Names/AlternatePresentations`
///
/// `/Names` is re-emitted inline with the scrubbed sub-entries removed;
/// if it ends up empty it is dropped entirely, and so is one that is no
/// dictionary or that `resolve`, which dereferences an indirect `/Names`,
/// has no object for: what it may hold cannot be told.
pub fn sanitize_catalog(
    catalog: &HashMap<String, Object>,
    opts: &RedactionOptions,
    resolve: impl Fn(u32) -> Option<Object>,
) -> CatalogScrub {
    let mut out = catalog.clone();
    let mut roots: Vec<u32> = Vec::new();
    let mut counts = SanitizeCounts::default();

    if opts.scrub_metadata {
        for key in ["Metadata", "PieceInfo"] {
            if let Some(o) = out.remove(key) {
                collect_ref_ids(&o, &mut roots);
                counts.metadata_streams += 1;
            }
        }
    }

    if opts.remove_javascript {
        for key in ["OpenAction", "AA"] {
            if let Some(o) = out.remove(key) {
                collect_ref_ids(&o, &mut roots);
                counts.javascript += 1;
            }
        }
    }

    // Associated files (§14.13, PDF 2.0) are embedded files too.
    if opts.remove_embedded_files {
        if let Some(o) = out.remove("AF") {
            collect_ref_ids(&o, &mut roots);
            counts.embedded_files += 1;
        }
    }

    // `/Names` sub-entries (JavaScript, EmbeddedFiles) — re-emit the
    // container inline with the scrubbed entries gone.
    let want_js = opts.remove_javascript;
    let want_ef = opts.remove_embedded_files;
    if (want_js || want_ef) && out.contains_key("Names") {
        let names_obj = out.get("Names").cloned().expect("contains_key");
        if let Some(mut names) = as_owned_dict(&names_obj, &resolve, &mut roots) {
            if want_js {
                if let Some(o) = names.remove("JavaScript") {
                    collect_ref_ids(&o, &mut roots);
                    counts.javascript += 1;
                }
            }
            if want_ef {
                if let Some(o) = names.remove("EmbeddedFiles") {
                    collect_ref_ids(&o, &mut roots);
                    counts.embedded_files += 1;
                }
            }
            if want_ef {
                // Rendition (§13.2.3) and alternate-presentation (§13.5)
                // trees embed media streams (Table 31).
                for key in ["Renditions", "AlternatePresentations"] {
                    if let Some(o) = names.remove(key) {
                        collect_ref_ids(&o, &mut roots);
                        counts.embedded_files += 1;
                    }
                }
            }
            if names.is_empty() {
                out.remove("Names");
            } else {
                out.insert("Names".to_string(), Object::Dictionary(names));
            }
        } else {
            out.remove("Names");
        }
    }

    CatalogScrub {
        catalog: out,
        removed_roots: roots,
        counts,
    }
}

/// The result of [`sanitize_page`].
#[derive(Debug, Clone)]
pub struct PageScrub {
    /// The page dictionary with the scrubbed entries gone and its `/Annots`
    /// rewritten inline when an annotation was dropped or changed.
    pub page: HashMap<String, Object>,
    /// Indirect annotations rewritten in place: `(object number, new dict)`.
    pub replaced: Vec<(u32, Object)>,
    /// Object numbers orphaned by the removals, for the caller to drop when
    /// nothing else reaches them.
    pub removed_roots: Vec<u32>,
    /// What was removed.
    pub counts: SanitizeCounts,
    /// Whether anything changed.
    pub changed: bool,
}

/// Apply the document-wide scrubs to one page and its annotations, as
/// [`sanitize_catalog`] applies them to the catalog:
///
/// * `remove_embedded_files` → the page `/AF` array (§14.13) and every
///   FileAttachment, Sound, Movie, Screen, RichMedia and 3D annotation
///   (§12.5.6.15-18, §13.6)
/// * `remove_javascript` → the page `/AA` (Table 30) and each annotation's
///   `/AA` and its `/A` when scripted (`JavaScript` or any action with
///   `/JS`, §12.6.4.13/16), including scripted actions chained by `/Next`
/// * `scrub_metadata` → the page `/Metadata` (§14.3.2) and `/PieceInfo` (§14.5)
pub fn sanitize_page(
    page: &HashMap<String, Object>,
    opts: &RedactionOptions,
    resolve: impl Fn(u32) -> Option<Object>,
) -> PageScrub {
    sanitize_page_of(page, opts, &|id| resolve(id).map(Arc::new))
}

/// [`sanitize_page`] with the objects shared rather than copied: most pages
/// have nothing to remove.
pub(crate) fn sanitize_page_of(
    page: &HashMap<String, Object>,
    opts: &RedactionOptions,
    resolve: Resolve<'_>,
) -> PageScrub {
    let mut out = page.clone();
    let mut roots = Vec::new();
    let mut counts = SanitizeCounts::default();
    let mut changed = false;
    let mut drop_key = |out: &mut HashMap<String, Object>, key: &str, tally: &mut usize| {
        if let Some(o) = out.remove(key) {
            collect_ref_ids(&o, &mut roots);
            *tally += 1;
            true
        } else {
            false
        }
    };
    if opts.remove_embedded_files {
        changed |= drop_key(&mut out, "AF", &mut counts.embedded_files);
    }
    if opts.remove_javascript {
        changed |= drop_key(&mut out, "AA", &mut counts.javascript);
    }
    if opts.scrub_metadata {
        changed |= drop_key(&mut out, "Metadata", &mut counts.metadata_streams);
        changed |= drop_key(&mut out, "PieceInfo", &mut counts.metadata_streams);
    }

    let mut replaced = Vec::new();
    let shared;
    let annots = match page.get("Annots") {
        Some(Object::Reference(r)) => {
            shared = resolve(r.id);
            shared.as_deref()
        },
        direct => direct,
    };
    if let (Some(Object::Array(annots)), true) =
        (annots, opts.remove_embedded_files || opts.remove_javascript)
    {
        let mut kept = Vec::with_capacity(annots.len());
        let mut annots_changed = false;
        for entry in annots {
            let shared;
            let (id, annot) = match entry {
                Object::Reference(r) => {
                    shared = resolve(r.id);
                    (Some(r.id), shared.as_deref())
                },
                direct => (None, Some(direct)),
            };
            let Some(Object::Dictionary(dict) | Object::Stream { dict, .. }) = annot else {
                kept.push(entry.clone());
                continue;
            };
            let subtype = name_in(dict, "Subtype", resolve).unwrap_or_default();
            if opts.remove_embedded_files && is_embedded_media_subtype(&subtype) {
                match id {
                    Some(id) => roots.push(id),
                    None => collect_ref_ids(entry, &mut roots),
                }
                counts.embedded_files += 1;
                annots_changed = true;
                continue;
            }
            // The annotation without its scripts, once one is found.
            let mut edited: Option<HashMap<String, Object>> = None;
            if opts.remove_javascript {
                if let Some(o) = dict.get("AA") {
                    collect_ref_ids(o, &mut roots);
                    counts.javascript += 1;
                    edited.get_or_insert_with(|| dict.clone()).remove("AA");
                }
                if let Some(a) = dict.get("A") {
                    let mut walk = ActionWalk::new();
                    match scrub_action(a, resolve, &mut roots, &mut walk, 0) {
                        ActionScrub::Keep => {},
                        ActionScrub::Drop => {
                            edited.get_or_insert_with(|| dict.clone()).remove("A");
                            counts.javascript += 1;
                        },
                        ActionScrub::Replace(clean) => {
                            if let Object::Reference(r) = a {
                                roots.push(r.id);
                            }
                            edited
                                .get_or_insert_with(|| dict.clone())
                                .insert("A".to_string(), clean);
                            counts.javascript += 1;
                        },
                    }
                }
            }
            match (edited, id) {
                (Some(edited), Some(id)) => {
                    replaced.push((id, Object::Dictionary(edited)));
                    kept.push(entry.clone());
                },
                (Some(edited), None) => {
                    kept.push(Object::Dictionary(edited));
                    annots_changed = true;
                },
                (None, _) => kept.push(entry.clone()),
            }
        }
        if annots_changed {
            if let Some(Object::Reference(r)) = out.get("Annots") {
                roots.push(r.id);
            }
            out.insert("Annots".to_string(), Object::Array(kept));
            changed = true;
        }
        changed |= !replaced.is_empty();
    }

    PageScrub {
        page: out,
        replaced,
        removed_roots: roots,
        counts,
        changed,
    }
}

/// Apply the scrubs to an object that is neither the catalog nor a page:
///
/// * `scrub_metadata` → `/Metadata` of any stream or dictionary (§14.3.2: any
///   component of a document may have one) and a stream's `/PieceInfo` (§14.5)
/// * `remove_embedded_files` → `/AF` (§14.13, PDF 2.0) and a file
///   specification's embedded bytes, `/EF` and `/RF` (Table 44), whatever
///   refers to it
///
/// Dictionaries written inside the object are reached too. Returns whether
/// anything was removed, with what the removals referred to in `roots`.
pub(crate) fn sanitize_object(
    obj: &mut Object,
    opts: &RedactionOptions,
    resolve: Resolve<'_>,
    roots: &mut Vec<u32>,
    counts: &mut SanitizeCounts,
) -> bool {
    let (dict, stream) = match obj {
        Object::Array(items) => {
            let mut changed = false;
            for item in items {
                changed |= sanitize_object(item, opts, resolve, roots, counts);
            }
            return changed;
        },
        Object::Dictionary(d) => (d, false),
        Object::Stream { dict, .. } => (dict, true),
        _ => return false,
    };
    let gone = removable_keys(dict, stream, opts, resolve);
    let changed = !gone.is_empty();
    for key in gone {
        if let Some(o) = dict.remove(key) {
            collect_ref_ids(&o, roots);
            match key {
                "Metadata" | "PieceInfo" => counts.metadata_streams += 1,
                _ => counts.embedded_files += 1,
            }
        }
    }
    dict.values_mut().fold(changed, |changed, value| {
        sanitize_object(value, opts, resolve, roots, counts) || changed
    })
}

/// Whether [`sanitize_object`] would remove anything from `obj`.
pub(crate) fn has_something_to_remove(
    obj: &Object,
    opts: &RedactionOptions,
    resolve: Resolve<'_>,
) -> bool {
    let (dict, stream) = match obj {
        Object::Array(items) => {
            return items
                .iter()
                .any(|item| has_something_to_remove(item, opts, resolve));
        },
        Object::Dictionary(d) => (d, false),
        Object::Stream { dict, .. } => (dict, true),
        _ => return false,
    };
    !removable_keys(dict, stream, opts, resolve).is_empty()
        || dict
            .values()
            .any(|value| has_something_to_remove(value, opts, resolve))
}

/// The name `dict` has under `key`, which may be an object of its own (§7.3.10).
fn name_in(dict: &HashMap<String, Object>, key: &str, resolve: Resolve<'_>) -> Option<String> {
    let name = |object: &Object| object.as_name().map(str::to_string);
    match dict.get(key)? {
        Object::Reference(r) => name(&*resolve(r.id)?),
        direct => name(direct),
    }
}

/// The keys [`sanitize_object`] removes from `dict` itself, the dictionary of
/// a stream when `stream`.
fn removable_keys(
    dict: &HashMap<String, Object>,
    stream: bool,
    opts: &RedactionOptions,
    resolve: Resolve<'_>,
) -> Vec<&'static str> {
    // A resource may be named like one of these keys (`/Font << /AF 5 0 R >>`):
    // the value has to be what the key stands for.
    let holds = |o: &Object, wanted: &dyn Fn(&Object) -> bool| match o {
        Object::Reference(r) => resolve(r.id).is_some_and(|object| wanted(&object)),
        direct => wanted(direct),
    };
    let is_metadata = |o: &Object| {
        matches!(o, Object::Stream { dict, .. }
            if name_in(dict, "Type", resolve).as_deref() == Some("Metadata"))
    };
    let is_file = |o: &Object| {
        o.as_dict().is_some_and(|d| {
            d.contains_key("EF")
                || matches!(name_in(d, "Type", resolve).as_deref(), Some("Filespec" | "F"))
        })
    };
    let mut gone = Vec::new();
    if opts.scrub_metadata {
        if dict
            .get("Metadata")
            .is_some_and(|m| stream || holds(m, &is_metadata))
        {
            gone.push("Metadata");
        }
        if stream && dict.contains_key("PieceInfo") {
            gone.push("PieceInfo");
        }
    }
    if opts.remove_embedded_files {
        let files = |o: &Object| match o {
            Object::Array(a) => a.iter().any(|o| holds(o, &is_file)),
            one => is_file(one),
        };
        if dict.get("AF").is_some_and(|f| stream || holds(f, &files)) {
            gone.push("AF");
        }
        let specification = ["F", "UF", "DOS", "Mac", "Unix"]
            .iter()
            .any(|k| dict.contains_key(*k))
            || matches!(name_in(dict, "Type", resolve).as_deref(), Some("Filespec" | "F"));
        if specification {
            gone.extend(["EF", "RF"].into_iter().filter(|k| dict.contains_key(*k)));
        }
    }
    gone
}

/// Whether an XFA form (§12.7.8), the value of `/AcroForm /XFA`, carries a
/// script: any of its packets has a `script` element, or cannot be read.
pub(crate) fn xfa_has_script(xfa: &Object, load: &dyn Fn(&Object) -> Option<Object>) -> bool {
    let packets = match load(xfa) {
        // Named and content alternate; one that is not there is unread.
        Some(Object::Array(a)) => match a.iter().map(load).collect::<Option<Vec<_>>>() {
            Some(packets) => packets,
            None => return true,
        },
        Some(one) => vec![one],
        None => return true,
    };
    // One packet may be cut anywhere, a tag's name included.
    let mut text = Vec::new();
    for packet in packets {
        if let Object::Stream { .. } = packet {
            match packet.decode_stream_data() {
                Ok(data) => text.extend(data.into_iter().filter(|&b| b != 0)),
                Err(_) => return true,
            }
        }
    }
    text.windows(7)
        .any(|w| matches!(w[0], b'<' | b':') && &w[1..] == b"script")
}

/// Annotation subtypes whose payload is embedded file or media data:
/// FileAttachment (§12.5.6.15), Sound (§12.5.6.16), Movie (§12.5.6.17),
/// Screen (§12.5.6.18, renditions §13.2), 3D (§13.6) and RichMedia
/// (ISO 32000-2 §13.7).
fn is_embedded_media_subtype(subtype: &str) -> bool {
    matches!(subtype, "FileAttachment" | "Sound" | "Movie" | "Screen" | "RichMedia" | "3D")
}

/// An action carries a script when its type is `JavaScript` (§12.6.4.16)
/// or it has a `/JS` entry, as a Rendition action may (§12.6.4.13).
fn is_javascript_action(action: &HashMap<String, Object>) -> bool {
    action.get("S").and_then(|s| s.as_name()) == Some("JavaScript") || action.contains_key("JS")
}

/// Upper bound on the action dictionaries examined for one annotation, so
/// a hostile `/Next` graph (cycles, wide fan-out) cannot stall the scrub.
const ACTION_CHAIN_BUDGET: usize = 256;
/// Upper bound on `/Next` nesting depth.
const ACTION_CHAIN_DEPTH: usize = 64;

#[derive(Clone)]
enum ActionScrub {
    /// No script anywhere in the chain; leave the entry untouched.
    Keep,
    /// The action itself is scripted (or the chain is too deep, too wide or
    /// cyclic to vet); remove it.
    Drop,
    /// The action is harmless but a `/Next` successor was scripted;
    /// the cleaned action replaces it.
    Replace(Object),
}

/// State of one walk over an annotation's action chain.
struct ActionWalk {
    /// Indirect actions on the path from the root to the action being
    /// vetted: reaching one again is a cycle.
    path: Vec<u32>,
    /// The verdict reached for each indirect action, so an action reached
    /// again (a repeated or diamond `/Next`) gets the same verdict.
    verdicts: HashMap<u32, ActionScrub>,
    /// Action dictionaries still to be examined, over the whole walk.
    budget: usize,
}

impl ActionWalk {
    fn new() -> Self {
        Self {
            path: Vec::new(),
            verdicts: HashMap::new(),
            budget: ACTION_CHAIN_BUDGET,
        }
    }
}

/// Vet an action and the actions chained from it through `/Next`
/// (§12.6.2, Table 193). Scripted actions are removed from the chain, every
/// time they are reached. A chain that cannot be fully examined (budget or
/// depth exceeded) or that loops back on itself is dropped rather than kept
/// unchecked: a kept edge to an action being rewritten would leave the
/// original reachable.
fn scrub_action(
    action: &Object,
    resolve: Resolve<'_>,
    roots: &mut Vec<u32>,
    walk: &mut ActionWalk,
    depth: usize,
) -> ActionScrub {
    if walk.budget == 0 || depth > ACTION_CHAIN_DEPTH {
        return ActionScrub::Drop;
    }
    walk.budget -= 1;
    let mut id = None;
    let shared;
    let dict = match action {
        Object::Dictionary(d) => d,
        Object::Reference(r) => {
            if let Some(verdict) = walk.verdicts.get(&r.id) {
                return verdict.clone();
            }
            if walk.path.contains(&r.id) {
                return ActionScrub::Drop;
            }
            id = Some(r.id);
            shared = resolve(r.id);
            match shared.as_deref().and_then(Object::as_dict) {
                Some(d) => d,
                None => return ActionScrub::Keep,
            }
        },
        _ => return ActionScrub::Keep,
    };
    if let Some(id) = id {
        walk.path.push(id);
    }
    let verdict = scrub_action_dict(action, dict, resolve, roots, walk, depth);
    if let Some(id) = id {
        walk.path.pop();
        walk.verdicts.insert(id, verdict.clone());
    }
    verdict
}

fn scrub_action_dict(
    action: &Object,
    dict: &HashMap<String, Object>,
    resolve: Resolve<'_>,
    roots: &mut Vec<u32>,
    walk: &mut ActionWalk,
    depth: usize,
) -> ActionScrub {
    if is_javascript_action(dict) {
        collect_ref_ids(action, roots);
        return ActionScrub::Drop;
    }
    let Some(next) = dict.get("Next") else {
        return ActionScrub::Keep;
    };
    let entries = match next {
        Object::Array(a) => a.as_slice(),
        one => std::slice::from_ref(one),
    };
    let mut kept = Vec::with_capacity(entries.len());
    let mut changed = false;
    for entry in entries {
        match scrub_action(entry, resolve, roots, walk, depth + 1) {
            ActionScrub::Keep => kept.push(entry.clone()),
            ActionScrub::Drop => {
                if let Object::Reference(r) = entry {
                    roots.push(r.id);
                }
                changed = true;
            },
            ActionScrub::Replace(clean) => {
                if let Object::Reference(r) = entry {
                    roots.push(r.id);
                }
                kept.push(clean);
                changed = true;
            },
        }
    }
    if !changed {
        return ActionScrub::Keep;
    }
    let mut clean = dict.clone();
    match (kept.len(), next) {
        (0, _) => {
            clean.remove("Next");
        },
        (1, Object::Dictionary(_) | Object::Reference(_)) => {
            clean.insert("Next".to_string(), kept.remove(0));
        },
        _ => {
            clean.insert("Next".to_string(), Object::Array(kept));
        },
    }
    ActionScrub::Replace(Object::Dictionary(clean))
}

#[cfg(test)]
#[path = "_tests/sanitize__tests.rs"]
mod tests;
