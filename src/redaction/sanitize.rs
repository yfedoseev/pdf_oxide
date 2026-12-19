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

use std::collections::HashMap;

use super::options::RedactionOptions;
use crate::object::Object;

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
    match obj {
        Object::Dictionary(d) => Some(d.clone()),
        Object::Stream { dict, .. } => Some(dict.clone()),
        Object::Reference(r) => {
            roots.push(r.id);
            match resolve(r.id) {
                Some(Object::Dictionary(d)) => Some(d),
                Some(Object::Stream { dict, .. }) => Some(dict),
                _ => None,
            }
        },
        _ => None,
    }
}

/// Remove document-level sensitive constructs from a catalog dictionary
/// per the enabled [`RedactionOptions`] toggles (feature-231 §4.6):
///
/// * `scrub_metadata`      → `/Metadata` (catalog XMP)
/// * `remove_javascript`   → `/OpenAction`, `/AA`, `/Names/JavaScript`
/// * `remove_embedded_files` → `/AF`, `/Names/EmbeddedFiles`,
///   `/Names/Renditions` and `/Names/AlternatePresentations`
///
/// `/Names` is re-emitted inline with the scrubbed sub-entries removed;
/// if it ends up empty it is dropped entirely. `resolve` dereferences an
/// indirect `/Names` (or returns `None` if unavailable — then `/Names`
/// is conservatively left untouched and only the directly-removable
/// catalog keys are scrubbed).
pub fn sanitize_catalog(
    catalog: &HashMap<String, Object>,
    opts: &RedactionOptions,
    resolve: impl Fn(u32) -> Option<Object>,
) -> CatalogScrub {
    let mut out = catalog.clone();
    let mut roots: Vec<u32> = Vec::new();
    let mut counts = SanitizeCounts::default();

    if opts.scrub_metadata {
        if let Some(o) = out.remove("Metadata") {
            collect_ref_ids(&o, &mut roots);
            counts.metadata_streams += 1;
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
    let annots = match out.get("Annots") {
        Some(Object::Array(a)) => Some(a.clone()),
        Some(Object::Reference(r)) => resolve(r.id).and_then(|o| o.as_array().cloned()),
        _ => None,
    };
    if let (Some(annots), true) = (annots, opts.remove_embedded_files || opts.remove_javascript) {
        let mut kept = Vec::with_capacity(annots.len());
        let mut annots_changed = false;
        for entry in annots {
            let (id, dict) = match &entry {
                Object::Reference(r) => {
                    (Some(r.id), resolve(r.id).and_then(|o| o.as_dict().cloned()))
                },
                Object::Dictionary(d) => (None, Some(d.clone())),
                _ => (None, None),
            };
            let Some(mut dict) = dict else {
                kept.push(entry);
                continue;
            };
            let subtype = dict.get("Subtype").and_then(|s| s.as_name()).unwrap_or("");
            if opts.remove_embedded_files && is_embedded_media_subtype(subtype) {
                match id {
                    Some(id) => roots.push(id),
                    None => collect_ref_ids(&entry, &mut roots),
                }
                counts.embedded_files += 1;
                annots_changed = true;
                continue;
            }
            let mut annot_changed = false;
            if opts.remove_javascript {
                if let Some(o) = dict.remove("AA") {
                    collect_ref_ids(&o, &mut roots);
                    counts.javascript += 1;
                    annot_changed = true;
                }
                if let Some(a) = dict.get("A").cloned() {
                    let mut walk = ActionWalk::new();
                    match scrub_action(&a, &resolve, &mut roots, &mut walk, 0) {
                        ActionScrub::Keep => {},
                        ActionScrub::Drop => {
                            dict.remove("A");
                            counts.javascript += 1;
                            annot_changed = true;
                        },
                        ActionScrub::Replace(clean) => {
                            if let Object::Reference(r) = &a {
                                roots.push(r.id);
                            }
                            dict.insert("A".to_string(), clean);
                            counts.javascript += 1;
                            annot_changed = true;
                        },
                    }
                }
            }
            match (annot_changed, id) {
                (true, Some(id)) => {
                    replaced.push((id, Object::Dictionary(dict)));
                    kept.push(entry);
                },
                (true, None) => {
                    kept.push(Object::Dictionary(dict));
                    annots_changed = true;
                },
                (false, _) => kept.push(entry),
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
    resolve: &impl Fn(u32) -> Option<Object>,
    roots: &mut Vec<u32>,
    walk: &mut ActionWalk,
    depth: usize,
) -> ActionScrub {
    if walk.budget == 0 || depth > ACTION_CHAIN_DEPTH {
        return ActionScrub::Drop;
    }
    walk.budget -= 1;
    let mut id = None;
    let dict = match action {
        Object::Dictionary(d) => d.clone(),
        Object::Reference(r) => {
            if let Some(verdict) = walk.verdicts.get(&r.id) {
                return verdict.clone();
            }
            if walk.path.contains(&r.id) {
                return ActionScrub::Drop;
            }
            id = Some(r.id);
            match resolve(r.id) {
                Some(Object::Dictionary(d)) => d,
                Some(Object::Stream { dict, .. }) => dict,
                _ => return ActionScrub::Keep,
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
    dict: HashMap<String, Object>,
    resolve: &impl Fn(u32) -> Option<Object>,
    roots: &mut Vec<u32>,
    walk: &mut ActionWalk,
    depth: usize,
) -> ActionScrub {
    if is_javascript_action(&dict) {
        collect_ref_ids(action, roots);
        return ActionScrub::Drop;
    }
    let Some(next) = dict.get("Next").cloned() else {
        return ActionScrub::Keep;
    };
    let entries: Vec<Object> = match &next {
        Object::Array(a) => a.clone(),
        other => vec![other.clone()],
    };
    let mut kept = Vec::with_capacity(entries.len());
    let mut changed = false;
    for entry in entries {
        match scrub_action(&entry, resolve, roots, walk, depth + 1) {
            ActionScrub::Keep => kept.push(entry),
            ActionScrub::Drop => {
                if let Object::Reference(r) = &entry {
                    roots.push(r.id);
                }
                changed = true;
            },
            ActionScrub::Replace(clean) => {
                if let Object::Reference(r) = &entry {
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
    let mut clean = dict;
    match (kept.len(), &next) {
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
mod tests {
    use super::*;
    use crate::object::ObjectRef;

    fn r(id: u32) -> Object {
        Object::Reference(ObjectRef::new(id, 0))
    }

    fn base_catalog() -> HashMap<String, Object> {
        let mut c = HashMap::new();
        c.insert("Type".to_string(), Object::Name("Catalog".to_string()));
        c.insert("Pages".to_string(), r(2));
        c.insert("Metadata".to_string(), r(10));
        c.insert("OpenAction".to_string(), r(11));
        let mut aa = HashMap::new();
        aa.insert("WC".to_string(), r(12));
        c.insert("AA".to_string(), Object::Dictionary(aa));
        c
    }

    #[test]
    fn scrubs_metadata_and_actions_and_records_roots() {
        let cat = base_catalog();
        let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), |_| None);

        assert!(!scrub.catalog.contains_key("Metadata"));
        assert!(!scrub.catalog.contains_key("OpenAction"));
        assert!(!scrub.catalog.contains_key("AA"));
        // structural keys survive
        assert!(scrub.catalog.contains_key("Pages"));
        assert!(scrub.catalog.contains_key("Type"));
        // every removed reference is recorded as an orphan root
        assert!(scrub.removed_roots.contains(&10)); // /Metadata
        assert!(scrub.removed_roots.contains(&11)); // /OpenAction
        assert!(scrub.removed_roots.contains(&12)); // /AA/WC action
        assert_eq!(scrub.counts.metadata_streams, 1);
        // OpenAction + AA == 2 javascript carriers
        assert_eq!(scrub.counts.javascript, 2);
    }

    #[test]
    fn scrubs_names_javascript_and_embedded_files_via_resolver() {
        let mut cat = base_catalog();
        cat.insert("Names".to_string(), r(20));

        let mut names = HashMap::new();
        names.insert("JavaScript".to_string(), r(21));
        names.insert("EmbeddedFiles".to_string(), r(22));
        names.insert("Dests".to_string(), r(23)); // unrelated — must survive
        let names_clone = names.clone();

        let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), move |id| {
            if id == 20 {
                Some(Object::Dictionary(names_clone.clone()))
            } else {
                None
            }
        });

        // /Names re-emitted inline, JS+EF gone, Dests preserved
        let n = match scrub.catalog.get("Names") {
            Some(Object::Dictionary(d)) => d,
            other => panic!("Names should be an inline dict, got {other:?}"),
        };
        assert!(!n.contains_key("JavaScript"));
        assert!(!n.contains_key("EmbeddedFiles"));
        assert!(n.contains_key("Dests"));
        // the old indirect /Names container + the removed subtrees are roots
        assert!(scrub.removed_roots.contains(&20));
        assert!(scrub.removed_roots.contains(&21));
        assert!(scrub.removed_roots.contains(&22));
        assert!(!scrub.removed_roots.contains(&23));
        assert_eq!(scrub.counts.embedded_files, 1);
        // OpenAction + AA + Names/JavaScript == 3
        assert_eq!(scrub.counts.javascript, 3);
    }

    #[test]
    fn empty_names_after_scrub_is_dropped() {
        let mut cat = base_catalog();
        let mut names = HashMap::new();
        names.insert("JavaScript".to_string(), r(21));
        names.insert("EmbeddedFiles".to_string(), r(22));
        cat.insert("Names".to_string(), Object::Dictionary(names));

        let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), |_| None);
        assert!(!scrub.catalog.contains_key("Names"));
    }

    #[test]
    fn toggles_are_respected() {
        let mut cat = base_catalog();
        let mut names = HashMap::new();
        names.insert("JavaScript".to_string(), r(21));
        names.insert("EmbeddedFiles".to_string(), r(22));
        cat.insert("Names".to_string(), Object::Dictionary(names));

        let opts = RedactionOptions {
            scrub_metadata: false,
            remove_javascript: false,
            remove_embedded_files: true,
            ..RedactionOptions::default()
        };
        let scrub = sanitize_catalog(&cat, &opts, |_| None);

        // metadata + JS kept; only embedded files removed
        assert!(scrub.catalog.contains_key("Metadata"));
        assert!(scrub.catalog.contains_key("OpenAction"));
        let n = match scrub.catalog.get("Names") {
            Some(Object::Dictionary(d)) => d,
            other => panic!("Names dict expected, got {other:?}"),
        };
        assert!(n.contains_key("JavaScript"));
        assert!(!n.contains_key("EmbeddedFiles"));
        assert_eq!(
            scrub.counts,
            SanitizeCounts {
                metadata_streams: 0,
                javascript: 0,
                embedded_files: 1,
            }
        );
        assert_eq!(scrub.counts.total(), 1);
    }

    #[test]
    fn nothing_removed_when_all_toggles_off() {
        let cat = base_catalog();
        let opts = RedactionOptions {
            scrub_metadata: false,
            remove_javascript: false,
            remove_embedded_files: false,
            ..RedactionOptions::default()
        };
        let scrub = sanitize_catalog(&cat, &opts, |_| None);
        assert_eq!(scrub.catalog.len(), cat.len());
        assert!(scrub.removed_roots.is_empty());
        assert_eq!(scrub.counts.total(), 0);
    }

    fn rendition_js() -> Object {
        let mut a = HashMap::new();
        a.insert("S".to_string(), Object::Name("Rendition".to_string()));
        a.insert("JS".to_string(), Object::String(b"app.alert(1)".to_vec()));
        Object::Dictionary(a)
    }

    fn goto(next: Option<Object>) -> Object {
        let mut a = HashMap::new();
        a.insert("S".to_string(), Object::Name("GoTo".to_string()));
        if let Some(n) = next {
            a.insert("Next".to_string(), n);
        }
        Object::Dictionary(a)
    }

    fn page_with_annot_action(action: Object) -> HashMap<String, Object> {
        let mut annot = HashMap::new();
        annot.insert("Subtype".to_string(), Object::Name("Link".to_string()));
        annot.insert("A".to_string(), action);
        let mut page = HashMap::new();
        page.insert("Annots".to_string(), Object::Array(vec![Object::Dictionary(annot)]));
        page
    }

    fn first_annot(page: &HashMap<String, Object>) -> HashMap<String, Object> {
        match page.get("Annots") {
            Some(Object::Array(a)) => a[0].as_dict().cloned().expect("inline annotation"),
            other => panic!("Annots: {other:?}"),
        }
    }

    #[test]
    fn test_a_rendition_action_with_a_script_is_dropped() {
        let page = page_with_annot_action(rendition_js());
        let scrub = sanitize_page(&page, &RedactionOptions::default(), |_| None);
        assert!(!first_annot(&scrub.page).contains_key("A"));
        assert_eq!(scrub.counts.javascript, 1);
    }

    #[test]
    fn test_a_scripted_next_is_cut_and_the_harmless_action_stays() {
        let page = page_with_annot_action(goto(Some(rendition_js())));
        let scrub = sanitize_page(&page, &RedactionOptions::default(), |_| None);
        let a = first_annot(&scrub.page);
        let action = a.get("A").and_then(|o| o.as_dict()).expect("action kept");
        assert_eq!(action.get("S").and_then(|s| s.as_name()), Some("GoTo"));
        assert!(!action.contains_key("Next"));
    }

    #[test]
    fn test_a_next_cycle_between_actions_ends() {
        let mut a = HashMap::new();
        a.insert("S".to_string(), Object::Name("GoTo".to_string()));
        a.insert("Next".to_string(), r(9));
        let a2 = a.clone();
        let page = page_with_annot_action(Object::Dictionary(a));
        let scrub = sanitize_page(&page, &RedactionOptions::default(), move |id| {
            (id == 9).then(|| Object::Dictionary(a2.clone()))
        });
        assert!(first_annot(&scrub.page).contains_key("A"));
    }

    /// A scripted action listed twice, or reached by two routes, is removed
    /// each time it is reached.
    #[test]
    fn test_a_scripted_action_reached_twice_is_removed_both_times() {
        let resolve = |id: u32| match id {
            9 => Some(rendition_js()),
            8 => Some(goto(Some(r(9)))),
            _ => None,
        };
        let twice = goto(Some(Object::Array(vec![r(9), r(9)])));
        let scrub =
            sanitize_page(&page_with_annot_action(twice), &RedactionOptions::default(), resolve);
        let a = first_annot(&scrub.page);
        let action = a.get("A").and_then(|o| o.as_dict()).expect("action kept");
        assert!(!action.contains_key("Next"), "both entries are gone: {action:?}");
        let diamond = goto(Some(Object::Array(vec![r(8), r(9)])));
        let scrub =
            sanitize_page(&page_with_annot_action(diamond), &RedactionOptions::default(), resolve);
        let a = first_annot(&scrub.page);
        let action = a.get("A").and_then(|o| o.as_dict()).expect("action kept");
        match action.get("Next") {
            Some(Object::Array(a)) => {
                assert_eq!(a.len(), 1);
                assert!(!a[0].as_dict().expect("inline").contains_key("Next"));
            },
            other => panic!("Next: {other:?}"),
        }
    }

    #[test]
    fn test_media_annotations_are_removed_with_embedded_files() {
        let mut annots = Vec::new();
        for st in ["Sound", "Movie", "Screen", "RichMedia", "3D", "Text"] {
            let mut d = HashMap::new();
            d.insert("Subtype".to_string(), Object::Name(st.to_string()));
            annots.push(Object::Dictionary(d));
        }
        let mut page = HashMap::new();
        page.insert("Annots".to_string(), Object::Array(annots));
        let scrub = sanitize_page(&page, &RedactionOptions::default(), |_| None);
        let kept = match scrub.page.get("Annots") {
            Some(Object::Array(a)) => a.len(),
            _ => 0,
        };
        assert_eq!(kept, 1, "only the Text annotation stays");
        assert_eq!(scrub.counts.embedded_files, 5);
    }

    #[test]
    fn test_name_trees_of_renditions_and_presentations_are_removed() {
        let mut cat = base_catalog();
        let mut names = HashMap::new();
        names.insert("Renditions".to_string(), r(31));
        names.insert("AlternatePresentations".to_string(), r(32));
        names.insert("Dests".to_string(), r(33));
        cat.insert("Names".to_string(), Object::Dictionary(names));
        let scrub = sanitize_catalog(&cat, &RedactionOptions::default(), |_| None);
        let n = scrub
            .catalog
            .get("Names")
            .and_then(|o| o.as_dict())
            .expect("Names");
        assert!(!n.contains_key("Renditions") && !n.contains_key("AlternatePresentations"));
        assert!(n.contains_key("Dests"));
        assert!(scrub.removed_roots.contains(&31) && scrub.removed_roots.contains(&32));
    }
}
