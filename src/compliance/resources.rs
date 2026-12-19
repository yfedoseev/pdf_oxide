//! Every resource dictionary a document's pages use, and optionally the
//! content drawn with each, for the checks that inspect resources and content
//! — fonts, colour spaces, images.
//!
//! A page's content draws from its `/Resources` (§7.8.3), inherited from an
//! ancestor page-tree node when the page has none (§7.7.3.4, Table 30). So do
//! the content streams inside it: a Form XObject's `/Resources` (§8.10.1), a
//! Type 3 font's (§9.6.5), a tiling pattern's (§8.7.3.3), and an annotation
//! appearance stream's (§12.5.5), which is itself a form. A check that reads
//! only the page's own dictionary misses all of those, and a check that skips
//! what it cannot load reports a document conformant over content nobody read.
//! This walk visits them all once and reports what it could not read.

use std::collections::{HashMap, HashSet};

use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};

type Dict = HashMap<String, Object>;

/// Scopes visited before the walk stops; a cycle cannot loop it (each
/// stream is visited once), but a file can make it large.
const MAX_SCOPES: usize = 100_000;

/// One resource dictionary, where it was found, and — when the walk was asked
/// for content — the content streams drawn with it, decoded.
#[derive(Debug, Clone)]
pub(crate) struct ResourceScope {
    /// e.g. "page 3", "page 3 / Form XObject Fm1", "page 3 annotation 2 appearance".
    pub location: String,
    pub resources: Dict,
    pub content: Vec<Vec<u8>>,
}

/// The walk's result: every resource dictionary, and every place it could not
/// read, which a check must treat as a failure rather than a pass.
#[derive(Debug, Default)]
pub(crate) struct ResourceWalk {
    pub scopes: Vec<ResourceScope>,
    pub unreadable: Vec<String>,
}

fn resolve(doc: &PdfDocument, obj: &Object) -> Option<Object> {
    match obj {
        Object::Reference(r) => doc.load_object(*r).ok(),
        other => Some(other.clone()),
    }
}

pub(crate) fn resolve_dict(doc: &PdfDocument, obj: &Object) -> Option<Dict> {
    match resolve(doc, obj)? {
        Object::Dictionary(d) => Some(d),
        Object::Stream { dict, .. } => Some(dict),
        _ => None,
    }
}

/// What to visit: a resource dictionary with the content that draws with it —
/// a page's, a stream's (a form, appearance or tiling pattern), or a Type 3
/// font's glyph procedures.
enum Pending {
    Page {
        resources: Option<Object>,
        index: usize,
    },
    Stream(Object),
    Type3(Object),
}

/// Walk every resource dictionary the document's pages use; with
/// `with_content`, also decode the content streams drawn with each.
pub(crate) fn walk_resources_with(doc: &PdfDocument, with_content: bool) -> ResourceWalk {
    let mut walk = ResourceWalk::default();
    let pages = match doc.all_page_refs() {
        Ok(p) => p,
        Err(e) => {
            walk.unreadable.push(format!("the page tree ({e})"));
            return walk;
        },
    };
    // Streams and Type 3 fonts already visited: a form used on every page is
    // one scope. Pages are never merged, even when they share one inherited
    // resource dictionary, because each has its own content.
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut queue: Vec<(String, Pending)> = Vec::new();

    // Queued in reverse so that popping visits page 1 first.
    for (index, page_ref) in pages.iter().enumerate().rev() {
        let where_ = format!("page {}", index + 1);
        let page = match doc.load_object(*page_ref) {
            Ok(Object::Dictionary(d)) => d,
            Ok(_) => {
                walk.unreadable.push(format!("{where_} (not a dictionary)"));
                continue;
            },
            Err(e) => {
                walk.unreadable.push(format!("{where_} ({e})"));
                continue;
            },
        };
        // Annotation appearance streams are forms with resources of their own.
        let annots = page.get("Annots").and_then(|a| resolve(doc, a));
        if let Some(Object::Array(annots)) = annots {
            for (i, annot) in annots.iter().enumerate() {
                let Some(annot) = resolve_dict(doc, annot) else {
                    continue;
                };
                let Some(ap) = annot.get("AP").and_then(|a| resolve_dict(doc, a)) else {
                    continue;
                };
                for key in ["N", "R", "D"] {
                    let Some(entry) = ap.get(key) else { continue };
                    // A stream, or a dictionary of streams by appearance state.
                    let streams: Vec<Object> = match resolve(doc, entry) {
                        Some(Object::Dictionary(states)) => states.values().cloned().collect(),
                        Some(_) => vec![entry.clone()],
                        None => {
                            walk.unreadable
                                .push(format!("{where_} annotation {} /AP /{key}", i + 1));
                            continue;
                        },
                    };
                    for s in streams {
                        let at = format!("{where_} annotation {} appearance", i + 1);
                        queue.push((at, Pending::Stream(s)));
                    }
                }
            }
        }
        // A page with no resources, its own or inherited, uses none.
        let resources = inherited(doc, &page, "Resources");
        queue.push((where_, Pending::Page { resources, index }));
    }

    while let Some((where_, pending)) = queue.pop() {
        if walk.scopes.len() >= MAX_SCOPES {
            walk.unreadable
                .push(format!("{where_} (past {MAX_SCOPES} resource dictionaries)"));
            break;
        }
        let mut content = Vec::new();
        let resources = match pending {
            Pending::Page { resources, index } => {
                if with_content {
                    match doc.get_page_content_data(index) {
                        Ok(data) => content.push(data),
                        Err(e) => walk.unreadable.push(format!("{where_} content ({e})")),
                    }
                }
                match resources.map(|r| resolve_dict(doc, &r)) {
                    Some(Some(d)) => d,
                    Some(None) => {
                        walk.unreadable.push(format!("{where_} /Resources"));
                        Dict::new()
                    },
                    None => Dict::new(),
                }
            },
            Pending::Stream(obj) => {
                if let Object::Reference(r) = obj {
                    if !seen.insert(r) {
                        continue;
                    }
                }
                let stream = match resolve(doc, &obj) {
                    Some(s @ Object::Stream { .. }) => s,
                    _ => {
                        walk.unreadable.push(where_);
                        continue;
                    },
                };
                if with_content {
                    match stream.decode_stream_data() {
                        Ok(data) => content.push(data),
                        Err(e) => walk.unreadable.push(format!("{where_} content ({e})")),
                    }
                }
                let Object::Stream { dict, .. } = stream else {
                    unreachable!("matched a stream above")
                };
                match dict.get("Resources") {
                    Some(r) => resolve_dict(doc, r).unwrap_or_else(|| {
                        walk.unreadable.push(format!("{where_} /Resources"));
                        Dict::new()
                    }),
                    None => Dict::new(),
                }
            },
            Pending::Type3(obj) => {
                if let Object::Reference(r) = obj {
                    if !seen.insert(r) {
                        continue;
                    }
                }
                let Some(font) = resolve_dict(doc, &obj) else {
                    walk.unreadable.push(where_);
                    continue;
                };
                if with_content {
                    let procs = font.get("CharProcs").and_then(|c| resolve_dict(doc, c));
                    let mut procs: Vec<(String, Object)> =
                        procs.unwrap_or_default().into_iter().collect();
                    procs.sort_by(|a, b| a.0.cmp(&b.0));
                    for (glyph, proc_) in procs {
                        match resolve(doc, &proc_).map(|s| s.decode_stream_data()) {
                            Some(Ok(data)) => content.push(data),
                            _ => walk.unreadable.push(format!("{where_} glyph {glyph}")),
                        }
                    }
                }
                font.get("Resources")
                    .and_then(|r| resolve_dict(doc, r))
                    .unwrap_or_default()
            },
        };

        // Forms, Type 3 fonts and tiling patterns inside carry resources and
        // content too. Queued in reverse name order so they pop in order.
        let nested = |category: &str| {
            resources
                .get(category)
                .and_then(|c| resolve_dict(doc, c))
                .map(|m| {
                    let mut v: Vec<(String, Object)> = m.into_iter().collect();
                    v.sort_by(|a, b| b.0.cmp(&a.0));
                    v
                })
                .unwrap_or_default()
        };
        for (name, xobj) in nested("XObject") {
            match resolve_dict(doc, &xobj) {
                Some(d) if d.get("Subtype").and_then(Object::as_name) == Some("Form") => {
                    queue.push((format!("{where_} / Form XObject {name}"), Pending::Stream(xobj)));
                },
                Some(_) => {},
                None => walk.unreadable.push(format!("{where_} / XObject {name}")),
            }
        }
        for (name, font) in nested("Font") {
            match resolve_dict(doc, &font) {
                Some(d) if d.get("Subtype").and_then(Object::as_name) == Some("Type3") => {
                    queue.push((format!("{where_} / Type 3 font {name}"), Pending::Type3(font)));
                },
                Some(_) => {},
                None => walk.unreadable.push(format!("{where_} / font {name}")),
            }
        }
        for (name, pattern) in nested("Pattern") {
            if let Some(d) = resolve_dict(doc, &pattern) {
                if d.get("PatternType").and_then(Object::as_integer) == Some(1) {
                    queue.push((format!("{where_} / pattern {name}"), Pending::Stream(pattern)));
                }
            }
        }
        walk.scopes.push(ResourceScope {
            location: where_,
            resources,
            content,
        });
    }
    walk
}

/// Walk every resource dictionary the document's pages use.
pub(crate) fn walk_resources(doc: &PdfDocument) -> ResourceWalk {
    walk_resources_with(doc, false)
}

/// A page attribute, the page's own or inherited from its nearest ancestor
/// that has it (§7.7.3.4). The parent chain is cycle-guarded.
fn inherited(doc: &PdfDocument, page: &Dict, key: &str) -> Option<Object> {
    if let Some(v) = page.get(key) {
        return Some(v.clone());
    }
    let mut seen = HashSet::new();
    let mut parent = page.get("Parent").and_then(Object::as_reference);
    while let Some(r) = parent {
        if !seen.insert(r) {
            return None;
        }
        let node = resolve_dict(doc, &Object::Reference(r))?;
        if let Some(v) = node.get(key) {
            return Some(v.clone());
        }
        parent = node.get("Parent").and_then(Object::as_reference);
    }
    None
}
