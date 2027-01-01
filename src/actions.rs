//! The document's action graph (ISO 32000-1:2008 §12.6).
//!
//! An action is attached to an *owner* under a *trigger*: the catalog's
//! `/OpenAction` and `/AA` (Table 28), a page's `/AA` (Table 30), an
//! annotation's `/A` and `/AA` (Tables 168, 194), a form field's `/AA`
//! (Table 220) and an outline item's `/A` (Table 153). Every action may name
//! further actions under `/Next`, "either a single action dictionary or an
//! array of action dictionaries" (Table 193, §12.6.2), so one trigger reaches
//! a tree of actions.
//!
//! A check that looks at one owner, or at an action without its `/Next`
//! chain, misses the rest; this module walks all of them once, for every
//! caller that must find or remove an action type — PDF/A and PDF/X
//! validation and the PDF/A converter.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::object::{Object, ObjectRef};

type Dict = HashMap<String, Object>;

/// Reads an indirect object, shared rather than copied: a walk looks at every
/// page, annotation and field of a document, and keeps next to nothing.
pub(crate) type Load<'a> = &'a dyn Fn(ObjectRef) -> Option<Arc<Object>>;

/// Owners and chained actions visited before a walk stops. A file cannot
/// make a walk unbounded with a cycle (every reference is visited once), but
/// it can make one large; past this, the rest is not visited.
const MAX_NODES: usize = 1_000_000;

/// Where an action owner is stored, so that an edited copy can be written
/// back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum OwnerSite {
    /// The document catalog.
    Catalog,
    /// An indirect object.
    Indirect(ObjectRef),
    /// A dictionary written directly into an `/Annots` array, at `index`.
    InlineAnnotation {
        /// Where the array is.
        annots: AnnotsSite,
        /// The dictionary's position in it.
        index: usize,
    },
}

/// Where a page's `/Annots` array is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AnnotsSite {
    /// Directly in the page dictionary, the indirect object `page`.
    InPage(ObjectRef),
    /// As an indirect array object of its own.
    Array(ObjectRef),
}

/// What an owner is, for messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnerKind {
    Catalog,
    Page,
    Annotation,
    Field,
    OutlineItem,
}

impl OwnerKind {
    pub(crate) fn describe(self) -> &'static str {
        match self {
            OwnerKind::Catalog => "the document catalog",
            OwnerKind::Page => "a page",
            OwnerKind::Annotation => "an annotation",
            OwnerKind::Field => "a form field",
            OwnerKind::OutlineItem => "an outline item",
        }
    }
}

/// A dictionary that may carry actions.
#[derive(Debug, Clone)]
pub(crate) struct ActionOwner {
    pub site: OwnerSite,
    pub kind: OwnerKind,
    object: Arc<Object>,
}

impl ActionOwner {
    /// The owner's entries.
    pub(crate) fn dict(&self) -> &Dict {
        entries(&self.object)
    }
}

/// The entries of `object`, a dictionary; none of anything else.
fn entries(object: &Object) -> &Dict {
    static NO_ENTRIES: std::sync::LazyLock<Dict> = std::sync::LazyLock::new(Dict::new);
    match object {
        Object::Dictionary(dict) => dict,
        _ => &NO_ENTRIES,
    }
}

/// The entry of an owner that holds an action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Trigger {
    /// `/OpenAction` or `/A`.
    Entry(&'static str),
    /// One entry of the owner's `/AA` dictionary.
    Additional(String),
}

impl std::fmt::Display for Trigger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Trigger::Entry(k) => write!(f, "/{k}"),
            Trigger::Additional(k) => write!(f, "/AA /{k}"),
        }
    }
}

/// Every owner in the document: the catalog, each page in `page_refs`, the
/// annotations of those pages, the AcroForm field tree and the outline tree.
/// Each indirect object is visited once — a widget that is also a field is
/// one owner.
pub(crate) fn action_owners(
    catalog: &Dict,
    page_refs: &[ObjectRef],
    load: Load<'_>,
) -> Vec<ActionOwner> {
    let mut owners = vec![ActionOwner {
        site: OwnerSite::Catalog,
        kind: OwnerKind::Catalog,
        object: Arc::new(Object::Dictionary(catalog.clone())),
    }];
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let dict_of = |r: ObjectRef| load(r).filter(|object| matches!(**object, Object::Dictionary(_)));
    let push_indirect = |owners: &mut Vec<ActionOwner>, seen: &mut HashSet<ObjectRef>, r, kind| {
        if owners.len() < MAX_NODES && seen.insert(r) {
            if let Some(object) = dict_of(r) {
                owners.push(ActionOwner {
                    site: OwnerSite::Indirect(r),
                    kind,
                    object,
                });
                return true;
            }
        }
        false
    };

    for &page in page_refs {
        if !push_indirect(&mut owners, &mut seen, page, OwnerKind::Page) {
            continue;
        }
        let page_object = Arc::clone(&owners.last().expect("just pushed").object);
        let shared;
        let (annots, site) = match entries(&page_object).get("Annots") {
            Some(Object::Reference(r)) => {
                shared = load(*r);
                (shared.as_deref(), AnnotsSite::Array(*r))
            },
            direct => (direct, AnnotsSite::InPage(page)),
        };
        let Some(Object::Array(annots)) = annots else {
            continue;
        };
        for (index, annot) in annots.iter().enumerate() {
            match annot {
                Object::Reference(r) => {
                    push_indirect(&mut owners, &mut seen, *r, OwnerKind::Annotation);
                },
                Object::Dictionary(_) if owners.len() < MAX_NODES => owners.push(ActionOwner {
                    site: OwnerSite::InlineAnnotation {
                        annots: site,
                        index,
                    },
                    kind: OwnerKind::Annotation,
                    object: Arc::new(annot.clone()),
                }),
                _ => {},
            }
        }
    }

    // The field tree: /AcroForm /Fields, then each field's /Kids.
    let shared;
    let acroform = match catalog.get("AcroForm") {
        Some(Object::Reference(r)) => {
            shared = load(*r);
            shared.as_deref()
        },
        direct => direct,
    };
    let mut fields: Vec<ObjectRef> = acroform
        .and_then(|form| entries(form).get("Fields"))
        .map(|f| refs_in(f, load))
        .unwrap_or_default();
    fields.reverse();
    while let Some(r) = fields.pop() {
        let already = seen.contains(&r);
        if !already && !push_indirect(&mut owners, &mut seen, r, OwnerKind::Field) {
            continue;
        }
        // A widget already visited as an annotation may still have kids.
        let field = if already {
            dict_of(r)
        } else {
            owners.last().map(|owner| Arc::clone(&owner.object))
        };
        let kids = field
            .as_deref()
            .and_then(|field| entries(field).get("Kids"));
        if let Some(kids) = kids {
            let mut kids = refs_in(kids, load);
            kids.retain(|k| !seen.contains(k));
            kids.reverse();
            fields.extend(kids);
        }
    }

    // The outline tree: /Outlines /First, then each item's /First and /Next.
    let shared;
    let outlines = match catalog.get("Outlines") {
        Some(Object::Reference(r)) => {
            shared = load(*r);
            shared.as_deref()
        },
        direct => direct,
    };
    let mut items: Vec<ObjectRef> = outlines
        .and_then(|outlines| entries(outlines).get("First"))
        .and_then(Object::as_reference)
        .into_iter()
        .collect();
    while let Some(r) = items.pop() {
        if !push_indirect(&mut owners, &mut seen, r, OwnerKind::OutlineItem) {
            continue;
        }
        let item = owners.last().expect("just pushed").dict();
        for key in ["Next", "First"] {
            if let Some(next) = item.get(key).and_then(Object::as_reference) {
                items.push(next);
            }
        }
    }

    owners
}

/// The references in `obj`, an array or a reference to one.
fn refs_in(obj: &Object, load: Load<'_>) -> Vec<ObjectRef> {
    let refs = |obj: &Object| {
        obj.as_array()
            .map(|array| array.iter().filter_map(Object::as_reference).collect())
            .unwrap_or_default()
    };
    match obj {
        Object::Reference(r) => load(*r).as_deref().map(refs).unwrap_or_default(),
        direct => refs(direct),
    }
}

/// The owner's triggers, each with the action it holds.
pub(crate) fn triggers(owner: &Dict, load: Load<'_>) -> Vec<(Trigger, Object)> {
    let mut out = Vec::new();
    for key in ["OpenAction", "A"] {
        if let Some(action) = owner.get(key) {
            out.push((Trigger::Entry(key), action.clone()));
        }
    }
    let shared;
    let aa = match owner.get("AA") {
        Some(Object::Reference(r)) => {
            shared = load(*r);
            shared.as_deref()
        },
        direct => direct,
    };
    if let Some(Object::Dictionary(aa)) = aa {
        let mut keys: Vec<&String> = aa.keys().collect();
        keys.sort();
        for key in keys {
            out.push((Trigger::Additional(key.clone()), aa[key].clone()));
        }
    }
    out
}

/// The `/S` type of every action `action` reaches, itself and its `/Next`
/// chain; an action with a `/JS` entry also reaches `JavaScript`. An array at the top is a destination (an `/OpenAction` may be
/// one), not an action, and reaches none.
pub(crate) fn action_types(action: &Object, load: Load<'_>) -> Vec<String> {
    let mut types = Vec::new();
    if matches!(action, Object::Array(_)) {
        return types;
    }
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut stack = vec![action.clone()];
    let mut visited = 0usize;
    while let Some(node) = stack.pop() {
        visited += 1;
        if visited > MAX_NODES {
            break;
        }
        let node = match node {
            Object::Reference(r) => {
                if !seen.insert(r) {
                    continue;
                }
                match load(r) {
                    Some(object) => object,
                    None => continue,
                }
            },
            direct => Arc::new(direct),
        };
        let (Object::Dictionary(dict) | Object::Stream { dict, .. }) = &*node else {
            continue;
        };
        let s = dict.get("S").and_then(Object::as_name);
        if let Some(s) = s {
            types.push(s.to_string());
        }
        // A `/JS` script is carried by Rendition actions too (§12.6.4.13):
        // whatever its `/S`, the action runs JavaScript.
        if dict.contains_key("JS") && s != Some("JavaScript") {
            types.push("JavaScript".to_string());
        }
        match dict.get("Next") {
            Some(Object::Array(next)) => stack.extend(next.iter().rev().cloned()),
            Some(next) => stack.push(next.clone()),
            None => {},
        }
    }
    types
}

/// The triggers of `owner` whose actions reach an action of type `kind`.
pub(crate) fn triggers_reaching(owner: &Dict, kind: &str, load: Load<'_>) -> Vec<Trigger> {
    triggers(owner, load)
        .into_iter()
        .filter(|(_, action)| action_types(action, load).iter().any(|t| t == kind))
        .map(|(trigger, _)| trigger)
        .collect()
}

/// `owner` without the given triggers. An `/AA` is rewritten inline with the
/// entries gone, and dropped when none is left. A trigger is removed with its
/// whole `/Next` chain.
pub(crate) fn without_triggers(owner: &Dict, remove: &[Trigger], load: Load<'_>) -> Dict {
    let mut out = owner.clone();
    let mut aa_keys = Vec::new();
    for trigger in remove {
        match trigger {
            Trigger::Entry(key) => {
                out.remove(*key);
            },
            Trigger::Additional(key) => aa_keys.push(key.as_str()),
        }
    }
    if !aa_keys.is_empty() {
        let aa = match out.get("AA") {
            Some(Object::Dictionary(d)) => Some(d.clone()),
            Some(Object::Reference(r)) => match load(*r).as_deref() {
                Some(Object::Dictionary(d)) => Some(d.clone()),
                _ => None,
            },
            _ => None,
        };
        if let Some(mut aa) = aa {
            aa.retain(|k, _| !aa_keys.contains(&k.as_str()));
            if aa.is_empty() {
                out.remove("AA");
            } else {
                out.insert("AA".to_string(), Object::Dictionary(aa));
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "_tests/actions__tests.rs"]
mod tests;
