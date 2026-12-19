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

use crate::object::{Object, ObjectRef};

type Dict = HashMap<String, Object>;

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
    pub dict: Dict,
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
    load: &dyn Fn(ObjectRef) -> Option<Object>,
) -> Vec<ActionOwner> {
    let mut owners = vec![ActionOwner {
        site: OwnerSite::Catalog,
        kind: OwnerKind::Catalog,
        dict: catalog.clone(),
    }];
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let dict_of = |r: ObjectRef| match load(r) {
        Some(Object::Dictionary(d)) => Some(d),
        _ => None,
    };
    let push_indirect = |owners: &mut Vec<ActionOwner>, seen: &mut HashSet<ObjectRef>, r, kind| {
        if owners.len() < MAX_NODES && seen.insert(r) {
            if let Some(dict) = dict_of(r) {
                owners.push(ActionOwner {
                    site: OwnerSite::Indirect(r),
                    kind,
                    dict,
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
        let page_dict = owners.last().expect("just pushed").dict.clone();
        let (annots, site) = match page_dict.get("Annots") {
            Some(Object::Array(a)) => (a.clone(), AnnotsSite::InPage(page)),
            Some(Object::Reference(r)) => match load(*r) {
                Some(Object::Array(a)) => (a, AnnotsSite::Array(*r)),
                _ => continue,
            },
            _ => continue,
        };
        for (index, annot) in annots.iter().enumerate() {
            match annot {
                Object::Reference(r) => {
                    push_indirect(&mut owners, &mut seen, *r, OwnerKind::Annotation);
                },
                Object::Dictionary(d) if owners.len() < MAX_NODES => owners.push(ActionOwner {
                    site: OwnerSite::InlineAnnotation {
                        annots: site,
                        index,
                    },
                    kind: OwnerKind::Annotation,
                    dict: d.clone(),
                }),
                _ => {},
            }
        }
    }

    // The field tree: /AcroForm /Fields, then each field's /Kids.
    let acroform = match catalog.get("AcroForm") {
        Some(Object::Dictionary(d)) => Some(d.clone()),
        Some(Object::Reference(r)) => dict_of(*r),
        _ => None,
    };
    let mut fields: Vec<ObjectRef> = acroform
        .as_ref()
        .and_then(|a| a.get("Fields"))
        .map(|f| refs_in(f, load))
        .unwrap_or_default();
    fields.reverse();
    while let Some(r) = fields.pop() {
        let already = seen.contains(&r);
        if !already && !push_indirect(&mut owners, &mut seen, r, OwnerKind::Field) {
            continue;
        }
        // A widget already visited as an annotation may still have kids.
        let kids = if already {
            dict_of(r).and_then(|d| d.get("Kids").cloned())
        } else {
            owners.last().and_then(|o| o.dict.get("Kids").cloned())
        };
        if let Some(kids) = kids {
            let mut kids = refs_in(&kids, load);
            kids.retain(|k| !seen.contains(k));
            kids.reverse();
            fields.extend(kids);
        }
    }

    // The outline tree: /Outlines /First, then each item's /First and /Next.
    let outlines = match catalog.get("Outlines") {
        Some(Object::Reference(r)) => dict_of(*r),
        Some(Object::Dictionary(d)) => Some(d.clone()),
        _ => None,
    };
    let mut items: Vec<ObjectRef> = outlines
        .and_then(|o| o.get("First").and_then(Object::as_reference))
        .into_iter()
        .collect();
    while let Some(r) = items.pop() {
        if !push_indirect(&mut owners, &mut seen, r, OwnerKind::OutlineItem) {
            continue;
        }
        let item = &owners.last().expect("just pushed").dict;
        for key in ["Next", "First"] {
            if let Some(next) = item.get(key).and_then(Object::as_reference) {
                items.push(next);
            }
        }
    }

    owners
}

/// The references in `obj`, an array or a reference to one.
fn refs_in(obj: &Object, load: &dyn Fn(ObjectRef) -> Option<Object>) -> Vec<ObjectRef> {
    let array = match obj {
        Object::Array(a) => a.clone(),
        Object::Reference(r) => match load(*r) {
            Some(Object::Array(a)) => a,
            _ => return Vec::new(),
        },
        _ => return Vec::new(),
    };
    array.iter().filter_map(Object::as_reference).collect()
}

/// The owner's triggers, each with the action it holds.
pub(crate) fn triggers(
    owner: &Dict,
    load: &dyn Fn(ObjectRef) -> Option<Object>,
) -> Vec<(Trigger, Object)> {
    let mut out = Vec::new();
    for key in ["OpenAction", "A"] {
        if let Some(action) = owner.get(key) {
            out.push((Trigger::Entry(key), action.clone()));
        }
    }
    let aa = match owner.get("AA") {
        Some(Object::Dictionary(d)) => Some(d.clone()),
        Some(Object::Reference(r)) => match load(*r) {
            Some(Object::Dictionary(d)) => Some(d),
            _ => None,
        },
        _ => None,
    };
    if let Some(aa) = aa {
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
pub(crate) fn action_types(
    action: &Object,
    load: &dyn Fn(ObjectRef) -> Option<Object>,
) -> Vec<String> {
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
        let dict = match node {
            Object::Dictionary(d) => d,
            Object::Stream { dict, .. } => dict,
            Object::Reference(r) => {
                if !seen.insert(r) {
                    continue;
                }
                match load(r) {
                    Some(Object::Dictionary(d)) => d,
                    Some(Object::Stream { dict, .. }) => dict,
                    _ => continue,
                }
            },
            _ => continue,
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
pub(crate) fn triggers_reaching(
    owner: &Dict,
    kind: &str,
    load: &dyn Fn(ObjectRef) -> Option<Object>,
) -> Vec<Trigger> {
    triggers(owner, load)
        .into_iter()
        .filter(|(_, action)| action_types(action, load).iter().any(|t| t == kind))
        .map(|(trigger, _)| trigger)
        .collect()
}

/// `owner` without the given triggers. An `/AA` is rewritten inline with the
/// entries gone, and dropped when none is left. A trigger is removed with its
/// whole `/Next` chain.
pub(crate) fn without_triggers(
    owner: &Dict,
    remove: &[Trigger],
    load: &dyn Fn(ObjectRef) -> Option<Object>,
) -> Dict {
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
            Some(Object::Reference(r)) => match load(*r) {
                Some(Object::Dictionary(d)) => Some(d),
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
mod tests {
    use super::*;

    fn js() -> Object {
        let mut d = Dict::new();
        d.insert("S".into(), Object::Name("JavaScript".into()));
        Object::Dictionary(d)
    }

    fn action(s: &str, next: Option<Object>) -> Object {
        let mut d = Dict::new();
        d.insert("S".into(), Object::Name(s.into()));
        if let Some(n) = next {
            d.insert("Next".into(), n);
        }
        Object::Dictionary(d)
    }

    #[test]
    fn test_action_types_follow_next_dictionaries_and_arrays() {
        let none = |_| None;
        let chain = action("GoTo", Some(Object::Array(vec![action("URI", Some(js()))])));
        assert_eq!(action_types(&chain, &none), ["GoTo", "URI", "JavaScript"]);
    }

    #[test]
    fn test_a_rendition_action_with_a_script_reaches_javascript() {
        let none = |_| None;
        let mut d = Dict::new();
        d.insert("S".into(), Object::Name("Rendition".into()));
        d.insert("JS".into(), Object::String(b"x".to_vec()));
        let types = action_types(&Object::Dictionary(d), &none);
        assert_eq!(types, ["Rendition", "JavaScript"]);
    }

    #[test]
    fn test_an_action_that_is_a_stream_is_seen() {
        let stream = |dict: Dict| Object::Stream {
            dict,
            data: Vec::new().into(),
        };
        let mut d = Dict::new();
        d.insert("S".into(), Object::Name("Rendition".into()));
        d.insert("JS".into(), Object::String(b"x".to_vec()));
        let direct = stream(d.clone());
        let none = |_| None;
        assert_eq!(action_types(&direct, &none), ["Rendition", "JavaScript"]);
        let r = ObjectRef::new(4, 0);
        let load = move |q: ObjectRef| (q == r).then(|| stream(d.clone()));
        assert_eq!(action_types(&Object::Reference(r), &load), ["Rendition", "JavaScript"]);
    }

    #[test]
    fn test_a_destination_array_is_not_an_action() {
        let none = |_| None;
        assert!(action_types(&Object::Array(vec![js()]), &none).is_empty());
    }

    /// An action whose `/Next` refers back to itself is visited once.
    #[test]
    fn test_a_next_cycle_ends() {
        let r = ObjectRef::new(7, 0);
        let load = move |q: ObjectRef| (q == r).then(|| action("GoTo", Some(Object::Reference(r))));
        assert_eq!(action_types(&Object::Reference(r), &load), ["GoTo"]);
    }

    #[test]
    fn test_removing_the_last_additional_action_drops_aa() {
        let none = |_| None;
        let mut aa = Dict::new();
        aa.insert("K".into(), js());
        let mut owner = Dict::new();
        owner.insert("AA".into(), Object::Dictionary(aa));
        owner.insert("A".into(), action("URI", None));
        let found = triggers_reaching(&owner, "JavaScript", &none);
        assert_eq!(found, [Trigger::Additional("K".into())]);
        let out = without_triggers(&owner, &found, &none);
        assert!(!out.contains_key("AA"));
        assert!(out.contains_key("A"));
    }
}
