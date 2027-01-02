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

/// What one action is and leads to.
#[derive(Default)]
pub(crate) struct Action {
    /// Its `/S`, and `JavaScript` where a `/JS` script comes with another type:
    /// Rendition actions carry one (§12.6.4.13), and whatever its `/S`, the
    /// action runs it.
    types: Vec<String>,
    /// The `/S` it states.
    pub(crate) kind: Option<String>,
    /// What a named action does, its `/N` (§12.6.4.11).
    pub(crate) name: Option<String>,
    /// Its `/Next` actions.
    next: Vec<Object>,
}

impl Action {
    fn of(action: &Object) -> Self {
        let (Object::Dictionary(dict) | Object::Stream { dict, .. }) = action else {
            return Self::default();
        };
        let name_of = |key: &str| dict.get(key).and_then(Object::as_name).map(str::to_string);
        let kind = name_of("S");
        let mut types: Vec<String> = kind.iter().cloned().collect();
        if dict.contains_key("JS") && kind.as_deref() != Some(JAVASCRIPT) {
            types.push(JAVASCRIPT.to_string());
        }
        let next = match dict.get("Next") {
            Some(Object::Array(next)) => next.clone(),
            next => next.cloned().into_iter().collect(),
        };
        let name = kind
            .as_ref()
            .filter(|kind| *kind == "Named")
            .and_then(|_| name_of("N"));
        Self {
            types,
            kind,
            name,
            next,
        }
    }
}

const JAVASCRIPT: &str = "JavaScript";

/// Reads the actions of a document's owners. Owners may share an `/AA`, its
/// entries an action, and actions what follows them: each is read once.
pub(crate) struct ActionReader<'a> {
    load: Load<'a>,
    actions: HashMap<ObjectRef, Arc<Action>>,
    runs_javascript: HashMap<ObjectRef, bool>,
    lists: HashSet<ObjectRef>,
    /// How many more actions are gone to.
    left: usize,
}

impl<'a> ActionReader<'a> {
    pub(crate) fn new(load: Load<'a>) -> Self {
        Self {
            load,
            actions: HashMap::new(),
            runs_javascript: HashMap::new(),
            lists: HashSet::new(),
            left: MAX_NODES,
        }
    }

    /// Whether there are more actions than are gone to.
    pub(crate) fn is_spent(&self) -> bool {
        self.left == 0
    }

    fn go_to_one_more(&mut self) {
        self.left -= 1;
        if self.is_spent() {
            crate::extractors::warnings::report_content_skipped(format!(
                "the document leads to more than {MAX_NODES} actions; the later ones are not \
                 read and are taken for scripts"
            ));
        }
    }

    fn action(&mut self, action: &Object) -> Arc<Action> {
        let Object::Reference(r) = action else {
            return Arc::new(Action::of(action));
        };
        let load = self.load;
        let read = || Arc::new(load(*r).map_or_else(Action::default, |object| Action::of(&object)));
        Arc::clone(self.actions.entry(*r).or_insert_with(read))
    }

    /// The triggers of `owner`, without those of an `/AA` that an owner before
    /// it has too.
    pub(crate) fn triggers(&mut self, owner: &Dict) -> Vec<(Trigger, Object)> {
        let additional = match owner.get("AA") {
            Some(Object::Reference(r)) if !self.lists.insert(*r) => false,
            _ => true,
        };
        triggers_of(owner, self.load, additional)
    }

    /// The type of every action `action` reaches, itself and its `/Next`
    /// chain, each type once.
    pub(crate) fn types(&mut self, action: &Object) -> Vec<String> {
        let mut types: Vec<String> = Vec::new();
        for reached in self.reached(action) {
            for found in &reached.types {
                if !types.contains(found) {
                    types.push(found.clone());
                }
            }
        }
        types
    }

    /// Every action `action` reaches, itself and its `/Next` chain. An array
    /// at the top is a destination (an `/OpenAction` may be one), not an
    /// action, and reaches none.
    pub(crate) fn reached(&mut self, action: &Object) -> Vec<Arc<Action>> {
        let mut reached = Vec::new();
        if matches!(action, Object::Array(_)) {
            return reached;
        }
        let mut seen: HashSet<ObjectRef> = HashSet::new();
        let mut stack = vec![action.clone()];
        while let Some(node) = stack.pop() {
            if node.as_reference().is_some_and(|r| !seen.insert(r)) {
                continue;
            }
            if self.is_spent() {
                break;
            }
            self.go_to_one_more();
            let action = self.action(&node);
            stack.extend(action.next.iter().rev().cloned());
            reached.push(action);
        }
        reached
    }

    /// Whether `action` runs JavaScript, itself or through its `/Next` chain.
    /// An action that is not gone to any more is taken for one that does.
    fn runs_javascript(&mut self, action: &Object) -> bool {
        if matches!(action, Object::Array(_)) {
            return false;
        }
        // The actions gone to, each with the one it follows.
        let mut reached: Vec<(Option<ObjectRef>, Option<usize>)> = Vec::new();
        let mut seen: HashSet<ObjectRef> = HashSet::new();
        let mut stack = vec![(action.clone(), None)];
        while let Some((node, after)) = stack.pop() {
            let number = node.as_reference();
            if number.is_some_and(|r| !seen.insert(r)) {
                continue;
            }
            let known = number.and_then(|r| self.runs_javascript.get(&r).copied());
            if known == Some(false) {
                continue;
            }
            if self.is_spent() {
                return true;
            }
            self.go_to_one_more();
            let action = self.action(&node);
            if known == Some(true) || action.types.iter().any(|t| t == JAVASCRIPT) {
                // So do those that lead here.
                self.runs_javascript.extend(number.map(|r| (r, true)));
                let mut before = after;
                while let Some((number, after)) = before.map(|at: usize| reached[at]) {
                    self.runs_javascript.extend(number.map(|r| (r, true)));
                    before = after;
                }
                return true;
            }
            let here = reached.len();
            reached.push((number, after));
            stack.extend(
                action
                    .next
                    .iter()
                    .rev()
                    .map(|next| (next.clone(), Some(here))),
            );
        }
        self.runs_javascript
            .extend(seen.into_iter().map(|r| (r, false)));
        false
    }

    /// Those of [`Self::triggers`] whose actions run JavaScript.
    pub(crate) fn javascript_triggers(&mut self, owner: &Dict) -> Vec<Trigger> {
        self.triggers(owner)
            .into_iter()
            .filter(|(_, action)| self.runs_javascript(action))
            .map(|(trigger, _)| trigger)
            .collect()
    }
}

/// The owner's triggers, each with the action it holds, those of its `/AA`
/// where `additional`.
fn triggers_of(owner: &Dict, load: Load<'_>, additional: bool) -> Vec<(Trigger, Object)> {
    let mut out = Vec::new();
    for key in ["OpenAction", "A"] {
        if let Some(action) = owner.get(key) {
            out.push((Trigger::Entry(key), action.clone()));
        }
    }
    if !additional {
        return out;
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

/// What [`remove_triggers`] took from an owner, and what it left to do.
#[derive(Default)]
pub(crate) struct Removed {
    pub(crate) actions: Vec<Object>,
    /// The object that holds the owner's `/AA`, which other owners may have as
    /// well: its entries go there, with [`remove_additional`].
    pub(crate) shared: Option<ObjectRef>,
}

/// Takes `triggers`, each with its whole `/Next` chain, out of `owner`, and an
/// `/AA` of its own that has no entry left.
pub(crate) fn remove_triggers(owner: &mut Dict, triggers: &[Trigger]) -> Removed {
    let mut removed = Removed::default();
    for trigger in triggers {
        if let Trigger::Entry(key) = trigger {
            removed.actions.extend(owner.remove(*key));
        }
    }
    if triggers.iter().any(|t| matches!(t, Trigger::Additional(_))) {
        match owner.get_mut("AA") {
            Some(Object::Reference(r)) => removed.shared = Some(*r),
            Some(Object::Dictionary(aa)) => {
                removed.actions.extend(remove_additional(aa, triggers));
                if aa.is_empty() {
                    owner.remove("AA");
                }
            },
            _ => {},
        }
    }
    removed
}

/// Takes the entries `triggers` name out of `aa`, an `/AA`.
pub(crate) fn remove_additional(aa: &mut Dict, triggers: &[Trigger]) -> Vec<Object> {
    triggers
        .iter()
        .filter_map(|trigger| match trigger {
            Trigger::Additional(key) => aa.remove(key),
            Trigger::Entry(_) => None,
        })
        .collect()
}

#[cfg(test)]
#[path = "_tests/actions__tests.rs"]
mod tests;
