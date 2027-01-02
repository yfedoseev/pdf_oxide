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
use std::sync::Arc;

use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};

use super::content_use::{ContentRead, ContentUse};

type Dict = HashMap<String, Object>;

/// Scopes visited before the walk stops; a cycle cannot loop it (each
/// stream is visited once), but a file can make it large.
const MAX_SCOPES: usize = 100_000;

/// One resource dictionary, where it was found, and — when the walk was asked
/// for content — what the content streams drawn with it do.
#[derive(Debug, Clone)]
pub(crate) struct ResourceScope {
    /// e.g. "page 3", "page 3 / Form XObject Fm1", "page 3 annotation 2 appearance".
    pub location: Arc<str>,
    pub resources: SharedDict,
    pub content: Vec<Arc<ContentUse>>,
}

/// The walk's result: every resource dictionary, and every place it could not
/// read, which a check must treat as a failure rather than a pass.
#[derive(Debug, Default)]
pub(crate) struct ResourceWalk {
    pub scopes: Vec<ResourceScope>,
    unreadable: Vec<UnreadPlace>,
}

#[derive(Debug)]
struct UnreadPlace {
    place: String,
    /// The place is content, which a check of resources alone does not read.
    is_content: bool,
}

impl ResourceWalk {
    /// Every place that could not be read.
    pub(crate) fn unreadable(&self) -> impl Iterator<Item = &str> {
        self.unreadable.iter().map(|u| u.place.as_str())
    }

    /// The places that could not be read, content aside.
    pub(crate) fn unreadable_resources(&self) -> impl Iterator<Item = &str> {
        self.unreadable
            .iter()
            .filter(|u| !u.is_content)
            .map(|u| u.place.as_str())
    }

    fn resource_unread(&mut self, place: String) {
        self.unreadable.push(UnreadPlace {
            place,
            is_content: false,
        });
    }

    fn content_unread(&mut self, place: String) {
        self.unreadable.push(UnreadPlace {
            place,
            is_content: true,
        });
    }
}

/// What a page's `/Contents` names (§7.7.3.3, Table 30). Pages that name the
/// same draw the same content.
#[derive(Debug, PartialEq, Eq, Hash)]
enum Contents {
    /// A stream, or an array of them.
    Object(ObjectRef),
    /// The streams of an array written in the page itself.
    Streams(Vec<ObjectRef>),
}

impl Contents {
    /// `None` when `/Contents` is neither a reference nor an array of them.
    fn of(page: &Dict) -> Option<Self> {
        match page.get("Contents")? {
            Object::Reference(object) => Some(Self::Object(*object)),
            Object::Array(streams) => {
                let streams = streams.iter().map(Object::as_reference);
                Some(Self::Streams(streams.collect::<Option<_>>()?))
            },
            _ => None,
        }
    }
}

/// The object `obj` is or refers to, as the document holds it: not a copy,
/// except of an object written in place. `None` if it cannot be read.
pub(crate) fn resolve(doc: &PdfDocument, obj: &Object) -> Option<Arc<Object>> {
    match obj {
        Object::Reference(r) => doc.load_object_shared(*r).ok(),
        direct => Some(Arc::new(direct.clone())),
    }
}

/// A dictionary of the document, or a stream's, read where the object that
/// holds it lies.
#[derive(Debug, Clone)]
pub(crate) struct SharedDict(Arc<Object>);

impl SharedDict {
    /// `None` if `object` is neither a dictionary nor a stream.
    pub(crate) fn of(object: Arc<Object>) -> Option<Self> {
        matches!(*object, Object::Dictionary(_) | Object::Stream { .. }).then_some(Self(object))
    }
}

impl std::ops::Deref for SharedDict {
    type Target = Dict;

    fn deref(&self) -> &Dict {
        match &*self.0 {
            Object::Dictionary(dict) | Object::Stream { dict, .. } => dict,
            _ => unreachable!("SharedDict::of takes no other object"),
        }
    }
}

impl From<Dict> for SharedDict {
    fn from(dict: Dict) -> Self {
        Self(Arc::new(Object::Dictionary(dict)))
    }
}

impl Default for SharedDict {
    fn default() -> Self {
        Self::from(Dict::new())
    }
}

/// The dictionary `obj` is or refers to, a stream's own included ([`resolve`]).
pub(crate) fn resolve_dict(doc: &PdfDocument, obj: &Object) -> Option<SharedDict> {
    SharedDict::of(resolve(doc, obj)?)
}

/// Where an entry of a dictionary is kept: the number of the object it refers to, or its
/// own place in memory, which is its own while the walk holds the dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Place {
    Object(u32),
    InPlace(usize),
    Absent,
}

impl Place {
    fn of(entry: Option<&Object>) -> Self {
        match entry {
            Some(Object::Reference(r)) => Self::Object(r.id),
            Some(direct) => Self::InPlace(std::ptr::from_ref(direct) as usize),
            None => Self::Absent,
        }
    }
}

/// The lists of resources gone through so far. Pages may share a whole dictionary of
/// resources, or one list of it, and what is the same in each is looked at once. One list
/// may stand for several categories, and is then looked at for each.
#[derive(Debug, Default)]
pub(crate) struct ListsSeen(HashSet<(&'static str, [Place; 2])>);

impl ListsSeen {
    /// Whether the `category` of `resources` is a list not seen before.
    pub(crate) fn is_new(&mut self, resources: &Dict, category: &'static str) -> bool {
        let places = [Place::of(resources.get(category)), Place::Absent];
        self.0.insert((category, places))
    }

    /// The same of a list that `content` is read with.
    pub(crate) fn is_new_for(
        &mut self,
        content: &Arc<ContentUse>,
        resources: &Dict,
        category: &'static str,
    ) -> bool {
        let content = Place::InPlace(Arc::as_ptr(content) as usize);
        let places = [content, Place::of(resources.get(category))];
        self.0.insert((category, places))
    }

    /// The same of a list that is read together with that of another category.
    pub(crate) fn is_new_with(
        &mut self,
        resources: &Dict,
        category: &'static str,
        other: &str,
    ) -> bool {
        let places = [category, other].map(|name| Place::of(resources.get(name)));
        self.0.insert((category, places))
    }
}

/// What to visit: a resource dictionary with the content that draws with it —
/// a page's, a stream's (a form, appearance or tiling pattern), or a Type 3
/// font's glyph procedures.
enum Pending {
    Page {
        resources: Option<Object>,
        index: usize,
        contents: Option<Contents>,
    },
    Stream(Object),
    Type3(Object),
}

/// Walk every resource dictionary the document's pages use, and read what
/// `read` asks for of the content streams drawn with each.
pub(crate) fn walk_resources_with(doc: &PdfDocument, read: ContentRead) -> ResourceWalk {
    let mut walk = ResourceWalk::default();
    let pages = match doc.all_page_refs() {
        Ok(p) => p,
        Err(e) => {
            walk.resource_unread(format!("the page tree ({e})"));
            return walk;
        },
    };
    // Streams and Type 3 fonts already visited: a form used on every page is
    // one scope. Pages are never merged, even when they share one inherited
    // resource dictionary, because each has its own content.
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut queue: Vec<(String, Pending)> = Vec::new();
    // Pages may name one content stream: it is read once and shared.
    let mut page_content: HashMap<Contents, Arc<ContentUse>> = HashMap::new();
    // So may they name one dictionary of resources.
    let mut page_resources: HashMap<u32, SharedDict> = HashMap::new();
    let mut lists = ListsSeen::default();

    // Queued in reverse so that popping visits page 1 first.
    for (index, page_ref) in pages.iter().enumerate().rev() {
        let where_ = format!("page {}", index + 1);
        let page = match doc.load_object_shared(*page_ref) {
            Ok(page) => page,
            Err(e) => {
                walk.resource_unread(format!("{where_} ({e})"));
                continue;
            },
        };
        let Object::Dictionary(page) = &*page else {
            walk.resource_unread(format!("{where_} (not a dictionary)"));
            continue;
        };
        // Annotation appearance streams are forms with resources of their own.
        let annots = page.get("Annots").and_then(|a| resolve(doc, a));
        if let Some(annots) = annots.as_ref().and_then(|a| a.as_array()) {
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
                    let streams: Vec<Object> = match resolve(doc, entry).as_deref() {
                        Some(Object::Dictionary(states)) => states.values().cloned().collect(),
                        Some(_) => vec![entry.clone()],
                        None => {
                            walk.resource_unread(format!(
                                "{where_} annotation {} /AP /{key}",
                                i + 1
                            ));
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
        let resources = inherited(doc, page, "Resources");
        let contents = Contents::of(page);
        queue.push((
            where_,
            Pending::Page {
                resources,
                index,
                contents,
            },
        ));
    }

    while let Some((where_, pending)) = queue.pop() {
        if walk.scopes.len() >= MAX_SCOPES {
            walk.resource_unread(format!("{where_} (past {MAX_SCOPES} resource dictionaries)"));
            break;
        }
        let mut content = Vec::new();
        let resources = match pending {
            Pending::Page {
                resources,
                index,
                contents,
            } => {
                let known = contents.as_ref().and_then(|c| page_content.get(c));
                if let Some(known) = known {
                    content.push(Arc::clone(known));
                } else if read != ContentRead::Nothing {
                    match doc.cached_page_content(index) {
                        Ok(data) => {
                            let done = Arc::new(ContentUse::read(&data, read));
                            if let Some(contents) = contents {
                                page_content.insert(contents, Arc::clone(&done));
                            }
                            content.push(done);
                        },
                        Err(e) => walk.content_unread(format!("{where_} content ({e})")),
                    }
                }
                let number = resources
                    .as_ref()
                    .and_then(Object::as_reference)
                    .map(|r| r.id);
                let resources = resources.map(|r| {
                    number
                        .and_then(|number| page_resources.get(&number).cloned())
                        .or_else(|| resolve_dict(doc, &r))
                });
                match resources {
                    Some(Some(d)) => {
                        if let Some(number) = number {
                            page_resources.entry(number).or_insert_with(|| d.clone());
                        }
                        d
                    },
                    Some(None) => {
                        walk.resource_unread(format!("{where_} /Resources"));
                        SharedDict::default()
                    },
                    None => SharedDict::default(),
                }
            },
            Pending::Stream(obj) => {
                if let Object::Reference(r) = obj {
                    if !seen.insert(r) {
                        continue;
                    }
                }
                let stream = match resolve(doc, &obj) {
                    Some(stream) if matches!(*stream, Object::Stream { .. }) => stream,
                    _ => {
                        walk.resource_unread(where_);
                        continue;
                    },
                };
                if read != ContentRead::Nothing {
                    match doc.stream_data_at(&obj) {
                        Ok(data) => content.push(Arc::new(ContentUse::read(&data, read))),
                        Err(e) => walk.content_unread(format!("{where_} content ({e})")),
                    }
                }
                match stream.as_dict().and_then(|dict| dict.get("Resources")) {
                    Some(r) => resolve_dict(doc, r).unwrap_or_else(|| {
                        walk.resource_unread(format!("{where_} /Resources"));
                        SharedDict::default()
                    }),
                    None => SharedDict::default(),
                }
            },
            Pending::Type3(obj) => {
                if let Object::Reference(r) = obj {
                    if !seen.insert(r) {
                        continue;
                    }
                }
                let Some(font) = resolve_dict(doc, &obj) else {
                    walk.resource_unread(where_);
                    continue;
                };
                if read != ContentRead::Nothing {
                    let procs = font.get("CharProcs").and_then(|c| resolve_dict(doc, c));
                    let procs = procs.unwrap_or_default();
                    let mut procs: Vec<(&String, &Object)> = procs.iter().collect();
                    procs.sort_by_key(|(glyph, _)| *glyph);
                    for (glyph, proc_) in procs {
                        match doc.stream_data_at(proc_) {
                            Ok(data) => content.push(Arc::new(ContentUse::read(&data, read))),
                            _ => walk.content_unread(format!("{where_} glyph {glyph}")),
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
        let mut nested = |category: &'static str| {
            lists
                .is_new(&resources, category)
                .then(|| resources.get(category))
                .flatten()
                .and_then(|c| resolve_dict(doc, c))
                .map(|m| {
                    let mut v: Vec<(String, Object)> =
                        m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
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
                None => walk.resource_unread(format!("{where_} / XObject {name}")),
            }
        }
        for (name, font) in nested("Font") {
            match resolve_dict(doc, &font) {
                Some(d) if d.get("Subtype").and_then(Object::as_name) == Some("Type3") => {
                    queue.push((format!("{where_} / Type 3 font {name}"), Pending::Type3(font)));
                },
                Some(_) => {},
                None => walk.resource_unread(format!("{where_} / font {name}")),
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
            location: where_.into(),
            resources,
            content,
        });
    }
    walk
}

/// Walk every resource dictionary the document's pages use.
pub(crate) fn walk_resources(doc: &PdfDocument) -> ResourceWalk {
    walk_resources_with(doc, ContentRead::Nothing)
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
