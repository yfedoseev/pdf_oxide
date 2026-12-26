//! Certification signatures: the DocMDP transform (ISO 32000-1:2008 §12.8.2.2).
//!
//! A certification signature is the first signature of a document and says
//! what may change afterwards. The catalog's `/Perms` entry names it under
//! `/DocMDP` (Table 22); its signature dictionary's `/Reference` array holds
//! a signature reference dictionary (Table 253) with `/TransformMethod
//! /DocMDP`, and the transform parameters (Table 254) give the permission
//! `/P`: 1, no changes; 2, form filling and signing; 3, those and annotation.
//! A conforming reader "shall verify that any modifications that have been
//! made to the document are permitted by the transform parameters"
//! (§12.8.2.2.2).
//!
//! A revision's changes are found by comparing the revision the signature
//! covers, which is a file of its own (§7.5.6: an update only appends), with
//! the file as it stands, object by object. Each changed object is classed as
//! permitted, not permitted, or beyond what this module checks.

use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};
use std::collections::{HashMap, HashSet};

/// What a certification signature permits after it (Table 254, `/P`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DocMdpPermission {
    /// `/P 1`: no changes.
    NoChanges,
    /// `/P 2`: filling in forms, instantiating page templates, and signing.
    FormFill,
    /// `/P 3`: as `/P 2`, and creating, deleting and modifying annotations.
    FormFillAndAnnotate,
}

impl DocMdpPermission {
    /// The permission a `/P` value names; `None` outside 1 to 3.
    pub fn from_p(p: i64) -> Option<Self> {
        match p {
            1 => Some(Self::NoChanges),
            2 => Some(Self::FormFill),
            3 => Some(Self::FormFillAndAnnotate),
            _ => None,
        }
    }

    /// The `/P` value of this permission.
    pub fn p(self) -> u8 {
        match self {
            Self::NoChanges => 1,
            Self::FormFill => 2,
            Self::FormFillAndAnnotate => 3,
        }
    }
}

/// The certification signature of a document: its permission and the
/// `/ByteRange` of its signature dictionary.
pub(crate) struct Certification {
    pub permission: DocMdpPermission,
    pub byte_range: Vec<i64>,
}

/// The document's certification, from the catalog's `/Perms /DocMDP`.
/// `Ok(None)` when it has none; an error when it names one it cannot read,
/// such as a `/P` outside 1 to 3.
pub(crate) fn certification(doc: &PdfDocument) -> Result<Option<Certification>> {
    let catalog = doc.catalog()?;
    let Some(perms) = catalog.as_dict().and_then(|c| c.get("Perms")) else {
        return Ok(None);
    };
    let perms = doc.resolve_object(perms)?;
    let Some(sig) = perms.as_dict().and_then(|p| p.get("DocMDP")) else {
        return Ok(None);
    };
    let sig = doc.resolve_object(sig)?;
    let Some(sig) = sig.as_dict() else {
        return Err(Error::InvalidPdf("/Perms /DocMDP is not a signature dictionary".into()));
    };
    let Some(references) = sig.get("Reference") else {
        return Ok(None);
    };
    let references = doc.resolve_object(references)?;
    for reference in references.as_array().into_iter().flatten() {
        let reference = doc.resolve_object(reference)?;
        let Some(reference) = reference.as_dict() else {
            continue;
        };
        if reference.get("TransformMethod").and_then(Object::as_name) != Some("DocMDP") {
            continue;
        }
        // Table 254: /P defaults to 2.
        let p = match reference.get("TransformParams") {
            Some(params) => {
                let params = doc.resolve_object(params)?;
                match params.as_dict().and_then(|d| d.get("P")) {
                    Some(p) => doc.resolve_object(p)?.as_integer().unwrap_or(-1),
                    None => 2,
                }
            },
            None => 2,
        };
        let permission = DocMdpPermission::from_p(p).ok_or_else(|| {
            Error::InvalidPdf(format!("the DocMDP permission /P {p} is not 1, 2 or 3"))
        })?;
        let byte_range = match sig.get("ByteRange") {
            Some(range) => doc
                .resolve_object(range)?
                .as_array()
                .map(|a| a.iter().filter_map(Object::as_integer).collect())
                .unwrap_or_default(),
            None => Vec::new(),
        };
        return Ok(Some(Certification {
            permission,
            byte_range,
        }));
    }
    Ok(None)
}

/// What a certification signature permits in `doc`, when it carries one.
///
/// # Errors
/// An error when `/Perms /DocMDP` is present and unreadable: a `/P` outside
/// 1 to 3, or an entry that is not a signature dictionary.
pub fn certification_permission(doc: &PdfDocument) -> Result<Option<DocMdpPermission>> {
    Ok(certification(doc)?.map(|c| c.permission))
}

/// How the changes made after a certified revision stand against its
/// permission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Changes {
    /// Every change is one the permission allows.
    Permitted,
    /// A change the permission does not allow.
    NotPermitted,
    /// The changes could not be classified (the file is too large to walk
    /// within the bounds, or a structure could not be read): no verdict.
    Unchecked,
}

impl Changes {
    fn worst(self, other: Self) -> Self {
        use Changes::*;
        match (self, other) {
            (NotPermitted, _) | (_, NotPermitted) => NotPermitted,
            (Unchecked, _) | (_, Unchecked) => Unchecked,
            _ => Permitted,
        }
    }
}

/// The most objects, pages and fields a revision walk visits. A file past it
/// is not judged ([`Changes::Unchecked`]) rather than walked for as long as it
/// takes.
const MAX_OBJECTS: usize = 400_000;

/// Whether a field dictionary key is one a form fill changes.
const FILL_KEYS: &[&str] = &["V", "AP", "AS", "I"];

/// The keys a new signature field (merged with its widget) may carry. Anything
/// else, an action (`/A`, `/AA`), `/Kids`, an optional-content entry, rides
/// along with a field the permission lets in and is not judged, so it is not
/// let in. A document timestamp's field has no `/AP`.
const SIGNATURE_FIELD_KEYS: &[&str] = &[
    "Type", "Subtype", "FT", "T", "V", "Rect", "F", "P", "Parent", "MK", "DA", "Lock", "SV",
];

/// The keys of an XMP metadata stream (§14.3.2) that a saver rewrites.
const METADATA_KEYS: &[&str] = &["Type", "Subtype", "Length", "Filter"];

/// Whether `dict` has only the keys of a signature field, and an appearance
/// when `allow_appearance` (a visible signature has one, a timestamp none).
fn has_only_signature_field_keys(dict: &HashMap<String, Object>, allow_appearance: bool) -> bool {
    dict.keys()
        .all(|k| SIGNATURE_FIELD_KEYS.contains(&k.as_str()) || (allow_appearance && k == "AP"))
}

/// Whether `object` is a stream with only the keys of XMP metadata.
fn is_plain_metadata_stream(object: &Object) -> bool {
    match object {
        Object::Stream { dict, .. } => dict.keys().all(|k| METADATA_KEYS.contains(&k.as_str())),
        _ => false,
    }
}

/// The places a revision's objects take their roles from. A role is given by
/// where an object is *referred to* (the interactive form's `/Fields` tree, a
/// page's `/Annots`), never by keys the object declares of itself: any
/// dictionary can carry `/FT`, `/Subtype` or `/Parent`.
struct Structure {
    root: Option<ObjectRef>,
    /// The interactive form when it is an indirect object.
    form: Option<u32>,
    /// `/Type /Pages` nodes.
    page_nodes: HashSet<u32>,
    pages: HashSet<u32>,
    fields: HashSet<u32>,
    /// Fields of type `Sig`, the field's own `/FT` or the inherited one.
    signature_fields: HashSet<u32>,
    /// Indirect arrays that are a `/Fields` or `/Kids` list.
    field_arrays: HashSet<u32>,
    annotations: HashSet<u32>,
    /// Indirect arrays that are a page's `/Annots`.
    annotation_arrays: HashSet<u32>,
    dss_containers: HashSet<u32>,
    /// The catalog's `/Metadata` stream.
    metadata: Option<u32>,
}

impl Structure {
    /// The structure of `doc`, `None` when it is larger than the bounds.
    fn of(doc: &PdfDocument) -> Option<Self> {
        let catalog = doc.catalog().ok()?;
        let catalog = catalog.as_dict()?;
        let trailer = doc.trailer().as_dict()?;
        let mut s = Self {
            root: trailer.get("Root").and_then(Object::as_reference),
            form: catalog
                .get("AcroForm")
                .and_then(Object::as_reference)
                .map(|r| r.id),
            page_nodes: HashSet::new(),
            pages: HashSet::new(),
            fields: HashSet::new(),
            signature_fields: HashSet::new(),
            field_arrays: HashSet::new(),
            annotations: HashSet::new(),
            annotation_arrays: HashSet::new(),
            dss_containers: HashSet::new(),
            metadata: catalog
                .get("Metadata")
                .and_then(Object::as_reference)
                .map(|r| r.id),
        };
        s.walk_pages(doc, catalog.get("Pages"))?;
        s.walk_fields(doc, catalog.get("AcroForm"))?;
        s.walk_dss(doc, catalog.get("DSS"))?;
        // A store object that is also a page or a field is that, not a store.
        let others: Vec<u32> = s
            .pages
            .iter()
            .chain(&s.page_nodes)
            .chain(&s.fields)
            .chain(&s.annotations)
            .copied()
            .collect();
        for id in others {
            s.dss_containers.remove(&id);
        }
        Some(s)
    }

    fn walk_pages(&mut self, doc: &PdfDocument, pages: Option<&Object>) -> Option<()> {
        let mut pending: Vec<Object> = pages.cloned().into_iter().collect();
        let mut seen: HashSet<u32> = HashSet::new();
        while let Some(entry) = pending.pop() {
            let Some(reference) = entry.as_reference() else {
                continue;
            };
            if !seen.insert(reference.id) {
                continue;
            }
            if seen.len() > MAX_OBJECTS {
                return None;
            }
            let node = doc.load_object(reference).ok()?;
            let Some(dict) = node.as_dict() else {
                continue;
            };
            if dict.get("Type").and_then(Object::as_name) == Some("Pages")
                || dict.contains_key("Kids")
            {
                self.page_nodes.insert(reference.id);
                let kids = dict.get("Kids").map(|k| doc.resolve_object(k)).transpose();
                if let Ok(Some(Object::Array(kids))) = kids {
                    pending.extend(kids);
                }
                continue;
            }
            self.pages.insert(reference.id);
            let Some(annots) = dict.get("Annots") else {
                continue;
            };
            if let Some(array) = annots.as_reference() {
                self.annotation_arrays.insert(array.id);
            }
            if let Ok(Object::Array(list)) = doc.resolve_object(annots) {
                for annot in list.iter().filter_map(Object::as_reference) {
                    self.annotations.insert(annot.id);
                }
                if self.annotations.len() > MAX_OBJECTS {
                    return None;
                }
            }
        }
        Some(())
    }

    fn walk_fields(&mut self, doc: &PdfDocument, form: Option<&Object>) -> Option<()> {
        let Some(form) = form else {
            return Some(());
        };
        let form = doc.resolve_object(form).ok()?;
        let Some(fields) = form.as_dict().and_then(|f| f.get("Fields")) else {
            return Some(());
        };
        if let Some(array) = fields.as_reference() {
            self.field_arrays.insert(array.id);
        }
        let Object::Array(list) = doc.resolve_object(fields).ok()? else {
            return Some(());
        };
        // (field, the field type in force above it)
        let mut pending: Vec<(Object, Option<String>)> =
            list.into_iter().map(|f| (f, None)).collect();
        while let Some((entry, inherited)) = pending.pop() {
            let Some(reference) = entry.as_reference() else {
                continue;
            };
            if !self.fields.insert(reference.id) {
                continue;
            }
            if self.fields.len() > MAX_OBJECTS {
                return None;
            }
            let field = doc.load_object(reference).ok()?;
            let Some(dict) = field.as_dict() else {
                continue;
            };
            let field_type = match dict.get("FT").and_then(Object::as_name) {
                Some(t) => Some(t.to_string()),
                None => inherited,
            };
            if field_type.as_deref() == Some("Sig") {
                self.signature_fields.insert(reference.id);
            }
            if let Some(kids) = dict.get("Kids") {
                if let Some(array) = kids.as_reference() {
                    self.field_arrays.insert(array.id);
                }
                if let Ok(Object::Array(kids)) = doc.resolve_object(kids) {
                    pending.extend(kids.into_iter().map(|k| (k, field_type.clone())));
                }
            }
        }
        Some(())
    }

    /// The dictionaries and arrays the catalog's `/DSS` holds: the store and
    /// its lists, which a long-term-validation update extends. Streams (the
    /// certificates themselves) are not among them.
    fn walk_dss(&mut self, doc: &PdfDocument, dss: Option<&Object>) -> Option<()> {
        let mut pending: Vec<Object> = dss.cloned().into_iter().collect();
        while let Some(object) = pending.pop() {
            let mut refs = Vec::new();
            references_in(&object, &mut refs, 0);
            for r in refs {
                if self.dss_containers.contains(&r.id) {
                    continue;
                }
                let loaded = doc.load_object(r).ok()?;
                if matches!(loaded, Object::Stream { .. }) {
                    continue;
                }
                self.dss_containers.insert(r.id);
                if self.dss_containers.len() > MAX_OBJECTS {
                    return None;
                }
                pending.push(loaded);
            }
        }
        Some(())
    }
}

/// Every reference inside `object`, to a bounded depth.
fn references_in(object: &Object, out: &mut Vec<ObjectRef>, depth: usize) {
    if depth > 16 {
        return;
    }
    match object {
        Object::Reference(r) => out.push(*r),
        Object::Array(items) => items.iter().for_each(|o| references_in(o, out, depth + 1)),
        Object::Dictionary(d) => d.values().for_each(|o| references_in(o, out, depth + 1)),
        Object::Stream { dict, .. } => {
            dict.values().for_each(|o| references_in(o, out, depth + 1));
        },
        _ => {},
    }
}

/// The objects absent from the certified revision that `roots` lead to,
/// walking through new objects only: a reference to an object the certified
/// revision already held ends the walk, so that object is never made
/// editable by being pointed at.
fn new_objects_reached(
    doc: &PdfDocument,
    existed: &HashSet<u32>,
    roots: Vec<Object>,
) -> Option<HashSet<u32>> {
    let mut found: HashSet<u32> = HashSet::new();
    let mut pending: Vec<Object> = roots;
    while let Some(object) = pending.pop() {
        let mut refs = Vec::new();
        references_in(&object, &mut refs, 0);
        for r in refs {
            if existed.contains(&r.id) || !found.insert(r.id) {
                continue;
            }
            if found.len() > MAX_OBJECTS {
                return None;
            }
            if let Ok(loaded) = doc.load_object(r) {
                pending.push(loaded);
            }
        }
    }
    Some(found)
}

/// The objects reachable from the catalog, `None` past the bounds.
fn reachable(doc: &PdfDocument) -> Option<HashSet<u32>> {
    let root = doc.trailer().as_dict()?.get("Root")?.clone();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut pending = vec![root];
    while let Some(object) = pending.pop() {
        let mut refs = Vec::new();
        references_in(&object, &mut refs, 0);
        for r in refs {
            if !seen.insert(r.id) {
                continue;
            }
            if seen.len() > MAX_OBJECTS {
                return None;
            }
            if let Ok(loaded) = doc.load_object(r) {
                pending.push(loaded);
            }
        }
    }
    Some(seen)
}

/// What the changes after the certified revision are judged with.
struct Judge<'a> {
    doc: &'a PdfDocument,
    before: Structure,
    after: Structure,
    permission: DocMdpPermission,
    /// Objects the certified revision held.
    existed: HashSet<u32>,
    /// Appearance objects only a form field's `/AP` refers to, in the signed
    /// revision: the field's indirect `/AP` dictionaries and their streams.
    field_appearances: HashSet<u32>,
    /// The same for annotations that are not form fields.
    annotation_appearances: HashSet<u32>,
    /// [`Self::pages_of_widgets`], found when it is first asked for.
    widget_pages: std::cell::OnceCell<Option<HashMap<u32, Vec<usize>>>>,
    /// [`Self::drawn_on`] of the pages asked about.
    drawn_on_pages: std::cell::RefCell<HashMap<usize, Option<Vec<(Option<u32>, Drawn)>>>>,
}

/// Where something a page shows is.
enum Drawn {
    At(crate::geometry::Rect),
    /// A filled rectangle: under all of a box, it is the ground the box is on.
    Ground(crate::geometry::Rect),
    Anywhere,
}

impl Drawn {
    fn is_over(&self, rect: &crate::geometry::Rect) -> bool {
        match self {
            Self::At(there) => there.intersects(rect),
            Self::Ground(there) => {
                there.intersects(rect)
                    && !(there.x <= rect.x
                        && there.y <= rect.y
                        && there.right() >= rect.right()
                        && there.y + there.height >= rect.y + rect.height)
            },
            Self::Anywhere => true,
        }
    }
}

impl Judge<'_> {
    fn signing_allowed(&self) -> bool {
        self.permission != DocMdpPermission::NoChanges
    }

    fn annotating_allowed(&self) -> bool {
        self.permission == DocMdpPermission::FormFillAndAnnotate
    }

    /// A signature field that holds a document timestamp: the one signature
    /// a certification at any level lets follow it (long-term validation).
    /// Written by readers as a zero-size, appearance-less widget.
    fn is_timestamp_field(&self, id: u32) -> bool {
        if !self.after.signature_fields.contains(&id) {
            return false;
        }
        let Ok(field) = self.doc.load_object(ObjectRef::new(id, 0)) else {
            return false;
        };
        let Some(dict) = field.as_dict() else {
            return false;
        };
        if !has_only_signature_field_keys(dict, false) {
            return false;
        }
        let zero_size = match dict
            .get("Rect")
            .and_then(|r| self.doc.resolve_object(r).ok())
        {
            Some(Object::Array(rect)) if rect.len() == 4 => {
                let n = |o: &Object| o.as_integer().map(|v| v as f64).or_else(|| o.as_real());
                match (n(&rect[0]), n(&rect[1]), n(&rect[2]), n(&rect[3])) {
                    (Some(a), Some(b), Some(c), Some(d)) => a == c && b == d,
                    _ => false,
                }
            },
            None => true,
            _ => false,
        };
        let Some(value) = dict.get("V").and_then(|v| self.doc.resolve_object(v).ok()) else {
            return false;
        };
        // Verification routes a signature by its /SubFilter, so a timestamp
        // is one by that and by its type, never by either alone.
        let is_stamp = value.as_dict().is_some_and(|v| {
            v.get("SubFilter").and_then(Object::as_name) == Some("ETSI.RFC3161")
                && v.get("Type").and_then(Object::as_name) == Some("DocTimeStamp")
        });
        zero_size && is_stamp
    }

    /// A new signature field with the keys of one and nothing riding along.
    fn is_plain_signature_field(&self, id: u32) -> bool {
        if !self.after.signature_fields.contains(&id) {
            return false;
        }
        self.doc
            .load_object(ObjectRef::new(id, 0))
            .ok()
            .and_then(|f| f.as_dict().map(|d| has_only_signature_field_keys(d, true)))
            .unwrap_or(false)
    }

    /// What a new signature field's own drawing does to the page. Signing is
    /// allowed and the field may be visible, but its appearance is painted
    /// over the page: over text, an image or a drawing that was there, it can
    /// change what the certified page says, which nothing here can judge.
    /// Rules and boxes, which a signature line is made of, do not count.
    ///
    /// So a signature added on a scanned page, which is one image, is never
    /// called permitted: only one put in a field the certified file has is.
    fn new_signature_appearance(&self, id: u32) -> Changes {
        let Some(rect) = self
            .doc
            .load_object(ObjectRef::new(id, 0))
            .ok()
            .and_then(|f| f.as_dict().map(|d| self.visible_rect(d)))
        else {
            return Changes::Unchecked;
        };
        let rect = match rect {
            Ok(Some(rect)) => rect,
            Ok(None) => return Changes::Permitted,
            Err(()) => return Changes::Unchecked,
        };
        let Some(listed) = self.widget_pages.get_or_init(|| self.pages_of_widgets()) else {
            return Changes::Unchecked;
        };
        let covers = |&index: &usize| {
            let mut pages = self.drawn_on_pages.borrow_mut();
            let drawn = pages.entry(index).or_insert_with(|| self.drawn_on(index));
            drawn.as_ref().is_none_or(|drawn| {
                drawn
                    .iter()
                    .any(|(owner, there)| *owner != Some(id) && there.is_over(&rect))
            })
        };
        if listed.get(&id).into_iter().flatten().any(covers) {
            Changes::Unchecked
        } else {
            Changes::Permitted
        }
    }

    /// The pages whose `/Annots` list each annotation that is an object;
    /// `None` when there are too many or one cannot be read.
    fn pages_of_widgets(&self) -> Option<HashMap<u32, Vec<usize>>> {
        const MAX_PAGES_SEARCHED: usize = 10_000;
        let pages = self
            .doc
            .page_count()
            .ok()
            .filter(|&n| n <= MAX_PAGES_SEARCHED)?;
        let mut listed: HashMap<u32, Vec<usize>> = HashMap::new();
        for index in 0..pages {
            for annot in self.annotations_on(index)? {
                if let Some(r) = annot.as_reference() {
                    listed.entry(r.id).or_default().push(index);
                }
            }
        }
        Some(listed)
    }

    /// The entries of page `index`'s `/Annots`; `None` for a page that
    /// cannot be read.
    fn annotations_on(&self, index: usize) -> Option<Vec<Object>> {
        let page = self.doc.get_page(index).ok()?;
        Some(
            self.list_of(page.as_dict()?.get("Annots"))
                .unwrap_or_default(),
        )
    }

    /// A widget's `/Rect` when it shows anything: `None` for one of no area
    /// or no appearance, an error for one that cannot be read.
    fn visible_rect(
        &self,
        widget: &HashMap<String, Object>,
    ) -> std::result::Result<Option<crate::geometry::Rect>, ()> {
        // A field's value is shown without an appearance too: a reader makes
        // one (`/NeedAppearances`, Table 218).
        let value = widget.get("V").cloned().or_else(|| {
            let field = self.doc.resolve_object(widget.get("Parent")?).ok()?;
            field.as_dict()?.get("V").cloned()
        });
        let shows_value = value.is_some_and(|v| match self.doc.resolve_object(&v) {
            Ok(Object::Null) => false,
            // A signature without an appearance is an invisible one.
            Ok(Object::Dictionary(_)) => false,
            _ => true,
        });
        if !widget.contains_key("AP") && !shows_value {
            return Ok(None);
        }
        let Some(rect) = widget.get("Rect") else {
            return Ok(None);
        };
        let rect = self.doc.resolve_object(rect).map_err(|_| ())?;
        let n = |o: &Object| o.as_integer().map(|v| v as f64).or_else(|| o.as_real());
        let corners: Vec<f32> = rect
            .as_array()
            .ok_or(())?
            .iter()
            .filter_map(n)
            .map(|v| v as f32)
            .collect();
        let [a, b, c, d] = corners[..] else {
            return Err(());
        };
        Ok((a != c && b != d).then(|| crate::geometry::Rect::from_points(a, b, c, d)))
    }

    /// What page `index` shows: its text, images, drawings and annotations,
    /// each of the last with its object number. `None` for a page that cannot
    /// be read.
    fn drawn_on(&self, index: usize) -> Option<Vec<(Option<u32>, Drawn)>> {
        use crate::elements::PathOperation;
        let chars = self.doc.extract_chars(index).ok()?;
        let images = self.doc.page_image_handles(index).ok()?;
        let paths = self.doc.extract_paths(index).ok()?;
        let straight = |p: &crate::elements::PathContent| {
            let mut at: Option<(f32, f32)> = None;
            p.operations.iter().all(|op| match *op {
                PathOperation::MoveTo(x, y) => {
                    at = Some((x, y));
                    true
                },
                PathOperation::LineTo(x, y) => {
                    let level = at.is_some_and(|(px, py)| px == x || py == y);
                    at = Some((x, y));
                    level
                },
                PathOperation::Rectangle(..) | PathOperation::ClosePath => true,
                _ => false,
            })
        };
        // On a page turned upside down the characters are given where the
        // reader sees them, or where the page has them: both are taken.
        let turned = self
            .doc
            .get_page_rotation(index)
            .unwrap_or(0)
            .rem_euclid(360)
            == 180;
        let media = self.doc.get_page_media_box(index).ok();
        let mirrored = |b: &crate::geometry::Rect| {
            let (x0, y0, x1, y1) = media.filter(|_| turned)?;
            Some(crate::geometry::Rect::new(
                x0 + x1 - b.x - b.width,
                y0 + y1 - b.y - b.height,
                b.width,
                b.height,
            ))
        };
        let mut drawn = Vec::new();
        for c in chars.iter().filter(|c| !c.char.is_whitespace()) {
            // The top of a slanted letter stands beside its box.
            let marks = if turned {
                c.marks_either_way()
            } else {
                c.marks()
            };
            drawn.push((None, Drawn::At(marks)));
            drawn.extend(mirrored(&marks).map(|b| (None, Drawn::At(b))));
        }
        drawn.extend(images.iter().map(|i| (None, Drawn::At(i.bbox))));
        for p in &paths {
            // A rule, filled as a thin bar or stroked, and a frame.
            let rule = p.fill_color.is_none() || p.bbox.height.abs() <= 2.0;
            drawn.push((
                None,
                match straight(p) {
                    true if rule => continue,
                    // A bar of a chart or of a code, or the ground of a box.
                    true => Drawn::Ground(p.bbox),
                    false => Drawn::At(p.bbox),
                },
            ));
        }
        for annot in self.annotations_on(index)? {
            let dict = self.doc.resolve_object(&annot).ok();
            let Some(d) = dict.as_ref().and_then(|a| a.as_dict()) else {
                continue;
            };
            let shown = match self.visible_rect(d) {
                Ok(Some(rect)) => Drawn::At(rect),
                Ok(None) => continue,
                Err(()) => Drawn::Anywhere,
            };
            drawn.push((annot.as_reference().map(|r| r.id), shown));
        }
        Some(drawn)
    }

    /// Whether the new field `id` may join the form.
    fn new_field_permitted(&self, id: u32) -> Changes {
        if self.is_timestamp_field(id) {
            Changes::Permitted
        } else if self.signing_allowed() && self.is_plain_signature_field(id) {
            self.new_signature_appearance(id)
        } else {
            Changes::NotPermitted
        }
    }

    /// A `/Fields`, `/Kids` or `/Annots` list that changed.
    fn list_change(&self, old: &[Object], new: &[Object], fields: bool) -> Changes {
        let id_of = |o: &Object| o.as_reference().map(|r| (r.id, r.gen));
        let old_ids: HashSet<(u32, u16)> = old.iter().filter_map(id_of).collect();
        let new_ids: HashSet<(u32, u16)> = new.iter().filter_map(id_of).collect();
        if old.iter().chain(new).any(|o| o.as_reference().is_none()) {
            // Entries that are not references cannot be told apart cheaply.
            return if old == new {
                Changes::Permitted
            } else {
                Changes::Unchecked
            };
        }
        let mut result = Changes::Permitted;
        // Removing an entry deletes a field or an annotation.
        // A form field's widget is a field, not an annotation, whatever list
        // it leaves.
        for entry in old_ids.iter().filter(|e| !new_ids.contains(e)) {
            result = result.worst(
                if !fields && self.annotating_allowed() && !self.before.fields.contains(&entry.0) {
                    Changes::Permitted
                } else {
                    Changes::NotPermitted
                },
            );
        }
        for (id, _) in new_ids.iter().filter(|e| !old_ids.contains(e)) {
            let added = if fields {
                self.new_field_permitted(*id)
            } else if self.is_timestamp_field(*id) || self.annotating_allowed() {
                Changes::Permitted
            } else if self.before.annotations.contains(id) {
                // An annotation is on one page only (§12.5.2): one the
                // certified file shows elsewhere is not shown here as well.
                Changes::NotPermitted
            } else if self.signing_allowed() && self.is_plain_signature_field(*id) {
                self.new_signature_appearance(*id)
            } else {
                Changes::NotPermitted
            };
            result = result.worst(added);
        }
        // The same entries in another order change the stacking of annotations.
        if old_ids == new_ids && old != new && !self.annotating_allowed() {
            result = result.worst(Changes::NotPermitted);
        }
        result
    }

    fn list_of(&self, object: Option<&Object>) -> Option<Vec<Object>> {
        match self.doc.resolve_object(object?).ok()? {
            Object::Array(a) => Some(a),
            _ => None,
        }
    }

    /// The interactive form's entries, directly or by reference.
    fn form_change(&self, old: &HashMap<String, Object>, new: &HashMap<String, Object>) -> Changes {
        differing_keys(old, new)
            .iter()
            .fold(Changes::Permitted, |acc, key| {
                acc.worst(match key.as_str() {
                    "SigFlags" => Changes::Permitted,
                    // What a filler sets on the form: how to draw what it
                    // filled. XFA (the form's own data model) is not among
                    // them: it can change what the fields mean.
                    "NeedAppearances" | "DA" | "DR" | "Q" if self.signing_allowed() => {
                        Changes::Permitted
                    },
                    "Fields" => {
                        match (self.list_of(old.get("Fields")), self.list_of(new.get("Fields"))) {
                            (Some(o), Some(n)) => self.list_change(&o, &n, true),
                            _ => Changes::Unchecked,
                        }
                    },
                    _ => Changes::NotPermitted,
                })
            })
    }

    /// One object that was in the certified revision and is not as it was.
    fn existing_change(&self, id: u32, old: &Object, new: &Object) -> Changes {
        let (Some(old_dict), Some(new_dict)) = (old.as_dict(), new.as_dict()) else {
            // An array: a list the structure names, or nothing permitted.
            if let (Object::Array(o), Object::Array(n)) = (old, new) {
                if self.before.dss_containers.contains(&id) {
                    // An indirect /Certs, /OCSPs or /CRLs list grows with each
                    // long-term update.
                    return Changes::Permitted;
                }
                if self.before.field_arrays.contains(&id) {
                    return self.list_change(o, n, true);
                }
                if self.before.annotation_arrays.contains(&id) {
                    return self.list_change(o, n, false);
                }
            }
            return Changes::NotPermitted;
        };
        let differing = differing_keys(old_dict, new_dict);
        if self.before.root.is_some_and(|r| r.id == id) {
            return differing.iter().fold(Changes::Permitted, |acc, key| {
                acc.worst(match key.as_str() {
                    // The validation information of long-term validation; the
                    // new objects it holds are judged on their own.
                    "DSS" | "Extensions" => Changes::Permitted,
                    // Savers rewrite the XMP packet; the stream is judged on
                    // its own.
                    "Metadata" if self.signing_allowed() => Changes::Permitted,
                    "AcroForm" => match (
                        old_dict.get("AcroForm").and_then(Object::as_dict),
                        new_dict.get("AcroForm").and_then(Object::as_dict),
                    ) {
                        (Some(o), Some(n)) => self.form_change(o, n),
                        _ => Changes::NotPermitted,
                    },
                    _ => Changes::NotPermitted,
                })
            });
        }
        if self.before.form == Some(id) {
            return self.form_change(old_dict, new_dict);
        }
        if self.before.page_nodes.contains(&id) {
            return Changes::NotPermitted;
        }
        if self.before.pages.contains(&id) {
            if differing.iter().any(|k| k != "Annots") {
                return Changes::NotPermitted;
            }
            return match (
                self.list_of(old_dict.get("Annots")),
                self.list_of(new_dict.get("Annots")),
            ) {
                (o, Some(n)) => self.list_change(&o.unwrap_or_default(), &n, false),
                _ => Changes::Unchecked,
            };
        }
        if self.before.fields.contains(&id) {
            if !self.signing_allowed() {
                return Changes::NotPermitted;
            }
            // Applying a signature with a lock sets ReadOnly on the fields it
            // locks: the one flag a field may gain.
            let gains_read_only = |old: Option<&Object>, new: Option<&Object>| {
                let old = old.and_then(Object::as_integer).unwrap_or(0);
                new.and_then(Object::as_integer) == Some(old | 1)
            };
            if differing.iter().any(|k| {
                !FILL_KEYS.contains(&k.as_str())
                    && !(k == "Ff" && gains_read_only(old_dict.get("Ff"), new_dict.get("Ff")))
            }) {
                return Changes::NotPermitted;
            }
            // A signed field stays as it was signed.
            if self.before.signature_fields.contains(&id)
                && old_dict
                    .get("V")
                    .is_some_and(|v| !matches!(v, Object::Null))
            {
                return Changes::NotPermitted;
            }
            return Changes::Permitted;
        }
        if self.before.annotations.contains(&id) {
            return if self.annotating_allowed() {
                Changes::Permitted
            } else {
                Changes::NotPermitted
            };
        }
        if self.before.dss_containers.contains(&id) {
            // The validation store grows with each long-term update.
            return Changes::Permitted;
        }
        // An appearance a field alone refers to is rewritten in place by a
        // filler; one the page or anything else also refers to is not, since
        // editing it edits them too.
        if self.signing_allowed() && self.field_appearances.contains(&id) {
            return Changes::Permitted;
        }
        if self.annotating_allowed() && self.annotation_appearances.contains(&id) {
            return Changes::Permitted;
        }
        if self.before.metadata == Some(id)
            && self.signing_allowed()
            && is_plain_metadata_stream(new)
        {
            return Changes::Permitted;
        }
        // The information dictionary is not changed after a certification (a
        // new one is no more welcome than a changed one).
        Changes::NotPermitted
    }
}

fn differing_keys(old: &HashMap<String, Object>, new: &HashMap<String, Object>) -> Vec<String> {
    let mut keys: Vec<String> = old
        .keys()
        .chain(new.keys())
        .filter(|k| old.get(*k) != new.get(*k))
        .cloned()
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

/// Whether the changes made to `doc` after the certified revision `previous`
/// (a parse of the file up to the end of the certification signature's byte
/// range) stay within `permission` (§12.8.2.2.2).
///
/// Roles come from where the certified revision refers to an object, and the
/// objects of the update that are new take theirs from where the update refers
/// to them. `NoChanges` allows what extends a certified document without
/// changing it: a document timestamp and the validation information that goes
/// with it, new objects of the `/DSS` only. `FormFill` also allows signing and
/// filling in a field (its value and appearance). The third level also allows
/// annotations. A page, a font, a content stream, a resource, an XObject or the
/// catalog is not changed at any level, whatever keys it carries; an update
/// that swaps the trailer's `/Root` is a different document.
pub(crate) fn changes_after(
    doc: &PdfDocument,
    previous: &PdfDocument,
    permission: DocMdpPermission,
) -> Changes {
    judge(doc, previous, permission).unwrap_or(Changes::Unchecked)
}

/// What the cross-reference table of a revision says about an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// No entry.
    Absent,
    /// A free entry: the object is deleted.
    Free,
    /// An in-use entry whose object is where the entry says it is.
    InUse,
    /// An entry whose object is not where it says (a reader recovers such an
    /// object by scanning the file, and may read another copy of it).
    Unreliable,
}

/// Whether `bytes`, read from an object's offset, open object `id` (`id gen obj`).
fn header_opens(bytes: &[u8], id: u32) -> bool {
    let mut parts = bytes
        .split(|b| b.is_ascii_whitespace())
        .filter(|p| !p.is_empty());
    let number = |p: Option<&[u8]>| -> Option<u64> { std::str::from_utf8(p?).ok()?.parse().ok() };
    number(parts.next()) == Some(u64::from(id))
        && number(parts.next()).is_some()
        && parts.next().is_some_and(|p| p.starts_with(b"obj"))
}

/// Whether the document's bytes at `offset` open object `id`, reading only
/// as far as the header's three words need: a window, widened while it
/// ends before the third word does. Past the end of the document, or
/// unreadable, they do not.
fn header_opens_at(doc: &PdfDocument, offset: u64, id: u32) -> bool {
    let mut window = 256usize;
    loop {
        let Ok(bytes) = doc.read_source_range(offset, window) else {
            return false;
        };
        let at_end = bytes.len() < window;
        // `header_opens` reads three words; a word the window ends in may
        // be cut short, the words before it are whole.
        let words = bytes
            .split(|b| b.is_ascii_whitespace())
            .filter(|p| !p.is_empty())
            .count();
        let cut = bytes.last().is_some_and(|b| !b.is_ascii_whitespace());
        let whole_words = words - usize::from(cut && words > 0);
        // The third word is read only as far as `obj`: two whole words and
        // three bytes of the third settle it.
        let third_long_enough = whole_words == 2
            && cut
            && bytes
                .split(|b| b.is_ascii_whitespace())
                .filter(|p| !p.is_empty())
                .nth(2)
                .is_some_and(|w| w.len() >= 3);
        // A first or second word that is not a number however it goes on —
        // a byte other than a digit, past a leading sign — settles it too:
        // binary data with no white space is not read to its end.
        let not_a_number = |w: &[u8]| {
            w.iter()
                .enumerate()
                .any(|(i, b)| !b.is_ascii_digit() && !(i == 0 && *b == b'+'))
        };
        let settled_false = bytes
            .split(|b| b.is_ascii_whitespace())
            .filter(|p| !p.is_empty())
            .take(2)
            .any(not_a_number);
        if at_end || whole_words >= 3 || third_long_enough || settled_false {
            return header_opens(&bytes, id);
        }
        window = window.saturating_mul(4);
    }
}

fn slot_of(doc: &PdfDocument, id: u32) -> Slot {
    use crate::xref::XRefEntryType;
    match doc.xref_table().get(id) {
        None => Slot::Absent,
        Some(entry) if !entry.in_use => Slot::Free,
        Some(entry) => match entry.entry_type {
            XRefEntryType::Compressed => Slot::InUse,
            _ if header_opens_at(doc, entry.offset, id) => Slot::InUse,
            _ => Slot::Unreliable,
        },
    }
}

/// Whether a revision was read by rebuilding its cross-reference table.
fn xref_was_rebuilt(doc: &PdfDocument) -> bool {
    doc.structured_warnings()
        .iter()
        .any(|w| w.category == crate::extractors::warnings::WarningCategory::XrefRecovery)
}

/// The object numbers `object` refers to that are streams or dictionaries
/// reached through `/AP` of a field or annotation: the appearance dictionary
/// and what it refers to, recording a stream without walking into it.
fn appearance_ids(doc: &PdfDocument, owner: &Object, counts: &mut HashMap<u32, u32>) {
    let Some(ap) = owner.as_dict().and_then(|d| d.get("AP")) else {
        return;
    };
    let mut pending = vec![ap.clone()];
    let mut budget = 10_000usize;
    while let Some(object) = pending.pop() {
        match object {
            Object::Reference(r) => {
                *counts.entry(r.id).or_insert(0) += 1;
                budget = budget.saturating_sub(1);
                if budget == 0 {
                    return;
                }
                if let Ok(loaded) = doc.load_object(r) {
                    if !matches!(loaded, Object::Stream { .. }) {
                        pending.push(loaded);
                    }
                }
            },
            Object::Dictionary(d) => pending.extend(d.into_values()),
            Object::Array(items) => pending.extend(items),
            _ => {},
        }
    }
}

fn judge(
    doc: &PdfDocument,
    previous: &PdfDocument,
    permission: DocMdpPermission,
) -> Option<Changes> {
    // A revision read by rebuilding its table is read from whatever copy of
    // an object a scan finds first: nothing it says can be held to.
    if xref_was_rebuilt(doc) || xref_was_rebuilt(previous) {
        return None;
    }
    let before = Structure::of(previous)?;
    let after = Structure::of(doc)?;
    if before.root != after.root {
        return Some(Changes::NotPermitted);
    }
    // The information dictionary is not changed, added or swapped.
    let trailer_info = |d: &PdfDocument| {
        d.trailer()
            .as_dict()
            .and_then(|t| t.get("Info"))
            .and_then(Object::as_reference)
    };
    if trailer_info(doc) != trailer_info(previous) {
        return Some(Changes::NotPermitted);
    }
    let mut ids: Vec<u32> = doc
        .xref_table()
        .all_object_numbers()
        .chain(previous.xref_table().all_object_numbers())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    if ids.len() > MAX_OBJECTS {
        return None;
    }
    // Load both versions of every object once. An object the update frees is
    // deleted, whatever a reader that recovers objects by scanning would find
    // of its old body; an entry that points away from its object makes the
    // question unanswerable.
    let mut existed: HashSet<u32> = HashSet::new();
    let mut changed: Vec<(u32, Option<Object>, Option<Object>)> = Vec::new();
    let mut referenced_before: HashSet<u32> = HashSet::new();
    let mut reference_counts: HashMap<u32, u32> = HashMap::new();
    let mut field_ap_counts: HashMap<u32, u32> = HashMap::new();
    let mut annotation_ap_counts: HashMap<u32, u32> = HashMap::new();
    for id in ids {
        let at = ObjectRef::new(id, 0);
        let (old_slot, new_slot) = (slot_of(previous, id), slot_of(doc, id));
        if old_slot == Slot::Unreliable || new_slot == Slot::Unreliable {
            return None;
        }
        let load = |d: &PdfDocument, slot: Slot| {
            (slot == Slot::InUse)
                .then(|| d.load_object(at).ok().filter(|o| !o.is_null()))
                .flatten()
        };
        let (old, new) = (load(previous, old_slot), load(doc, new_slot));
        if let Some(old) = &old {
            existed.insert(id);
            let mut refs = Vec::new();
            references_in(old, &mut refs, 0);
            for r in refs {
                referenced_before.insert(r.id);
                *reference_counts.entry(r.id).or_insert(0) += 1;
            }
            if before.fields.contains(&id) {
                // A signed signature field's appearance is part of what was
                // signed.
                let signed = before.signature_fields.contains(&id)
                    && old
                        .as_dict()
                        .and_then(|d| d.get("V"))
                        .is_some_and(|v| !matches!(v, Object::Null));
                if !signed {
                    appearance_ids(previous, old, &mut field_ap_counts);
                }
            } else if before.annotations.contains(&id) {
                appearance_ids(previous, old, &mut annotation_ap_counts);
            }
        }
        if old != new {
            changed.push((id, old, new));
        }
    }
    // An appearance object counts as the field's own only when nothing else
    // refers to it: a stream the page also draws is the page's too.
    let own = |counts: HashMap<u32, u32>| -> HashSet<u32> {
        counts
            .into_iter()
            .filter(|(id, n)| reference_counts.get(id) == Some(n))
            .map(|(id, _)| id)
            .collect()
    };
    let field_appearances = own(field_ap_counts);
    let annotation_appearances = own(annotation_ap_counts);
    let judge = Judge {
        doc,
        before,
        after,
        permission,
        existed,
        field_appearances,
        annotation_appearances,
        widget_pages: Default::default(),
        drawn_on_pages: Default::default(),
    };

    let mut verdict = Changes::Permitted;
    // Values a permitted field or annotation points at: appearance streams and
    // the like, when new.
    let mut permitted_roots: Vec<Object> = Vec::new();
    let mut pending_new: Vec<(u32, Object)> = Vec::new();
    let mut dss_roots: Vec<Object> = Vec::new();
    for (id, old, new) in changed {
        match (old, new) {
            (Some(old), Some(new)) => {
                let result = judge.existing_change(id, &old, &new);
                // What cannot be judged is not forbidden, nor is what it needs.
                if result != Changes::NotPermitted {
                    if judge.before.dss_containers.contains(&id) {
                        dss_roots.push(new.clone());
                    } else {
                        permitted_roots.push(new.clone());
                    }
                }
                verdict = verdict.worst(result);
            },
            (Some(_), None) => {
                // A deleted object: an annotation that is not a form field's
                // widget, at the annotation level.
                let ok = judge.before.annotations.contains(&id)
                    && !judge.before.fields.contains(&id)
                    && judge.annotating_allowed();
                verdict = verdict.worst(if ok {
                    Changes::Permitted
                } else {
                    Changes::NotPermitted
                });
            },
            (None, Some(new)) => {
                // The signed revision refers to this number and defines
                // nothing there (a null object, §7.3.10): an update that
                // defines it changes what that reference means.
                if referenced_before.contains(&id) {
                    return Some(Changes::NotPermitted);
                }
                pending_new.push((id, new));
            },
            (None, None) => {},
        }
        if verdict == Changes::NotPermitted {
            return Some(verdict);
        }
    }

    // New objects. First those whose role the structure names.
    let mut leftover: Vec<(u32, Object)> = Vec::new();
    for (id, new) in pending_new {
        let role = if judge.after.fields.contains(&id) {
            Some(judge.new_field_permitted(id))
        } else if judge.after.annotations.contains(&id) {
            Some(
                if judge.is_timestamp_field(id)
                    || (judge.signing_allowed() && judge.is_plain_signature_field(id))
                    || judge.annotating_allowed()
                {
                    Changes::Permitted
                } else {
                    Changes::NotPermitted
                },
            )
        } else {
            None
        };
        match role {
            Some(result) => {
                if result != Changes::NotPermitted {
                    permitted_roots.push(new);
                }
                verdict = verdict.worst(result);
            },
            None => leftover.push((id, new)),
        }
    }
    if verdict == Changes::NotPermitted {
        return Some(verdict);
    }
    // The validation information the catalog's /DSS leads to, new objects only.
    if let Some(dss) = doc
        .catalog()
        .ok()
        .and_then(|c| c.as_dict().and_then(|d| d.get("DSS")).cloned())
    {
        dss_roots.push(dss);
    }
    // And the new objects of a signature, an appearance or a value.
    let dss_new = new_objects_reached(doc, &judge.existed, dss_roots)?;
    let attached = new_objects_reached(doc, &judge.existed, permitted_roots)?;
    let in_document = reachable(doc)?;
    for (id, object) in leftover {
        let metadata = judge.after.metadata == Some(id)
            && judge.signing_allowed()
            && is_plain_metadata_stream(&object);
        let inert = !in_document.contains(&id);
        if dss_new.contains(&id) || attached.contains(&id) || metadata || inert {
            continue;
        }
        verdict = verdict.worst(Changes::NotPermitted);
    }
    Some(verdict)
}

/// How the fields a signature's FieldMDP transform locks (§12.8.2.4, Table
/// 256) stand in `doc` against `signed_revision`, the file as the signature
/// with `byte_range` signed it. The lock is read from that revision: the
/// signature dictionary's `/Reference` transforms. `Permitted` when it locks
/// nothing or no locked field changed; `NotPermitted` when a locked field's
/// entries, its inherited ones, its widgets or their appearances differ, or
/// the field is gone; `Unchecked` when the signature cannot be found in the
/// revision or a form is past the bounds.
pub(crate) fn field_lock_changes(
    doc: &PdfDocument,
    signed_revision: &PdfDocument,
    byte_range: &[i64],
) -> Changes {
    let Some(locks) = signature_locks(signed_revision, byte_range) else {
        return Changes::Unchecked;
    };
    if locks.is_empty() {
        return Changes::Permitted;
    }
    let (Some(before), Some(after)) = (field_snapshot(signed_revision), field_snapshot(doc)) else {
        return Changes::Unchecked;
    };
    let mut names: Vec<&String> = before.keys().collect();
    names.sort();
    let mut unsure = false;
    for name in names {
        if !locks.iter().any(|lock| lock.locks_field(name)) {
            continue;
        }
        let (fields_before, form_before) = &before[name];
        let Some((fields_after, form_after)) = after.get(name) else {
            return Changes::NotPermitted;
        };
        if fields_after != fields_before || form_after.len() != form_before.len() {
            return Changes::NotPermitted;
        }
        for ((da_q_b, need_b, font_b), (da_q_a, need_a, font_a)) in
            form_before.iter().zip(form_after)
        {
            // The form's /DA or /Q the locked field takes, or the /DR font it
            // names, changed: what the field shows changed. No fill of another
            // field needs that.
            if da_q_a != da_q_b || (font_a != font_b && font_b != "@none") {
                return Changes::NotPermitted;
            }
            // A fill of another field may turn /NeedAppearances on, or add the
            // font a /DA names where there was none: whether the locked field
            // now shows otherwise cannot be told from here.
            if need_a != need_b || font_a != font_b {
                unsure = true;
            }
        }
    }
    if unsure {
        Changes::Unchecked
    } else {
        Changes::Permitted
    }
}

/// The FieldMDP locks of the signature with `byte_range` among the signature
/// fields of `doc`; `None` when no signature field holds such a signature.
fn signature_locks(
    doc: &PdfDocument,
    byte_range: &[i64],
) -> Option<Vec<crate::certification::LockedFields>> {
    let structure = Structure::of(doc)?;
    let resolve = |o: &Object| doc.resolve_object(o).unwrap_or_else(|_| o.clone());
    let mut ids: Vec<u32> = structure.signature_fields.iter().copied().collect();
    ids.sort_unstable();
    for id in ids {
        let Ok(field) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        let Some(signature) = field.as_dict().and_then(|f| f.get("V")).map(resolve) else {
            continue;
        };
        let range: Vec<i64> = signature
            .as_dict()
            .and_then(|s| s.get("ByteRange"))
            .map(resolve)
            .and_then(|r| {
                r.as_array()
                    .map(|a| a.iter().filter_map(Object::as_integer).collect())
            })
            .unwrap_or_default();
        if range != byte_range {
            continue;
        }
        return crate::certification::field_mdp_locks_checked(&signature, &resolve);
    }
    None
}

/// The most objects a field snapshot visits, nested values included.
const MAX_SNAPSHOT_OBJECTS: usize = 200_000;

/// The most bytes all of a document's field snapshots take together; past
/// it the check gives no verdict.
const MAX_SNAPSHOT_BYTES: usize = 64 << 20;

/// The form entries a field's appearance depends on: the form's `/DA` and
/// `/Q` it takes (it has neither), `/NeedAppearances`, and the `/DR` font its
/// `/DA` names (`@none` when the form has no such font).
pub(super) type FormPart = (String, String, String);

/// A field's canonical forms (one per dictionary bearing its name) and, for
/// each, the form entries its appearance depends on.
pub(super) type FieldSnapshot = (Vec<String>, Vec<FormPart>);

/// Each field of `doc` by its fully qualified name (§12.7.3.2), with a
/// canonical form of each dictionary that bears the name (a field and the
/// widgets merged with it or below it without a name of their own): its
/// entries other than `/Parent`, `/Kids` and `/P`, the inheritable ones it
/// takes from its ancestors (Table 220, §12.7.3.3, Table 229), the form's
/// entries its appearance depends on (`/DA` and `/Q` when it has neither,
/// `/NeedAppearances`, the `/DR` font its `/DA` names), and every object those
/// reach, streams by their decoded data. References are followed, so a field
/// rewritten as it was under another object number is the same. `None` past
/// the bounds.
pub(super) fn field_snapshot(doc: &PdfDocument) -> Option<HashMap<String, FieldSnapshot>> {
    const INHERITED: [&str; 7] = ["FT", "Ff", "V", "DV", "DA", "Q", "MaxLen"];
    let catalog = doc.catalog().ok()?;
    let mut out: HashMap<String, FieldSnapshot> = HashMap::new();
    let Some(form) = catalog.as_dict()?.get("AcroForm") else {
        return Some(out);
    };
    let form = doc.resolve_object(form).ok()?;
    let Some(fields) = form.as_dict().and_then(|f| f.get("Fields")) else {
        return Some(out);
    };
    let Object::Array(list) = doc.resolve_object(fields).ok()? else {
        return Some(out);
    };
    let form_dict = form.as_dict().cloned().unwrap_or_default();
    let dr_fonts: Option<HashMap<String, Object>> = form_dict
        .get("DR")
        .and_then(|dr| doc.resolve_object(dr).ok())
        .and_then(|dr| dr.as_dict()?.get("Font").cloned())
        .and_then(|fonts| doc.resolve_object(&fonts).ok())
        .and_then(|fonts| fonts.as_dict().cloned());
    let mut budget = MAX_SNAPSHOT_OBJECTS;
    // One writer for the whole document: an object shared by many fields (a
    // common appearance, the /DR font) is written and digested once.
    let mut writer = Canonical::new(doc, &mut budget);
    let mut total = 0usize;
    let mut seen: HashSet<u32> = HashSet::new();
    // An inherited entry in force: its key, its value, and the digest of its
    // canonical form, written once where it is set and shared by every kid.
    type Inherited<'k> = std::rc::Rc<Vec<(&'k str, std::rc::Rc<(Object, String)>)>>;
    // (field, the parent's full name, the inherited entries in force)
    let mut pending: Vec<(Object, String, Inherited<'_>)> = list
        .into_iter()
        .rev()
        .map(|f| (f, String::new(), std::rc::Rc::new(Vec::new())))
        .collect();
    while let Some((entry, parent_name, inherited)) = pending.pop() {
        if let Some(r) = entry.as_reference() {
            if !seen.insert(r.id) {
                continue;
            }
        }
        let field = doc.resolve_object(&entry).ok()?;
        let Some(dict) = field.as_dict() else {
            continue;
        };
        let partial = dict
            .get("T")
            .and_then(|t| doc.resolve_object(t).ok())
            .and_then(|t| {
                t.as_string()
                    .map(crate::optional_content::decode_pdf_text_string)
            });
        let name = match (&partial, parent_name.is_empty()) {
            (Some(p), true) => p.clone(),
            (Some(p), false) => format!("{parent_name}.{p}"),
            (None, _) => parent_name.clone(),
        };
        let in_force: Inherited<'_> = if INHERITED.iter().any(|k| dict.contains_key(*k)) {
            let mut own = (*inherited).clone();
            for key in INHERITED {
                if let Some(v) = dict.get(key) {
                    let mut form = String::new();
                    writer.write(v, &mut form)?;
                    own.retain(|(k, _)| *k != key);
                    own.push((
                        key,
                        std::rc::Rc::new((v.clone(), Canonical::digest(form.as_bytes()))),
                    ));
                }
            }
            std::rc::Rc::new(own)
        } else {
            inherited
        };
        let mut canonical = String::new();
        let mut keys: Vec<&String> = dict
            .keys()
            .filter(|k| !matches!(k.as_str(), "Parent" | "Kids" | "P"))
            .collect();
        keys.sort();
        for key in keys {
            canonical.push('/');
            canonical.push_str(key);
            canonical.push(' ');
            writer.write(&dict[key], &mut canonical)?;
        }
        let mut inherited_keys: Vec<&(&str, std::rc::Rc<(Object, String)>)> = in_force
            .iter()
            .filter(|(k, _)| !dict.contains_key(*k))
            .collect();
        inherited_keys.sort_by_key(|(k, _)| *k);
        for (key, value) in inherited_keys {
            canonical.push_str(" ^/");
            canonical.push_str(key);
            canonical.push_str(" #");
            canonical.push_str(&value.1);
        }
        // The form's part, kept apart: a change there alone is not a change
        // of the field.
        let (mut form_da_q, mut form_need, mut form_font) =
            (String::new(), String::new(), String::new());
        // What the field shows also depends on the form: its /DA and /Q when
        // the field has neither, /NeedAppearances, and the /DR font its
        // /DA names (Table 218, §12.7.3.3).
        let effective = |key: &str| -> Option<Object> {
            in_force
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.0.clone())
                .or_else(|| form_dict.get(key).cloned())
        };
        for key in ["DA", "Q"] {
            if !in_force.iter().any(|(k, _)| *k == key) {
                if let Some(value) = form_dict.get(key) {
                    form_da_q.push_str(" ~/");
                    form_da_q.push_str(key);
                    form_da_q.push(' ');
                    writer.write(value, &mut form_da_q)?;
                }
            }
        }
        if let Some(value) = form_dict.get("NeedAppearances") {
            writer.write(value, &mut form_need)?;
        }
        let da_font = effective("DA")
            .and_then(|da| doc.resolve_object(&da).ok())
            .and_then(|da| {
                da.as_string()
                    .map(|b| String::from_utf8_lossy(b).into_owned())
            })
            .and_then(|da| da_font_name(&da).map(str::to_string));
        if let Some(name) = da_font {
            match dr_fonts.as_ref().and_then(|fonts| fonts.get(&name)) {
                Some(font) => {
                    form_font.push_str(&name);
                    form_font.push(' ');
                    writer.write(font, &mut form_font)?
                },
                None => form_font.push_str("@none"),
            }
        }
        total += canonical.len() + form_da_q.len() + form_need.len() + form_font.len() + name.len();
        if total > MAX_SNAPSHOT_BYTES {
            return None;
        }
        let entry = out.entry(name.clone()).or_default();
        entry.0.push(canonical);
        entry.1.push((form_da_q, form_need, form_font));
        if let Some(kids) = dict.get("Kids") {
            if let Ok(Object::Array(kids)) = doc.resolve_object(kids) {
                for kid in kids.into_iter().rev() {
                    pending.push((kid, name.clone(), std::rc::Rc::clone(&in_force)));
                }
            }
        }
    }
    Some(out)
}

/// The font name of a `/DA` string's `Tf` operator, without its slash.
fn da_font_name(da: &str) -> Option<&str> {
    let tokens: Vec<&str> = da.split_whitespace().collect();
    let at = tokens.iter().position(|t| *t == "Tf")?;
    tokens.get(at.checked_sub(2)?)?.strip_prefix('/')
}

/// The most bytes the canonical form of one object takes before its
/// referenced objects are reduced to their digests. A form past it is not
/// compared: the check gives no verdict rather than one it could not make.
const MAX_CANONICAL_BYTES: usize = 4 << 20;

/// The canonical form of the values a field's snapshot reads: dictionary keys
/// sorted, a referenced object written as the SHA-256 digest of its own
/// canonical form (computed once per object), a stream as its dictionary and
/// the digest of its decoded data, a reference back into the chain that
/// reached it written as such. Pages and the catalog are written by kind and
/// not walked.
struct Canonical<'a> {
    doc: &'a PdfDocument,
    budget: &'a mut usize,
    root: Option<ObjectRef>,
    digests: HashMap<u32, String>,
    chain: Vec<u32>,
}

impl<'a> Canonical<'a> {
    fn new(doc: &'a PdfDocument, budget: &'a mut usize) -> Self {
        let root = doc
            .trailer()
            .as_dict()
            .and_then(|t| t.get("Root"))
            .and_then(Object::as_reference);
        Self {
            doc,
            budget,
            root,
            digests: HashMap::new(),
            chain: Vec::new(),
        }
    }

    fn digest(bytes: &[u8]) -> String {
        use sha2::Digest as _;
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// Append the canonical form of `object` to `out`; `None` past the
    /// bounds.
    fn write(&mut self, object: &Object, out: &mut String) -> Option<()> {
        use std::fmt::Write as _;
        *self.budget = self.budget.checked_sub(1)?;
        if out.len() > MAX_CANONICAL_BYTES {
            return None;
        }
        match object {
            Object::Reference(r) => {
                if let Some(digest) = self.digests.get(&r.id) {
                    out.push('#');
                    out.push_str(digest);
                    return Some(());
                }
                if self.chain.contains(&r.id) || self.chain.len() > 32 {
                    out.push_str("@back");
                    return Some(());
                }
                if self.root == Some(*r) {
                    out.push_str("@Catalog");
                    return Some(());
                }
                let Ok(loaded) = self.doc.load_object(*r) else {
                    out.push_str("@missing");
                    return Some(());
                };
                // A page is where an annotation sits, not part of it, and the
                // catalog is what a signature reference's /Data names (Table
                // 253): walking either would walk the whole document, every
                // other field included. Their own changes are the DocMDP
                // check's.
                if let Some(kind) = loaded
                    .as_dict()
                    .and_then(|d| d.get("Type"))
                    .and_then(Object::as_name)
                    .filter(|t| matches!(*t, "Page" | "Pages" | "Catalog"))
                {
                    out.push('@');
                    out.push_str(kind);
                    return Some(());
                }
                self.chain.push(r.id);
                let mut own = String::new();
                match &loaded {
                    Object::Stream { dict, .. } => {
                        let data = self.doc.decode_stream_with_encryption(&loaded, *r).ok()?;
                        self.write_dict(dict, &mut own)?;
                        let _ = write!(own, " stream {}", Self::digest(&data));
                    },
                    other => self.write(other, &mut own)?,
                }
                self.chain.pop();
                let digest = Self::digest(own.as_bytes());
                out.push('#');
                out.push_str(&digest);
                self.digests.insert(r.id, digest);
            },
            Object::Dictionary(d) => self.write_dict(d, out)?,
            Object::Array(items) => {
                out.push('[');
                for item in items {
                    self.write(item, out)?;
                    out.push(' ');
                }
                out.push(']');
            },
            Object::Stream { dict, data } => {
                self.write_dict(dict, out)?;
                let _ = write!(out, " stream {}", Self::digest(data));
            },
            other => {
                let _ = write!(out, "{other:?}");
            },
        }
        (out.len() <= MAX_CANONICAL_BYTES).then_some(())
    }

    fn write_dict(&mut self, dict: &HashMap<String, Object>, out: &mut String) -> Option<()> {
        // `/Parent` points back up a tree the walk came down.
        let mut keys: Vec<&String> = dict.keys().filter(|k| k.as_str() != "Parent").collect();
        keys.sort();
        out.push_str("<<");
        for key in keys {
            out.push('/');
            out.push_str(key);
            out.push(' ');
            self.write(&dict[key], out)?;
        }
        out.push_str(">>");
        Some(())
    }
}

#[cfg(test)]
#[path = "_tests/doc_mdp__tests.rs"]
mod tests;
