//! Where a page uses transparency.
//!
//! ISO 32000-1:2008 lets a page composite with less than full opacity only
//! through its graphics state and resources, and every way in is a named
//! entry a validator can look for without running the content stream:
//!
//! - an ExtGState `/SMask` other than `/None` (§11.6.5.2, Table 58);
//! - an ExtGState `/CA` or `/ca` below 1.0 (§11.6.4.4, Table 58);
//! - an ExtGState `/BM` other than `/Normal` or `/Compatible` (§11.3.5,
//!   Table 58 — "Compatible" is the PDF 1.3 name for Normal);
//! - a transparency group, `/Group << /S /Transparency >>`, on the page or on
//!   a form XObject (§11.6.6);
//! - an image XObject carrying an `/SMask` (§11.6.5.3).
//!
//! The scan covers the page's resources — inherited ones included, since the
//! page dictionary comes from `PdfDocument::get_page` (§7.7.3.4) — and the
//! resources of every form XObject reachable from them, each form once.

use super::findings::MAX_FINDINGS;
use crate::document::{PdfDocument, Resolved};
use crate::error::Result;
use crate::object::{Object, ObjectRef};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

type Dictionary = HashMap<String, Object>;

/// One way a page's resources make it transparent.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TransparencyUse {
    /// The page dictionary's `/Group` is a transparency group.
    PageGroup,
    /// A form XObject, by resource name, is a transparency group.
    FormGroup(String),
    /// An ExtGState, by resource name, installs a soft mask.
    SoftMask(String),
    /// An ExtGState sets a constant alpha (`CA` or `ca`) below 1.
    Alpha {
        gstate: String,
        key: &'static str,
        value: f64,
    },
    /// An ExtGState sets a separable or non-separable blend mode.
    BlendMode { gstate: String, mode: String },
    /// An image XObject, by resource name, carries a soft mask in entry `key`.
    ImageSoftMask { image: String, key: &'static str },
}

impl TransparencyUse {
    /// A sentence naming the entry, for a validator's error message.
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::PageGroup => "the page is a transparency group (/Group /S /Transparency)".into(),
            Self::FormGroup(n) => format!("form XObject '{n}' is a transparency group"),
            Self::SoftMask(n) => format!("ExtGState '{n}' installs a soft mask (/SMask)"),
            Self::Alpha { gstate, key, value } => {
                format!("ExtGState '{gstate}' sets /{key} {value} (less than fully opaque)")
            },
            Self::BlendMode { gstate, mode } => {
                format!("ExtGState '{gstate}' sets blend mode /{mode}")
            },
            Self::ImageSoftMask { image, key } => {
                format!("image XObject '{image}' carries a soft mask (/{key})")
            },
        }
    }
}

/// Every way the pages of a document use transparency.
pub(crate) struct PageTransparency<'a> {
    document: &'a PdfDocument,
    /// What resources that pages share were found to use.
    of_shared: HashMap<ObjectRef, Rc<[TransparencyUse]>>,
    /// How many uses are kept in all of them.
    kept: usize,
}

impl<'a> PageTransparency<'a> {
    pub(crate) fn of(document: &'a PdfDocument) -> Self {
        Self {
            document,
            of_shared: HashMap::new(),
            kept: 0,
        }
    }

    /// Hand every way page `page_num` uses transparency to `each`, in a stable order, as
    /// long as that returns `true`. Returns whether it did to the end: whether to go on with
    /// other pages.
    pub(crate) fn each_on_page(
        &mut self,
        page_num: usize,
        mut each: impl FnMut(&TransparencyUse) -> bool,
    ) -> Result<bool> {
        let page = self.document.get_page(page_num)?;
        let Object::Dictionary(page) = &page else {
            return Ok(true);
        };
        if is_transparency_group(self.document, page.get("Group"))?
            && !each(&TransparencyUse::PageGroup)
        {
            return Ok(false);
        }
        let found = self.of_resources(page.get("Resources"))?;
        Ok(found.iter().all(each))
    }

    fn of_resources(&mut self, resources: Option<&Object>) -> Result<Rc<[TransparencyUse]>> {
        let shared = resources.and_then(Object::as_reference);
        if let Some(known) = shared.and_then(|shared| self.of_shared.get(&shared)) {
            return Ok(Rc::clone(known));
        }
        let mut found = Vec::new();
        let resources = resolve(self.document, resources)?;
        if let Some(resources) = resources.as_ref().and_then(|resources| resources.as_dict()) {
            scan_resources(self.document, resources, &mut found)?;
        }
        let found: Rc<[TransparencyUse]> = found.into();
        // What is not kept is found again, if a later page is asked about at all.
        if let Some(shared) = shared.filter(|_| self.kept + found.len() <= MAX_FINDINGS) {
            self.kept += found.len();
            self.of_shared.insert(shared, Rc::clone(&found));
        }
        Ok(found)
    }
}

/// Scan `resources` and those of every form below them.
///
/// The forms still open wait on a stack here, not on the thread's: they may
/// be nested as deep as the file has objects.
fn scan_resources(
    document: &PdfDocument,
    resources: &Dictionary,
    found: &mut Vec<TransparencyUse>,
) -> Result<()> {
    let mut seen_forms = HashSet::new();
    let mut seen_resources = HashSet::new();
    scan_graphics_states(document, resources, found)?;
    let mut open = vec![xobjects(document, resources)?];
    while let Some(entries) = open.last_mut() {
        if found.len() > MAX_FINDINGS {
            break;
        }
        let Some((name, value)) = entries.next() else {
            open.pop();
            continue;
        };
        if let Some(r) = value.as_reference() {
            // A form is scanned once; an image is reported under each name.
            if seen_forms.contains(&r) {
                continue;
            }
        }
        let xobject = document.resolve_shared(&value)?;
        let Object::Stream { dict, .. } = &*xobject else {
            continue;
        };
        match dict.get("Subtype").and_then(Object::as_name) {
            Some("Image") => {
                let key = soft_mask_entry(document, dict)?;
                found.extend(key.map(|key| TransparencyUse::ImageSoftMask { image: name, key }));
            },
            Some("Form") => {
                seen_forms.extend(value.as_reference());
                if is_transparency_group(document, dict.get("Group"))? {
                    found.push(TransparencyUse::FormGroup(name));
                }
                // What the forms share holds the same for each of them.
                let inner = dict.get("Resources");
                let shared = inner.and_then(Object::as_reference);
                if shared.is_some_and(|shared| !seen_resources.insert(shared)) {
                    continue;
                }
                let inner = resolve(document, inner)?;
                if let Some(inner) = inner.as_ref().and_then(|inner| inner.as_dict()) {
                    scan_graphics_states(document, inner, found)?;
                    open.push(xobjects(document, inner)?);
                }
            },
            _ => {},
        }
    }
    Ok(())
}

/// The external objects of `resources`, in name order.
fn xobjects(
    document: &PdfDocument,
    resources: &Dictionary,
) -> Result<std::vec::IntoIter<(String, Object)>> {
    let dict = resolve(document, resources.get("XObject"))?;
    let entries: Vec<_> = dict
        .as_ref()
        .and_then(|dict| dict.as_dict())
        .map(sorted)
        .unwrap_or_default()
        .into_iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    Ok(entries.into_iter())
}

/// The entry that gives an image its soft mask: an image (`/SMask`), or its own
/// JPEG 2000 data (`/SMaskInData` 1 or 2, which means nothing without the
/// `JPXDecode` filter; §8.9.5.1 Table 89).
fn soft_mask_entry(document: &PdfDocument, image: &Dictionary) -> Result<Option<&'static str>> {
    let in_data = resolve(document, image.get("SMaskInData"))?;
    let is_asked_for = in_data.is_some_and(|v| v.as_integer().is_some_and(|v| v != 0));
    if is_asked_for && has_jpx_data(document, image)? {
        return Ok(Some("SMaskInData"));
    }
    let mask = image.get("SMask");
    Ok(mask
        .filter(|mask| !matches!(mask, Object::Null))
        .map(|_| "SMask"))
}

fn has_jpx_data(document: &PdfDocument, image: &Dictionary) -> Result<bool> {
    let Some(filter) = resolve(document, image.get("Filter"))? else {
        return Ok(false);
    };
    let filters = filter
        .as_array()
        .map_or(std::slice::from_ref(&*filter), Vec::as_slice);
    for filter in filters {
        let filter = resolve(document, Some(filter))?;
        if filter.is_some_and(|filter| filter.as_name() == Some("JPXDecode")) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn scan_graphics_states(
    document: &PdfDocument,
    resources: &Dictionary,
    found: &mut Vec<TransparencyUse>,
) -> Result<()> {
    let gstates = resolve(document, resources.get("ExtGState"))?;
    if let Some(gstates) = gstates.as_ref().and_then(|states| states.as_dict()) {
        for (name, value) in sorted(gstates) {
            let gs = document.resolve_shared(value)?;
            let Some(gs) = gs.as_dict() else {
                continue;
            };
            if let Some(smask) = gs.get("SMask") {
                if !matches!(smask, Object::Name(n) if n == "None") {
                    found.push(TransparencyUse::SoftMask(name.clone()));
                }
            }
            for key in ["CA", "ca"] {
                if let Some(v) = number(document, gs.get(key))? {
                    if v < 1.0 {
                        found.push(TransparencyUse::Alpha {
                            gstate: name.clone(),
                            key,
                            value: v,
                        });
                    }
                }
            }
            if let Some(mode) = blend_mode(document, gs.get("BM"))? {
                found.push(TransparencyUse::BlendMode {
                    gstate: name.clone(),
                    mode,
                });
            }
        }
    }
    Ok(())
}

/// A dictionary's entries in name order, so findings come out stably.
fn sorted(dict: &Dictionary) -> Vec<(&String, &Object)> {
    let mut entries: Vec<_> = dict.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    entries
}

fn resolve<'a>(document: &PdfDocument, value: Option<&'a Object>) -> Result<Option<Resolved<'a>>> {
    value
        .map(|value| document.resolve_shared(value))
        .transpose()
}

fn number(document: &PdfDocument, value: Option<&Object>) -> Result<Option<f64>> {
    Ok(match resolve(document, value)?.as_deref() {
        Some(Object::Real(v)) => Some(*v),
        Some(Object::Integer(v)) => Some(*v as f64),
        _ => None,
    })
}

fn is_transparency_group(document: &PdfDocument, value: Option<&Object>) -> Result<bool> {
    let group = resolve(document, value)?;
    let subtype = group.as_ref().and_then(|group| group.as_dict()?.get("S"));
    Ok(matches!(subtype, Some(Object::Name(s)) if s == "Transparency"))
}

/// The blend mode an ExtGState sets when it is not `Normal`/`Compatible`.
/// `/BM` may be an array, the first mode the reader recognises applying
/// (Table 58); any mode other than the two opaque names makes it a blend.
fn blend_mode(document: &PdfDocument, value: Option<&Object>) -> Result<Option<String>> {
    let opaque = |m: &str| m == "Normal" || m == "Compatible";
    Ok(match resolve(document, value)?.as_deref() {
        Some(Object::Name(m)) if !opaque(m) => Some(m.clone()),
        Some(Object::Array(modes)) => match modes.first() {
            Some(Object::Name(m)) if !opaque(m) => Some(m.clone()),
            _ => None,
        },
        _ => None,
    })
}
