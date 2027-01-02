//! What the PDF/A, PDF/X and PDF/UA checks read from the objects a document's
//! pages draw with: XObjects, extended graphics states, ICC profiles, font
//! programs and their tables, JPEG 2000 headers, and the operators of every
//! content stream. Each finder walks the resources once
//! ([`super::resources`]) and returns what it found with where it was found;
//! what it could not read is returned too, for the check to report rather
//! than pass.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};

use super::resources::{resolve, resolve_dict, ListsSeen, ResourceWalk, SharedDict};

type Dict = HashMap<String, Object>;

/// The entries of a resource category (`/XObject`, `/ExtGState`, ...) of a
/// scope, sorted by name so findings come out in a stable order.
fn category(doc: &PdfDocument, resources: &Dict, key: &str) -> Vec<(String, Object)> {
    let mut v: Vec<(String, Object)> = resources
        .get(key)
        .and_then(|c| resolve_dict(doc, c))
        .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// One XObject of a resource dictionary.
pub(crate) struct XObjectUse {
    /// e.g. "page 2 / XObject Im1".
    pub location: String,
    pub dict: SharedDict,
    /// The stream, for a check that reads its data.
    pub stream: Arc<Object>,
}

/// The names any of the walk's content paints with `Do`, or `None` when the
/// walk read no content (then every named XObject counts as drawn). One set
/// for the whole walk: a form or appearance without `/Resources` paints
/// from its page's, so a name drawn in one scope may be resolved in another.
fn drawn_names(walk: &ResourceWalk) -> Option<HashSet<&str>> {
    if walk.scopes.iter().all(|s| s.content.is_empty()) {
        return None;
    }
    let mut names = HashSet::new();
    let mut read = HashSet::new();
    for content in walk.scopes.iter().flat_map(|s| &s.content) {
        if !read.insert(Arc::as_ptr(content)) {
            continue;
        }
        // Content that does not parse is reported by `postscript_uses`; then
        // every XObject counts as drawn.
        if content.unparsed.is_some() {
            return None;
        }
        names.extend(content.drawn_names());
    }
    Some(names)
}

/// Every XObject the walk's content paints (`Do`, ISO 32000-1 §8.8), each
/// once: what a page draws is what a conformance rule on XObjects is about,
/// not an entry a resource dictionary carries and nothing uses. Without
/// content (a walk that read none) every XObject named is taken.
pub(crate) fn xobjects(doc: &PdfDocument, walk: &ResourceWalk) -> Vec<XObjectUse> {
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut out = Vec::new();
    let drawn = drawn_names(walk);
    let mut lists = ListsSeen::default();
    for scope in &walk.scopes {
        if !lists.is_new(&scope.resources, "XObject") {
            continue;
        }
        for (name, obj) in category(doc, &scope.resources, "XObject") {
            if drawn.as_ref().is_some_and(|d| !d.contains(name.as_str())) {
                continue;
            }
            if let Object::Reference(r) = obj {
                if !seen.insert(r) {
                    continue;
                }
            }
            let Some(stream) = resolve(doc, &obj) else {
                continue;
            };
            if !matches!(*stream, Object::Stream { .. }) {
                continue;
            }
            let Some(dict) = SharedDict::of(Arc::clone(&stream)) else {
                continue;
            };
            out.push(XObjectUse {
                location: format!("{} / XObject {name}", scope.location),
                dict,
                stream,
            });
        }
    }
    out
}

/// Every extended graphics state the walk's resource dictionaries name, each
/// once, with where it was found.
pub(crate) fn ext_gstates(doc: &PdfDocument, walk: &ResourceWalk) -> Vec<(String, SharedDict)> {
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut out = Vec::new();
    let mut lists = ListsSeen::default();
    for scope in &walk.scopes {
        if !lists.is_new(&scope.resources, "ExtGState") {
            continue;
        }
        for (name, obj) in category(doc, &scope.resources, "ExtGState") {
            if let Object::Reference(r) = obj {
                if !seen.insert(r) {
                    continue;
                }
            }
            if let Some(d) = resolve_dict(doc, &obj) {
                out.push((format!("{} / ExtGState {name}", scope.location), d));
            }
        }
    }
    out
}

/// Every colour space the walk's resources use: the `/ColorSpace` category,
/// the spaces of image XObjects and of shadings (direct, and through shading
/// patterns), with where each was found. Unresolved: a space is an array or a
/// name, its parts references.
pub(crate) fn colour_spaces(doc: &PdfDocument, walk: &ResourceWalk) -> Vec<(String, Object)> {
    let mut out = Vec::new();
    let mut lists = ListsSeen::default();
    for scope in &walk.scopes {
        let mut category = |name: &'static str| {
            if lists.is_new(&scope.resources, name) {
                category(doc, &scope.resources, name)
            } else {
                Vec::new()
            }
        };
        for (name, cs) in category("ColorSpace") {
            out.push((format!("{} / colour space {name}", scope.location), cs));
        }
        for (name, obj) in category("XObject") {
            if let Some(d) = resolve_dict(doc, &obj) {
                if d.get("Subtype").and_then(Object::as_name) == Some("Image") {
                    if let Some(cs) = d.get("ColorSpace") {
                        out.push((format!("{} / image {name}", scope.location), cs.clone()));
                    }
                }
                if let Some(cs) = d
                    .get("Group")
                    .and_then(|g| resolve_dict(doc, g))
                    .and_then(|g| g.get("CS").cloned())
                {
                    out.push((format!("{} / group of form {name}", scope.location), cs));
                }
            }
        }
        for (name, obj) in category("Shading") {
            if let Some(cs) = resolve_dict(doc, &obj).and_then(|d| d.get("ColorSpace").cloned()) {
                out.push((format!("{} / shading {name}", scope.location), cs));
            }
        }
        for (name, obj) in category("Pattern") {
            let shading = resolve_dict(doc, &obj)
                .and_then(|p| p.get("Shading").cloned())
                .and_then(|s| resolve_dict(doc, &s));
            if let Some(cs) = shading.and_then(|s| s.get("ColorSpace").cloned()) {
                out.push((format!("{} / pattern {name}", scope.location), cs));
            }
        }
    }
    out
}

/// The ICC profile streams a colour space reaches: an `ICCBased` space's
/// own, and those of the base, alternate or underlying spaces of an Indexed,
/// Separation, DeviceN or Pattern space. Each stream once, by reference.
pub(crate) fn icc_profiles_of(
    doc: &PdfDocument,
    space: &Object,
    seen: &mut HashSet<ObjectRef>,
    out: &mut Vec<Arc<Object>>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    let space = resolve(doc, space);
    let Some(parts) = space.as_ref().and_then(|s| s.as_array()) else {
        return;
    };
    match parts.first().and_then(Object::as_name) {
        Some("ICCBased") => {
            if let Some(stream) = parts.get(1) {
                if let Object::Reference(r) = stream {
                    if !seen.insert(*r) {
                        return;
                    }
                }
                // A profile that does not load is passed on as Null, for the
                // check to report rather than skip.
                match doc.resolve_in_the_clear(stream) {
                    Ok(s) if matches!(*s, Object::Stream { .. }) => out.push(s.into_shared()),
                    _ => out.push(Arc::new(Object::Null)),
                }
            }
        },
        Some("Indexed") | Some("Pattern") => {
            if let Some(base) = parts.get(1) {
                icc_profiles_of(doc, base, seen, out, depth + 1);
            }
        },
        Some("Separation") | Some("DeviceN") => {
            if let Some(alt) = parts.get(2) {
                icc_profiles_of(doc, alt, seen, out, depth + 1);
            }
        },
        _ => {},
    }
}

/// The header of an ICC profile (ICC.1, clause 7.2): what the checks on
/// embedded profiles read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IccHeader {
    /// Bytes 8 and 9: major version, and minor version in the high nibble.
    pub major: u8,
    pub minor: u8,
    /// Bytes 12..16: the profile/device class, e.g. `mntr`, `prtr`.
    pub class: [u8; 4],
    /// Bytes 16..20: the data colour space, e.g. `RGB `, `CMYK`.
    pub colour_space: [u8; 4],
}

/// Why profile data is not an ICC profile, or its header.
pub(crate) fn icc_header(data: &[u8]) -> std::result::Result<IccHeader, &'static str> {
    if data.len() < 128 {
        return Err("is shorter than the 128-byte ICC header");
    }
    if &data[36..40] != b"acsp" {
        return Err("does not carry the ICC file signature 'acsp'");
    }
    let declared = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if declared < 128 || declared > data.len() {
        return Err("declares a profile size its data does not hold");
    }
    let four = |at: usize| [data[at], data[at + 1], data[at + 2], data[at + 3]];
    Ok(IccHeader {
        major: data[8],
        minor: data[9] >> 4,
        class: four(12),
        colour_space: four(16),
    })
}

/// The number of components of an ICC data colour space signature, for the
/// signatures a PDF colour space can use (ICC.1 Table 19).
pub(crate) fn icc_components(space: &[u8; 4]) -> Option<i64> {
    match space {
        b"GRAY" => Some(1),
        b"RGB " | b"Lab " | b"XYZ " | b"Luv " | b"YCbr" | b"Yxy " | b"HSV " | b"HLS " | b"CMY " => {
            Some(3)
        },
        b"CMYK" => Some(4),
        _ => None,
    }
}

/// The table tags of a TrueType or OpenType font program (its table
/// directory), or `None` when the data has no table directory.
pub(crate) fn sfnt_tables(data: &[u8]) -> Option<Vec<[u8; 4]>> {
    let mut offset = 0usize;
    if data.get(0..4)? == b"ttcf" {
        // A collection: the first font's directory.
        offset = u32::from_be_bytes(data.get(12..16)?.try_into().ok()?) as usize;
    }
    let version = data.get(offset..offset + 4)?;
    if !matches!(version, [0, 1, 0, 0] | b"true" | b"OTTO") {
        return None;
    }
    let count = u16::from_be_bytes(data.get(offset + 4..offset + 6)?.try_into().ok()?) as usize;
    let mut tags = Vec::with_capacity(count);
    for i in 0..count {
        let at = offset + 12 + i * 16;
        tags.push(data.get(at..at + 4)?.try_into().ok()?);
    }
    Some(tags)
}

/// The (platform, encoding) pairs of a font program's `cmap` subtables, or
/// `None` when it has no readable `cmap` table.
pub(crate) fn cmap_encodings(data: &[u8]) -> Option<Vec<(u16, u16)>> {
    let mut offset = 0usize;
    if data.get(0..4)? == b"ttcf" {
        offset = u32::from_be_bytes(data.get(12..16)?.try_into().ok()?) as usize;
    }
    let count = u16::from_be_bytes(data.get(offset + 4..offset + 6)?.try_into().ok()?) as usize;
    let mut cmap = None;
    for i in 0..count {
        let at = offset + 12 + i * 16;
        if data.get(at..at + 4)? == b"cmap" {
            cmap = Some(u32::from_be_bytes(data.get(at + 8..at + 12)?.try_into().ok()?) as usize);
        }
    }
    let cmap = cmap?;
    let n = u16::from_be_bytes(data.get(cmap + 2..cmap + 4)?.try_into().ok()?) as usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let at = cmap + 4 + i * 8;
        let platform = u16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?);
        let encoding = u16::from_be_bytes(data.get(at + 2..at + 4)?.try_into().ok()?);
        out.push((platform, encoding));
    }
    Some(out)
}

/// What the JP2 header box (`jp2h`, ISO/IEC 15444-1 Annex I.5.3) of a
/// JPEG 2000 file declares.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct JpxHeader {
    /// `ihdr` NC: the number of components.
    pub components: u16,
    /// `ihdr` BPC: bit depth less one in the low seven bits, 255 when the
    /// components differ (and a `bpcc` box gives each).
    pub bpc: u8,
    /// Each `colr` box: METH, APPROX, and EnumCS when METH is 1.
    pub colour_specs: Vec<(u8, u8, Option<u32>)>,
}

/// The JP2 header of JPEG 2000 data, or `None` for a bare codestream or
/// data whose boxes do not read.
pub(crate) fn jpx_header(data: &[u8]) -> Option<JpxHeader> {
    fn boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
        let mut out = Vec::new();
        let mut at = 0usize;
        while at + 8 <= data.len() && out.len() < 256 {
            let len =
                u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
            let tag = [data[at + 4], data[at + 5], data[at + 6], data[at + 7]];
            let (header, total) = match len {
                0 => (8, data.len() - at),
                1 => {
                    let Some(x) = data.get(at + 8..at + 16) else {
                        break;
                    };
                    let wide = u64::from_be_bytes(x.try_into().unwrap_or([0; 8]));
                    (16, usize::try_from(wide).unwrap_or(usize::MAX))
                },
                n => (8, n),
            };
            // A box ends inside the data, or the walk stops.
            if total < header || total > data.len() - at {
                break;
            }
            out.push((tag, &data[at + header..at + total]));
            at += total;
        }
        out
    }
    let jp2h = boxes(data).into_iter().find(|(t, _)| t == b"jp2h")?.1;
    let mut header = JpxHeader::default();
    let mut seen_ihdr = false;
    for (tag, body) in boxes(jp2h) {
        match &tag {
            b"ihdr" if body.len() >= 11 => {
                header.components = u16::from_be_bytes([body[8], body[9]]);
                header.bpc = body[10];
                seen_ihdr = true;
            },
            b"colr" if body.len() >= 3 => {
                let enum_cs = (body[0] == 1 && body.len() >= 7)
                    .then(|| u32::from_be_bytes([body[3], body[4], body[5], body[6]]));
                header.colour_specs.push((body[0], body[2], enum_cs));
            },
            _ => {},
        }
    }
    seen_ihdr.then_some(header)
}

/// One font a resource dictionary names, or the CIDFont a Type 0 font
/// descends to, with its descriptor and the embedded program it points at.
pub(crate) struct FontUse {
    /// e.g. "page 1 / font F1".
    pub location: String,
    pub font: SharedDict,
    /// The Type 0 font a CIDFont was reached through.
    pub parent: Option<SharedDict>,
    pub descriptor: Option<SharedDict>,
    /// The `/FontFile*` key and its stream.
    pub program: Option<(&'static str, Arc<Object>)>,
}

impl FontUse {
    pub(crate) fn subtype(&self) -> &str {
        self.font
            .get("Subtype")
            .and_then(Object::as_name)
            .unwrap_or("")
    }

    pub(crate) fn base_font(&self) -> &str {
        self.font
            .get("BaseFont")
            .and_then(Object::as_name)
            .unwrap_or("Unknown")
    }

    /// The descriptor's `/Flags`, 0 when absent.
    pub(crate) fn flags(&self) -> i64 {
        self.descriptor
            .as_ref()
            .and_then(|d| d.get("Flags"))
            .and_then(Object::as_integer)
            .unwrap_or(0)
    }
}

/// Every font of the walk's resource dictionaries, each once, and for a
/// Type 0 font its descendant as well. Unreadable fonts are returned as
/// places.
pub(crate) fn fonts(doc: &PdfDocument, walk: &ResourceWalk) -> (Vec<FontUse>, Vec<String>) {
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut out = Vec::new();
    let mut unreadable = Vec::new();
    let mut lists = ListsSeen::default();
    for scope in &walk.scopes {
        if !lists.is_new(&scope.resources, "Font") {
            continue;
        }
        for (name, obj) in category(doc, &scope.resources, "Font") {
            if let Object::Reference(r) = obj {
                if !seen.insert(r) {
                    continue;
                }
            }
            let location = format!("{} / font {name}", scope.location);
            let Some(font) = resolve_dict(doc, &obj) else {
                unreadable.push(location);
                continue;
            };
            if font.get("Subtype").and_then(Object::as_name) == Some("Type0") {
                let descendant = font
                    .get("DescendantFonts")
                    .and_then(|d| resolve(doc, d))
                    .and_then(|d| d.as_array().and_then(|a| a.first().cloned()));
                match descendant.as_ref().and_then(|d| resolve_dict(doc, d)) {
                    Some(cid) => {
                        let fresh = match descendant {
                            Some(Object::Reference(r)) => seen.insert(r),
                            _ => true,
                        };
                        if fresh {
                            out.push(font_use(doc, location.clone(), cid, Some(font.clone())));
                        }
                    },
                    None => unreadable.push(format!("{location} descendant font")),
                }
            }
            out.push(font_use(doc, location, font, None));
        }
    }
    (out, unreadable)
}

fn font_use(
    doc: &PdfDocument,
    location: String,
    font: SharedDict,
    parent: Option<SharedDict>,
) -> FontUse {
    let descriptor = font
        .get("FontDescriptor")
        .and_then(|d| resolve_dict(doc, d));
    let program = descriptor.as_ref().and_then(|d| {
        ["FontFile", "FontFile2", "FontFile3"]
            .into_iter()
            .find_map(|k| d.get(k).and_then(|s| resolve(doc, s)).map(|s| (k, s)))
    });
    FontUse {
        location,
        font,
        parent,
        descriptor,
        program,
    }
}

/// Every place in the walk's content where the `PS` operator is used, once
/// per content stream, and the places whose content could not be parsed.
pub(crate) fn postscript_uses(walk: &ResourceWalk) -> (Vec<&str>, Vec<String>) {
    let (mut found, mut unreadable) = (Vec::new(), Vec::new());
    for scope in &walk.scopes {
        for content in &scope.content {
            if let Some(why) = &content.unparsed {
                unreadable.push(format!("{} content ({why})", scope.location));
            } else if content.has_postscript {
                found.push(&*scope.location);
            }
        }
    }
    (found, unreadable)
}

/// The inline images (`BI ... ID ... EI`) of the walk's content, one of each
/// kind a content stream draws, with where it was found.
pub(crate) fn inline_images(walk: &ResourceWalk) -> impl Iterator<Item = (&str, &Dict)> {
    walk.scopes.iter().flat_map(|scope| {
        scope
            .content
            .iter()
            .flat_map(|content| content.inline_images())
            .map(|dict| (&*scope.location, dict))
    })
}

/// Every annotation dictionary of every page, with its page index; an
/// annotation that cannot be read is returned as a place.
pub(crate) fn annotations(doc: &PdfDocument) -> (Vec<(usize, SharedDict)>, Vec<String>) {
    let (mut out, mut unreadable) = (Vec::new(), Vec::new());
    let count = match doc.page_count() {
        Ok(c) => c,
        Err(e) => return (out, vec![format!("the page tree ({e})")]),
    };
    for page in 0..count {
        let page_obj = match doc.page_object(page) {
            Ok(p) => p,
            Err(e) => {
                unreadable.push(format!("page {} ({e})", page + 1));
                continue;
            },
        };
        let Some(annots) = page_obj.as_dict().and_then(|d| d.get("Annots")) else {
            continue;
        };
        let annots = resolve(doc, annots);
        let Some(annots) = annots.as_ref().and_then(|a| a.as_array()) else {
            unreadable.push(format!("page {} /Annots", page + 1));
            continue;
        };
        for (i, a) in annots.iter().enumerate() {
            match resolve_dict(doc, a) {
                Some(d) => out.push((page, d)),
                None => unreadable.push(format!("page {} annotation {}", page + 1, i + 1)),
            }
        }
    }
    (out, unreadable)
}

#[cfg(test)]
#[path = "_tests/object_rules__tests.rs"]
mod tests;
