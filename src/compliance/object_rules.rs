//! What the PDF/A, PDF/X and PDF/UA checks read from the objects a document's
//! pages draw with: XObjects, extended graphics states, ICC profiles, font
//! programs and their tables, JPEG 2000 headers, and the operators of every
//! content stream. Each finder walks the resources once
//! ([`super::resources`]) and returns what it found with where it was found;
//! what it could not read is returned too, for the check to report rather
//! than pass.

use std::collections::{HashMap, HashSet};

use crate::document::PdfDocument;
use crate::object::{Object, ObjectRef};

use super::resources::{resolve_dict, ResourceWalk};

type Dict = HashMap<String, Object>;

fn resolve(doc: &PdfDocument, obj: &Object) -> Option<Object> {
    match obj {
        Object::Reference(r) => doc.load_object(*r).ok(),
        other => Some(other.clone()),
    }
}

/// The entries of a resource category (`/XObject`, `/ExtGState`, ...) of a
/// scope, sorted by name so findings come out in a stable order.
fn category(doc: &PdfDocument, resources: &Dict, key: &str) -> Vec<(String, Object)> {
    let mut v: Vec<(String, Object)> = resources
        .get(key)
        .and_then(|c| resolve_dict(doc, c))
        .map(|m| m.into_iter().collect())
        .unwrap_or_default();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// One XObject of a resource dictionary.
pub(crate) struct XObjectUse {
    /// e.g. "page 2 / XObject Im1".
    pub location: String,
    pub dict: Dict,
    /// The stream, for a check that reads its data.
    pub stream: Object,
}

/// The names any of the walk's content paints with `Do`, or `None` when the
/// walk read no content (then every named XObject counts as drawn). One set
/// for the whole walk: a form or appearance without `/Resources` paints
/// from its page's, so a name drawn in one scope may be resolved in another.
fn drawn_names(walk: &ResourceWalk) -> Option<HashSet<String>> {
    use crate::content::operators::Operator;
    if walk.scopes.iter().all(|s| s.content.is_empty()) {
        return None;
    }
    let mut names = HashSet::new();
    for data in walk.scopes.iter().flat_map(|s| &s.content) {
        // A stream that does not parse is reported by `operator_uses`; then
        // every XObject counts as drawn.
        let Ok(ops) = crate::content::parser::parse_content_stream(data) else {
            return None;
        };
        for op in ops {
            if let Operator::Do { name } = op {
                names.insert(name);
            }
        }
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
    for scope in &walk.scopes {
        for (name, obj) in category(doc, &scope.resources, "XObject") {
            if drawn.as_ref().is_some_and(|d| !d.contains(&name)) {
                continue;
            }
            if let Object::Reference(r) = obj {
                if !seen.insert(r) {
                    continue;
                }
            }
            let Some(stream @ Object::Stream { .. }) = resolve(doc, &obj) else {
                continue;
            };
            let Object::Stream { dict, .. } = &stream else {
                continue;
            };
            out.push(XObjectUse {
                location: format!("{} / XObject {name}", scope.location),
                dict: dict.clone(),
                stream: stream.clone(),
            });
        }
    }
    out
}

/// Every extended graphics state the walk's resource dictionaries name, each
/// once, with where it was found.
pub(crate) fn ext_gstates(doc: &PdfDocument, walk: &ResourceWalk) -> Vec<(String, Dict)> {
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut out = Vec::new();
    for scope in &walk.scopes {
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
    for scope in &walk.scopes {
        for (name, cs) in category(doc, &scope.resources, "ColorSpace") {
            out.push((format!("{} / colour space {name}", scope.location), cs));
        }
        for (name, obj) in category(doc, &scope.resources, "XObject") {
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
        for (name, obj) in category(doc, &scope.resources, "Shading") {
            if let Some(cs) = resolve_dict(doc, &obj).and_then(|d| d.get("ColorSpace").cloned()) {
                out.push((format!("{} / shading {name}", scope.location), cs));
            }
        }
        for (name, obj) in category(doc, &scope.resources, "Pattern") {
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
    out: &mut Vec<Object>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    let Some(Object::Array(parts)) = resolve(doc, space) else {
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
                match resolve(doc, stream) {
                    Some(s @ Object::Stream { .. }) => out.push(s),
                    _ => out.push(Object::Null),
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
    pub font: Dict,
    /// The Type 0 font a CIDFont was reached through.
    pub parent: Option<Dict>,
    pub descriptor: Option<Dict>,
    /// The `/FontFile*` key and its stream.
    pub program: Option<(&'static str, Object)>,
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
    for scope in &walk.scopes {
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

fn font_use(doc: &PdfDocument, location: String, font: Dict, parent: Option<Dict>) -> FontUse {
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

/// Every place in the walk's content streams where operator `name` is used,
/// once per content stream, and the places whose content could not be
/// parsed.
pub(crate) fn operator_uses(walk: &ResourceWalk, name: &str) -> (Vec<String>, Vec<String>) {
    use crate::content::operators::Operator;
    let (mut found, mut unreadable) = (Vec::new(), Vec::new());
    for scope in &walk.scopes {
        for data in &scope.content {
            match crate::content::parser::parse_content_stream(data) {
                Ok(ops) => {
                    if ops
                        .iter()
                        .any(|op| matches!(op, Operator::Other { name: n, .. } if n == name))
                    {
                        found.push(scope.location.clone());
                    }
                },
                Err(e) => unreadable.push(format!("{} content ({e})", scope.location)),
            }
        }
    }
    (found, unreadable)
}

/// The dictionary of every inline image (`BI ... ID ... EI`) in the walk's
/// content, with where it was found.
pub(crate) fn inline_images(walk: &ResourceWalk) -> Vec<(String, Dict)> {
    use crate::content::operators::Operator;
    let mut out = Vec::new();
    for scope in &walk.scopes {
        for data in &scope.content {
            let Ok(ops) = crate::content::parser::parse_content_stream(data) else {
                continue;
            };
            for op in ops {
                if let Operator::InlineImage { dict, .. } = op {
                    out.push((scope.location.clone(), (*dict).clone()));
                }
            }
        }
    }
    out
}

/// Every annotation dictionary of every page, with its page index; an
/// annotation that cannot be read is returned as a place.
pub(crate) fn annotations(doc: &PdfDocument) -> (Vec<(usize, Dict)>, Vec<String>) {
    let (mut out, mut unreadable) = (Vec::new(), Vec::new());
    let count = match doc.page_count() {
        Ok(c) => c,
        Err(e) => return (out, vec![format!("the page tree ({e})")]),
    };
    for page in 0..count {
        let page_obj = match doc.get_page(page) {
            Ok(p) => p,
            Err(e) => {
                unreadable.push(format!("page {} ({e})", page + 1));
                continue;
            },
        };
        let Some(annots) = page_obj.as_dict().and_then(|d| d.get("Annots")) else {
            continue;
        };
        let Some(Object::Array(annots)) = resolve(doc, annots) else {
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
mod tests {
    use super::*;

    fn icc(len: usize, class: &[u8; 4], space: &[u8; 4], major: u8) -> Vec<u8> {
        let mut d = vec![0u8; len];
        d[0..4].copy_from_slice(&(len as u32).to_be_bytes());
        d[8] = major;
        d[9] = 0x20;
        d[12..16].copy_from_slice(class);
        d[16..20].copy_from_slice(space);
        d[36..40].copy_from_slice(b"acsp");
        d
    }

    #[test]
    fn test_icc_header_reads_version_class_and_space() {
        let h = icc_header(&icc(132, b"mntr", b"RGB ", 2)).unwrap();
        assert_eq!((h.major, h.minor), (2, 2));
        assert_eq!(&h.class, b"mntr");
        assert_eq!(icc_components(&h.colour_space), Some(3));
    }

    #[test]
    fn test_icc_header_rejects_data_without_signature_or_short() {
        assert!(icc_header(&[0u8; 64]).is_err());
        let mut d = icc(132, b"mntr", b"RGB ", 2);
        d[36..40].copy_from_slice(b"xxxx");
        assert!(icc_header(&d).is_err());
        let mut d = icc(132, b"mntr", b"RGB ", 2);
        d[0..4].copy_from_slice(&1000u32.to_be_bytes());
        assert!(icc_header(&d).is_err(), "declared size past the data");
    }

    fn sfnt(tags: &[&[u8; 4]]) -> Vec<u8> {
        let mut d = vec![0, 1, 0, 0];
        d.extend_from_slice(&(tags.len() as u16).to_be_bytes());
        d.extend_from_slice(&[0; 6]);
        for t in tags {
            d.extend_from_slice(*t);
            d.extend_from_slice(&[0; 12]);
        }
        d
    }

    #[test]
    fn test_sfnt_tables_lists_the_directory() {
        let tags = sfnt_tables(&sfnt(&[b"head", b"glyf"])).unwrap();
        assert_eq!(tags, vec![*b"head", *b"glyf"]);
        assert!(sfnt_tables(b"%!PS-AdobeFont").is_none());
    }

    #[test]
    fn test_cmap_encodings_reads_subtable_records() {
        let mut d = sfnt(&[b"cmap"]);
        let cmap_at = d.len() as u32;
        d[12 + 8..12 + 12].copy_from_slice(&cmap_at.to_be_bytes());
        d.extend_from_slice(&[0, 0, 0, 2, 0, 3, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(cmap_encodings(&d), Some(vec![(3, 1), (1, 0)]));
        assert_eq!(cmap_encodings(&sfnt(&[b"head"])), None);
    }

    #[test]
    fn test_jpx_header_reads_the_image_header_and_colour_boxes() {
        // ihdr: HEIGHT, WIDTH, NC=2, BPC=7, C, UnkC, IPR.
        let ihdr = [
            0, 0, 0, 22, b'i', b'h', b'd', b'r', 0, 0, 0, 8, 0, 0, 0, 8, 0, 2, 7, 7, 0, 0,
        ];
        let colr = [0, 0, 0, 15, b'c', b'o', b'l', b'r', 1, 0, 0, 0, 0, 0, 16];
        let mut jp2h = vec![
            0,
            0,
            0,
            (8 + ihdr.len() + colr.len()) as u8,
            b'j',
            b'p',
            b'2',
            b'h',
        ];
        jp2h.extend_from_slice(&ihdr);
        jp2h.extend_from_slice(&colr);
        let mut d = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
        d.extend_from_slice(&jp2h);
        let h = jpx_header(&d).unwrap();
        assert_eq!((h.components, h.bpc), (2, 7));
        assert_eq!(h.colour_specs, vec![(1, 0, Some(16))]);
        assert_eq!(jpx_header(b"\xff\x4f\xff\x51"), None);
    }

    #[test]
    fn test_jpx_header_stops_at_a_box_length_past_the_data() {
        // An extended box length near the 64-bit limit ends the walk.
        let mut d = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
        d.extend_from_slice(&[0, 0, 0, 1]);
        d.extend_from_slice(b"jp2h");
        d.extend_from_slice(&(u64::MAX - 4).to_be_bytes());
        d.extend_from_slice(&[0; 16]);
        assert_eq!(jpx_header(&d), None);
        let mut d = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
        d.extend_from_slice(&u32::MAX.to_be_bytes());
        d.extend_from_slice(b"jp2h");
        assert_eq!(jpx_header(&d), None);
    }
}
