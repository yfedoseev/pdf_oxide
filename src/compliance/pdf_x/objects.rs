//! PDF/X checks on the objects the pages draw with, the print-production
//! annotations and page separation, and the font programs.
//!
//! ISO 15930 restricts a print exchange file to content a press reproduces
//! the same way everywhere: no PostScript, no proxies for images held
//! elsewhere (OPI), no alternate images, no device-dependent transfer
//! functions or halftones beyond types 1 and 5, no pre-separated pages, and
//! every glyph a subset font draws present in its program. Each finding
//! names the part of ISO 15930 or the ISO 32000-1 structure it rests on.
//! What a check could not read is reported, and a rule that could not be
//! evaluated on a document is added to its unchecked rules.

use std::collections::{HashMap, HashSet};

use super::types::{PdfXLevel, XComplianceError, XErrorCode, XValidationResult};
use crate::compliance::object_rules;
use crate::compliance::resources::{resolve_dict, walk_resources_with, ResourceWalk};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::{Object, ObjectRef};

type Dict = HashMap<String, Object>;

fn resolve(doc: &PdfDocument, obj: &Object) -> Option<Object> {
    match obj {
        Object::Reference(r) => doc.load_object(*r).ok(),
        other => Some(other.clone()),
    }
}

fn unreadable(result: &mut XValidationResult, place: &str, what: &str) {
    result.add_error(XComplianceError::new(
        XErrorCode::UnreadableContent,
        format!("{place} could not be read; its {what} were not checked"),
    ));
}

/// Mark `rule` as not evaluated on this document.
fn not_evaluated(result: &mut XValidationResult, rule: &str) {
    if !result.unchecked_rules.iter().any(|r| r == rule) {
        result.unchecked_rules.push(rule.to_string());
    }
}

/// Run every object check of this module.
pub(crate) fn validate_objects(
    level: PdfXLevel,
    document: &PdfDocument,
    result: &mut XValidationResult,
) -> Result<()> {
    let walk = walk_resources_with(document, true);
    for place in &walk.unreadable {
        unreadable(result, place, "XObjects, graphics states and fonts");
    }
    check_xobjects(level, document, &walk, result);
    check_ext_gstates(document, &walk, result);
    check_colour_spaces(level, document, &walk, result);
    check_fonts(document, &walk, result);
    check_external_streams(document, result);
    check_embedded_files(level, document, result)?;
    check_pages_and_annotations(document, result)?;
    Ok(())
}

/// Images carry no `/Alternates` and no `/OPI`; forms no `/OPI`, no
/// PostScript (`/Subtype2 /PS`, `/PS`), no `/Ref` except where PDF/X-5g and
/// -5pg admit reference XObjects; no PostScript XObject and no `PS`
/// operator. A form has the `/BBox` and form type 1 ISO 32000-1 §8.10.2
/// (Table 95) requires.
fn check_xobjects(
    level: PdfXLevel,
    document: &PdfDocument,
    walk: &ResourceWalk,
    result: &mut XValidationResult,
) {
    for x in object_rules::xobjects(document, walk) {
        let at = &x.location;
        let subtype = x
            .dict
            .get("Subtype")
            .and_then(Object::as_name)
            .unwrap_or("");
        if x.dict.contains_key("OPI") {
            result.add_error(XComplianceError::new(
                XErrorCode::OpiNotAllowed,
                format!("{at} carries /OPI, a proxy for content held outside the file"),
            ));
        }
        match subtype {
            "Image" => {
                if x.dict.contains_key("Alternates") {
                    result.add_error(XComplianceError::new(
                        XErrorCode::AlternateImageNotAllowed,
                        format!("image {at} has /Alternates"),
                    ));
                }
            },
            "PS" => result.add_error(XComplianceError::new(
                XErrorCode::PostScriptXObjectNotAllowed,
                format!("{at} is a PostScript XObject"),
            )),
            "Form" => {
                let ps2 = x.dict.get("Subtype2").and_then(Object::as_name) == Some("PS");
                if ps2 || x.dict.contains_key("PS") {
                    result.add_error(XComplianceError::new(
                        XErrorCode::PostScriptXObjectNotAllowed,
                        format!("form {at} carries PostScript"),
                    ));
                }
                if x.dict.contains_key("Ref") && !level.allows_external_graphics() {
                    result.add_error(XComplianceError::new(
                        XErrorCode::ReferenceXObjectNotAllowed,
                        format!(
                            "form {at} is a reference XObject (/Ref), which {level} does not admit"
                        ),
                    ));
                }
                let bbox_ok = match x.dict.get("BBox").and_then(|b| resolve(document, b)) {
                    Some(Object::Array(b)) => {
                        b.len() == 4
                            && b.iter()
                                .all(|v| matches!(v, Object::Integer(_) | Object::Real(_)))
                    },
                    _ => false,
                };
                let form_type = x
                    .dict
                    .get("FormType")
                    .and_then(Object::as_integer)
                    .unwrap_or(1);
                if !bbox_ok || form_type != 1 {
                    result.add_error(XComplianceError::new(
                        XErrorCode::FormXObjectInvalid,
                        format!(
                            "form {at} {} (ISO 32000-1 §8.10.2: a /BBox of four numbers, \
                             /FormType 1)",
                            if bbox_ok {
                                "has another /FormType"
                            } else {
                                "has no valid /BBox"
                            }
                        ),
                    ));
                }
            },
            _ => {},
        }
    }
    let (ps, unparsed) = object_rules::operator_uses(walk, "PS");
    for place in unparsed {
        unreadable(result, &place, "operators");
    }
    for place in ps {
        result.add_error(XComplianceError::new(
            XErrorCode::PostScriptXObjectNotAllowed,
            format!("{place} uses the PS operator"),
        ));
    }
}

/// An extended graphics state sets no transfer function (`/TR`, or a `/TR2`
/// other than `/Default`), and its halftone (`/HT`) is `/Default` or of
/// type 1 or 5 — a type 5 one of type 1 components — without a
/// `/HalftoneName`.
fn check_ext_gstates(document: &PdfDocument, walk: &ResourceWalk, result: &mut XValidationResult) {
    for (at, gs) in object_rules::ext_gstates(document, walk) {
        if gs.contains_key("TR") {
            result.add_error(XComplianceError::new(
                XErrorCode::TransferFunctionNotAllowed,
                format!("{at} sets a transfer function (/TR)"),
            ));
        }
        if let Some(tr2) = gs.get("TR2") {
            if tr2.as_name() != Some("Default") {
                result.add_error(XComplianceError::new(
                    XErrorCode::TransferFunctionNotAllowed,
                    format!("{at} sets /TR2 to other than /Default"),
                ));
            }
        }
        let Some(ht) = gs.get("HT") else { continue };
        if ht.as_name() == Some("Default") {
            continue;
        }
        let Some(ht) = resolve_dict(document, ht) else {
            result.add_error(XComplianceError::new(
                XErrorCode::HalftoneTypeNotAllowed,
                format!("{at} has a /HT that is neither /Default nor a halftone"),
            ));
            continue;
        };
        if let Some(problem) = halftone_problem(document, &ht, true) {
            result.add_error(XComplianceError::new(
                XErrorCode::HalftoneTypeNotAllowed,
                format!("{at}: {problem}"),
            ));
        }
    }
}

fn halftone_problem(document: &PdfDocument, ht: &Dict, top: bool) -> Option<String> {
    if ht.contains_key("HalftoneName") {
        return Some("the halftone has a /HalftoneName".to_string());
    }
    match ht.get("HalftoneType").and_then(Object::as_integer) {
        Some(1) => None,
        Some(5) if top => {
            let mut keys: Vec<&String> = ht.keys().collect();
            keys.sort();
            for k in keys {
                if matches!(k.as_str(), "Type" | "HalftoneType" | "HalftoneName") {
                    continue;
                }
                if let Some(component) = resolve_dict(document, &ht[k]) {
                    if let Some(p) = halftone_problem(document, &component, false) {
                        return Some(format!("component /{k} of the type 5 halftone: {p}"));
                    }
                }
            }
            None
        },
        Some(t) => Some(format!("the halftone is of type {t}, not 1 or 5")),
        None => Some("the halftone has no /HalftoneType".to_string()),
    }
}

/// PDF/X-1a admits no CIE-based Lab colour; and a DeviceN colour space is
/// well formed (ISO 32000-1 §8.6.6.5): a non-empty array of at most 32
/// distinct colorant names (Annex C), an alternate space and a tint
/// transform, and — for an `NChannel` space — an entry in `/Colorants` for
/// each spot colorant.
fn check_colour_spaces(
    level: PdfXLevel,
    document: &PdfDocument,
    walk: &ResourceWalk,
    result: &mut XValidationResult,
) {
    if !level.allows_rgb() {
        let (uses, _) = crate::compliance::colour_use::colour_uses(document);
        let mut reported = HashSet::new();
        for u in uses {
            if u.family == crate::compliance::colour_use::Family::Lab
                && reported.insert((u.location.clone(), u.how.clone()))
            {
                result.add_error(XComplianceError::new(
                    XErrorCode::LabColorNotAllowed,
                    format!("Lab colour ({}, {}) is not allowed in {level}", u.how, u.location),
                ));
            }
        }
    }
    let mut seen = HashSet::new();
    for (at, space) in object_rules::colour_spaces(document, walk) {
        if let Object::Reference(r) = space {
            if !seen.insert(r) {
                continue;
            }
        }
        let mut spaces = Vec::new();
        devicen_spaces(document, &space, &mut spaces, 0);
        for parts in spaces {
            if let Some(problem) = devicen_problem(document, &parts) {
                result.add_error(XComplianceError::new(
                    XErrorCode::DeviceNInvalid,
                    format!("the DeviceN space of {at} {problem}"),
                ));
            }
        }
    }
}

/// The DeviceN arrays a colour space is or holds (as an Indexed base or a
/// Pattern's underlying space).
fn devicen_spaces(
    document: &PdfDocument,
    space: &Object,
    out: &mut Vec<Vec<Object>>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    let Some(Object::Array(parts)) = resolve(document, space) else {
        return;
    };
    match parts.first().and_then(Object::as_name) {
        Some("DeviceN") => out.push(parts),
        Some("Indexed") | Some("Pattern") => {
            if let Some(base) = parts.get(1) {
                devicen_spaces(document, base, out, depth + 1);
            }
        },
        _ => {},
    }
}

fn devicen_problem(document: &PdfDocument, parts: &[Object]) -> Option<String> {
    if parts.len() < 4 {
        return Some("has fewer than its names, alternate space and tint transform".to_string());
    }
    let Some(Object::Array(names)) = resolve(document, &parts[1]) else {
        return Some("has no array of colorant names".to_string());
    };
    let names: Vec<&str> = names.iter().filter_map(Object::as_name).collect();
    if names.is_empty() {
        return Some("names no colorant".to_string());
    }
    if names.len() > 32 {
        return Some(format!("names {} colorants, more than 32", names.len()));
    }
    let mut distinct = HashSet::new();
    if let Some(dup) = names
        .iter()
        .find(|n| **n != "None" && !distinct.insert(**n))
    {
        return Some(format!("names colorant /{dup} twice"));
    }
    if !matches!(
        resolve(document, &parts[3]),
        Some(Object::Dictionary(_) | Object::Stream { .. })
    ) {
        return Some("has no tint transform function".to_string());
    }
    let attributes = parts.get(4).and_then(|a| resolve_dict(document, a));
    if let Some(attrs) = attributes {
        if attrs.get("Subtype").and_then(Object::as_name) == Some("NChannel") {
            let colorants = attrs
                .get("Colorants")
                .and_then(|c| resolve_dict(document, c))
                .unwrap_or_default();
            let process = attrs
                .get("Process")
                .and_then(|p| resolve_dict(document, p))
                .and_then(|p| p.get("Components").and_then(|c| resolve(document, c)))
                .and_then(|c| c.as_array().cloned())
                .unwrap_or_default();
            let process: HashSet<&str> = process.iter().filter_map(Object::as_name).collect();
            if let Some(spot) = names
                .iter()
                .find(|n| **n != "None" && !process.contains(**n) && !colorants.contains_key(**n))
            {
                return Some(format!(
                    "is an NChannel space whose spot colorant /{spot} has no /Colorants entry"
                ));
            }
        }
    }
    None
}

fn is_subset(base: &str) -> bool {
    let b = base.as_bytes();
    b.len() > 7 && b[6] == b'+' && b[..6].iter().all(u8::is_ascii_uppercase)
}

/// A simple font has the `/FirstChar`, `/LastChar` and `/Widths` ISO 32000-1
/// §9.6.2.1 (Table 111) requires of an embedded font, `/Widths` holding
/// `LastChar - FirstChar + 1` entries; and a subset font's program holds
/// every glyph the content draws with it.
fn check_fonts(document: &PdfDocument, walk: &ResourceWalk, result: &mut XValidationResult) {
    let (fonts, unread) = object_rules::fonts(document, walk);
    for place in unread {
        unreadable(result, &place, "widths and glyphs");
    }
    for f in &fonts {
        if f.parent.is_some() {
            continue;
        }
        if matches!(f.subtype(), "Type1" | "MMType1" | "TrueType" | "Type3") {
            let first = f.font.get("FirstChar").and_then(Object::as_integer);
            let last = f.font.get("LastChar").and_then(Object::as_integer);
            let widths = f
                .font
                .get("Widths")
                .and_then(|w| resolve(document, w))
                .and_then(|w| w.as_array().map(Vec::len));
            let problem = match (first, last, widths) {
                (Some(a), Some(b), Some(n)) if b >= a && (b - a + 1) as usize == n => None,
                (Some(a), Some(b), Some(n)) => {
                    Some(format!("has {n} /Widths for codes {a} to {b}"))
                },
                _ => Some("lacks /FirstChar, /LastChar or /Widths".to_string()),
            };
            if let Some(p) = problem {
                result.add_error(XComplianceError::new(
                    XErrorCode::FontMissingWidths,
                    format!("font {} ({}) {p}", f.base_font(), f.location),
                ));
            }
        }
    }
    check_subsets(document, walk, result);
}

/// The codes each font is drawn with, by font object.
fn codes_by_font(
    document: &PdfDocument,
    walk: &ResourceWalk,
) -> HashMap<ObjectRef, HashSet<Vec<u8>>> {
    use crate::content::operators::{Operator, TextElement};
    let mut out: HashMap<ObjectRef, HashSet<Vec<u8>>> = HashMap::new();
    for scope in &walk.scopes {
        let fonts = scope
            .resources
            .get("Font")
            .and_then(|f| resolve_dict(document, f))
            .unwrap_or_default();
        for data in &scope.content {
            let Ok(ops) = crate::content::parser::parse_content_stream(data) else {
                continue;
            };
            let mut current: Option<ObjectRef> = None;
            for op in &ops {
                let shown: Vec<&[u8]> = match op {
                    Operator::Tf { font, .. } => {
                        current = fonts.get(font).and_then(Object::as_reference);
                        continue;
                    },
                    Operator::Tj { text } | Operator::Quote { text } => vec![text.as_slice()],
                    Operator::DoubleQuote { text, .. } => vec![text.as_slice()],
                    Operator::TJ { array } => array
                        .iter()
                        .filter_map(|e| match e {
                            TextElement::String(s) => Some(s.as_slice()),
                            TextElement::Offset(_) => None,
                        })
                        .collect(),
                    _ => continue,
                };
                if let Some(r) = current {
                    out.entry(r)
                        .or_default()
                        .extend(shown.into_iter().map(<[u8]>::to_vec));
                }
            }
        }
    }
    out
}

/// Every glyph a subset font draws is in its program. Checked for Type 1
/// programs (by glyph name), TrueType programs (by glyph index: CIDs through
/// `/CIDToGIDMap`, or simple-font codes through the program's `cmap`), and,
/// for any program, against the font's own `/CharSet` or `/CIDSet`. A
/// subset font whose glyphs could not be resolved leaves the rule
/// unevaluated for the document.
fn check_subsets(document: &PdfDocument, walk: &ResourceWalk, result: &mut XValidationResult) {
    const RULE: &str = "FontSubsetIncomplete";
    let codes = codes_by_font(document, walk);
    let mut refs: Vec<&ObjectRef> = codes.keys().collect();
    refs.sort_by_key(|r| (r.id, r.gen));
    for r in refs {
        let Some(font) = resolve_dict(document, &Object::Reference(*r)) else {
            continue;
        };
        let base = font
            .get("BaseFont")
            .and_then(Object::as_name)
            .unwrap_or("")
            .to_string();
        if !is_subset(&base) {
            continue;
        }
        let strings = &codes[r];
        match subset_missing(document, &font, strings) {
            Some(missing) if missing.is_empty() => {},
            Some(missing) => result.add_error(XComplianceError::new(
                XErrorCode::FontSubsetIncomplete,
                format!(
                    "subset font {base} draws glyph(s) its program does not hold: {}",
                    missing.into_iter().take(8).collect::<Vec<_>>().join(", ")
                ),
            )),
            None => {
                result.add_warning(XComplianceError::warning(
                    XErrorCode::FontSubsetIncomplete,
                    format!(
                        "the glyphs subset font {base} draws could not be resolved; not checked"
                    ),
                ));
                not_evaluated(result, RULE);
            },
        }
    }
}

/// The glyphs `strings` draw that the font's program lacks, or `None` when
/// they could not be resolved.
fn subset_missing(
    document: &PdfDocument,
    font: &Dict,
    strings: &HashSet<Vec<u8>>,
) -> Option<Vec<String>> {
    let subtype = font.get("Subtype").and_then(Object::as_name)?;
    let descriptor_of = |f: &Dict| {
        f.get("FontDescriptor")
            .and_then(|d| resolve_dict(document, d))
    };
    let program = |d: &Dict, key: &str| {
        d.get(key)
            .and_then(|s| resolve(document, s))
            .and_then(|s| s.decode_stream_data().ok())
    };
    let mut missing = Vec::new();
    match subtype {
        "Type0" => {
            let encoding = font.get("Encoding").and_then(Object::as_name)?;
            if !matches!(encoding, "Identity-H" | "Identity-V") {
                return None;
            }
            let cid_font = font
                .get("DescendantFonts")
                .and_then(|d| resolve(document, d))
                .and_then(|d| d.as_array().and_then(|a| a.first().cloned()))
                .and_then(|d| resolve_dict(document, &d))?;
            let descriptor = descriptor_of(&cid_font)?;
            let cids: HashSet<u16> = strings
                .iter()
                .flat_map(|s| {
                    s.chunks(2)
                        .filter(|c| c.len() == 2)
                        .map(|c| u16::from_be_bytes([c[0], c[1]]))
                        .collect::<Vec<_>>()
                })
                .collect();
            let cid_set = program(&descriptor, "CIDSet");
            let ttf = (cid_font.get("Subtype").and_then(Object::as_name) == Some("CIDFontType2"))
                .then(|| program(&descriptor, "FontFile2"))
                .flatten();
            if cid_set.is_none() && ttf.is_none() {
                return None;
            }
            let glyphs = match &ttf {
                Some(data) => Some(num_glyphs(data)?),
                None => None,
            };
            let map = match cid_font
                .get("CIDToGIDMap")
                .and_then(|m| resolve(document, m))
            {
                Some(Object::Name(n)) if n == "Identity" => None,
                None => None,
                Some(s @ Object::Stream { .. }) => Some(s.decode_stream_data().ok()?),
                Some(_) => return None,
            };
            let mut sorted: Vec<u16> = cids.into_iter().collect();
            sorted.sort_unstable();
            for cid in sorted {
                if cid == 0 {
                    continue;
                }
                if let Some(set) = &cid_set {
                    let byte = (cid / 8) as usize;
                    let bit = 0x80u8 >> (cid % 8);
                    if set.get(byte).is_none_or(|b| b & bit == 0) {
                        missing.push(format!("CID {cid}"));
                        continue;
                    }
                }
                if let Some(n) = glyphs {
                    let gid = match &map {
                        None => cid,
                        Some(m) => {
                            let at = cid as usize * 2;
                            u16::from_be_bytes([*m.get(at)?, *m.get(at + 1)?])
                        },
                    };
                    if gid == 0 || gid >= n {
                        missing.push(format!("CID {cid}"));
                    }
                }
            }
        },
        "Type1" | "MMType1" | "TrueType" => {
            let descriptor = descriptor_of(font)?;
            let codes: HashSet<u8> = strings.iter().flatten().copied().collect();
            let mut codes: Vec<u8> = codes.into_iter().collect();
            codes.sort_unstable();
            let char_set: Option<HashSet<String>> = descriptor
                .get("CharSet")
                .and_then(|c| c.as_string())
                .map(|s| {
                    String::from_utf8_lossy(s)
                        .split('/')
                        .map(|n| n.trim().to_string())
                        .filter(|n| !n.is_empty())
                        .collect()
                });
            if subtype == "TrueType" {
                let data = program(&descriptor, "FontFile2")?;
                let cmap = crate::fonts::truetype_cmap::TrueTypeCMap::from_font_data(&data).ok()?;
                let n = num_glyphs(&data)?;
                for code in codes {
                    let gid = cmap.code_to_gid(code as u16)?;
                    if gid == 0 || gid >= n {
                        missing.push(format!("code {code}"));
                    }
                }
                return Some(missing);
            }
            let encoding = font.get("Encoding").and_then(|e| resolve(document, e));
            let type1 = program(&descriptor, "FontFile")
                .and_then(|d| crate::fonts::type1_program::Type1Program::parse(&d));
            if char_set.is_none() && type1.is_none() {
                return None;
            }
            for code in codes {
                let name = glyph_name(encoding.as_ref(), type1.as_ref(), code)?;
                let present = match (&char_set, &type1) {
                    (_, Some(t)) => t.has_glyph(&name),
                    (Some(set), None) => set.contains(&name),
                    (None, None) => return None,
                };
                if !present && name != ".notdef" {
                    missing.push(format!("/{name}"));
                }
            }
        },
        _ => return None,
    }
    Some(missing)
}

/// The glyph name a simple font's code selects (ISO 32000-1 §9.6.6.1): a
/// `/Differences` entry, else the base encoding, else the program's own.
fn glyph_name(
    encoding: Option<&Object>,
    program: Option<&crate::fonts::type1_program::Type1Program>,
    code: u8,
) -> Option<String> {
    use crate::fonts::annex_d_names;
    let (base, diffs) = match encoding {
        Some(Object::Name(n)) => (Some(n.as_str()), None),
        Some(Object::Dictionary(d)) => (
            d.get("BaseEncoding").and_then(Object::as_name),
            d.get("Differences").and_then(Object::as_array),
        ),
        _ => (None, None),
    };
    if let Some(diffs) = diffs {
        let mut at: i64 = -1;
        let mut found = None;
        for e in diffs {
            match e {
                Object::Integer(i) => at = *i,
                Object::Name(n) => {
                    if at == code as i64 {
                        found = Some(n.clone());
                    }
                    at += 1;
                },
                _ => {},
            }
        }
        if found.is_some() {
            return found;
        }
    }
    let name = match base {
        Some("WinAnsiEncoding") => annex_d_names::win_ansi(code),
        Some("MacRomanEncoding") => annex_d_names::mac_roman(code),
        Some("StandardEncoding") => annex_d_names::standard(code),
        Some(_) => return None,
        None => {
            let program = program?;
            if program.uses_standard_encoding {
                annex_d_names::standard(code)
            } else {
                return program.builtin_encoding.get(&code).cloned();
            }
        },
    };
    name.map(str::to_string)
}

/// The glyph count of a TrueType program's `maxp` table.
fn num_glyphs(data: &[u8]) -> Option<u16> {
    let count = u16::from_be_bytes(data.get(4..6)?.try_into().ok()?) as usize;
    for i in 0..count {
        let at = 12 + i * 16;
        if data.get(at..at + 4)? == b"maxp" {
            let off = u32::from_be_bytes(data.get(at + 8..at + 12)?.try_into().ok()?) as usize;
            return Some(u16::from_be_bytes(data.get(off + 4..off + 6)?.try_into().ok()?));
        }
    }
    None
}

/// No stream's data is in an external file: no stream dictionary has an
/// `/F`, `/FFilter` or `/FDecodeParms` entry (ISO 32000-1 §7.3.8.2).
fn check_external_streams(document: &PdfDocument, result: &mut XValidationResult) {
    // The objects the cross-reference data lists, not every number up to
    // the trailer's /Size, which the file states and may inflate.
    let mut external = Vec::new();
    for id in document.every_object_id() {
        if let Ok(Object::Stream { dict, .. }) = document.load_object(ObjectRef::new(id, 0)) {
            if ["F", "FFilter", "FDecodeParms"]
                .iter()
                .any(|k| dict.contains_key(*k))
            {
                external.push(format!("{id} 0 R"));
            }
        }
    }
    if !external.is_empty() {
        result.add_error(XComplianceError::new(
            XErrorCode::ExternalContentNotAllowed,
            format!(
                "stream data is held in an external file (/F); used by {}",
                external.join(", ")
            ),
        ));
    }
}

/// PDF/X-1a and PDF/X-3 files embed no files: the names dictionary has no
/// `/EmbeddedFiles` and no page has a FileAttachment annotation. Whether the
/// later parts admit them is not checked; the rule is reported unchecked
/// for them (see [`super::validator::PdfXValidator::unchecked_rules`]).
fn check_embedded_files(
    level: PdfXLevel,
    document: &PdfDocument,
    result: &mut XValidationResult,
) -> Result<()> {
    if !matches!(
        level,
        PdfXLevel::X1a2001 | PdfXLevel::X1a2003 | PdfXLevel::X32002 | PdfXLevel::X32003
    ) {
        return Ok(());
    }
    let catalog = document.catalog()?;
    let names = catalog
        .as_dict()
        .and_then(|c| c.get("Names"))
        .and_then(|n| resolve_dict(document, n));
    if names.is_some_and(|n| n.contains_key("EmbeddedFiles")) {
        result.add_error(XComplianceError::new(
            XErrorCode::EmbeddedFileNotAllowed,
            format!("the names dictionary has /EmbeddedFiles, which {level} does not admit"),
        ));
    }
    let (annots, _) = object_rules::annotations(document);
    for (page, a) in annots {
        if a.get("Subtype").and_then(Object::as_name) == Some("FileAttachment") {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::EmbeddedFileNotAllowed,
                    format!(
                        "a FileAttachment annotation embeds a file, which {level} does not admit"
                    ),
                )
                .with_page(page),
            );
        }
    }
    Ok(())
}

/// A page is composite, not pre-separated: it has no `/SeparationInfo`
/// (ISO 32000-1 §14.11.4). A printer's mark annotation has a normal
/// appearance (§14.11.3). A trap network annotation (§14.11.6, Table 367)
/// has `/LastModified`, or both `/Version` and `/AnnotStates`; has a normal
/// appearance; and is its page's only one and the last of its `/Annots`.
fn check_pages_and_annotations(
    document: &PdfDocument,
    result: &mut XValidationResult,
) -> Result<()> {
    for page in 0..document.page_count()? {
        let Ok(Object::Dictionary(dict)) = document.get_page(page) else {
            continue;
        };
        if dict.contains_key("SeparationInfo") {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::PreseparatedNotAllowed,
                    "the page is a pre-separated page (/SeparationInfo)",
                )
                .with_page(page),
            );
        }
        let Some(Object::Array(annots)) = dict.get("Annots").and_then(|a| resolve(document, a))
        else {
            continue;
        };
        let resolved: Vec<Dict> = annots
            .iter()
            .filter_map(|a| resolve_dict(document, a))
            .collect();
        let traps: Vec<usize> = resolved
            .iter()
            .enumerate()
            .filter(|(_, a)| a.get("Subtype").and_then(Object::as_name) == Some("TrapNet"))
            .map(|(i, _)| i)
            .collect();
        let has_normal = |a: &Dict| {
            a.get("AP")
                .and_then(|ap| resolve_dict(document, ap))
                .is_some_and(|ap| ap.contains_key("N"))
        };
        for a in &resolved {
            if a.get("Subtype").and_then(Object::as_name) == Some("PrinterMark") && !has_normal(a) {
                result.add_error(
                    XComplianceError::new(
                        XErrorCode::PrinterMarkInvalid,
                        "a printer's mark annotation has no normal appearance",
                    )
                    .with_page(page),
                );
            }
        }
        if traps.len() > 1 {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::TrapNetInvalid,
                    format!("the page has {} trap network annotations, not one", traps.len()),
                )
                .with_page(page),
            );
        }
        for &i in &traps {
            let a = &resolved[i];
            let mut problems = Vec::new();
            if i + 1 != resolved.len() {
                problems.push("is not the last annotation of the page");
            }
            let (version, states) = (a.contains_key("Version"), a.contains_key("AnnotStates"));
            if version != states {
                problems.push("has one of /Version and /AnnotStates without the other");
            } else if !version && !a.contains_key("LastModified") {
                problems.push("has neither /LastModified nor /Version and /AnnotStates");
            }
            if !has_normal(a) {
                problems.push("has no normal appearance");
            }
            for p in problems {
                result.add_error(
                    XComplianceError::new(
                        XErrorCode::TrapNetInvalid,
                        format!("a trap network annotation {p}"),
                    )
                    .with_page(page),
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_subset_font_name_has_a_six_letter_tag() {
        assert!(is_subset("ABCDEF+Body"));
        assert!(!is_subset("Body"));
        assert!(!is_subset("abcdef+Body"));
    }

    #[test]
    fn test_glyph_name_prefers_differences_over_the_base_encoding() {
        let mut d = Dict::new();
        d.insert("BaseEncoding".into(), Object::Name("WinAnsiEncoding".into()));
        d.insert(
            "Differences".into(),
            Object::Array(vec![Object::Integer(65), Object::Name("alpha".into())]),
        );
        let enc = Object::Dictionary(d);
        assert_eq!(glyph_name(Some(&enc), None, 65).as_deref(), Some("alpha"));
        assert_eq!(glyph_name(Some(&enc), None, 66).as_deref(), Some("B"));
        assert_eq!(glyph_name(None, None, 66), None, "no program: its encoding is unknown");
    }
}
