//! PDF/A checks on the objects the pages draw with and on the document's
//! actions: font programs and their encodings, ICC profiles, image and form
//! XObjects, PostScript, reference XObjects, and actions.
//!
//! Clause numbers are those of ISO 19005-1 for part 1 and ISO 19005-2 for
//! parts 2 and 3 (part 3 takes part 2's clauses and adds §6.8).

use std::collections::{HashMap, HashSet};

use super::object_rules::{self, FontUse};
use super::resources::{resolve_dict, walk_resources, walk_resources_with};
use super::types::{ComplianceError, ErrorCode, PdfALevel, PdfAPart, ValidationResult};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::{Object, ObjectRef};

type Dict = HashMap<String, Object>;

fn part1(level: PdfALevel) -> bool {
    level.part() == PdfAPart::Part1
}

/// The clause of part 1, or of part 2 for parts 2 and 3.
fn clause(level: PdfALevel, in_part1: &str, in_part2: &str) -> String {
    if part1(level) { in_part1 } else { in_part2 }.to_string()
}

fn unreadable(place: &str, what: &str) -> ComplianceError {
    ComplianceError::new(
        ErrorCode::UnreadableContent,
        format!("{place} could not be read; its {what} were not checked"),
    )
}

/// The CMaps ISO 32000-1 §9.7.5.2 (Table 118) predefines: a Type 0 font may
/// name one of these without embedding it; any other CMap is embedded.
pub(crate) const PREDEFINED_CMAPS: &[&str] = &[
    "GB-EUC-H",
    "GB-EUC-V",
    "GBpc-EUC-H",
    "GBpc-EUC-V",
    "GBK-EUC-H",
    "GBK-EUC-V",
    "GBKp-EUC-H",
    "GBKp-EUC-V",
    "GBK2K-H",
    "GBK2K-V",
    "UniGB-UCS2-H",
    "UniGB-UCS2-V",
    "UniGB-UTF16-H",
    "UniGB-UTF16-V",
    "B5pc-H",
    "B5pc-V",
    "HKscs-B5-H",
    "HKscs-B5-V",
    "ETen-B5-H",
    "ETen-B5-V",
    "ETenms-B5-H",
    "ETenms-B5-V",
    "CNS-EUC-H",
    "CNS-EUC-V",
    "UniCNS-UCS2-H",
    "UniCNS-UCS2-V",
    "UniCNS-UTF16-H",
    "UniCNS-UTF16-V",
    "83pv-RKSJ-H",
    "90ms-RKSJ-H",
    "90ms-RKSJ-V",
    "90msp-RKSJ-H",
    "90msp-RKSJ-V",
    "90pv-RKSJ-H",
    "Add-RKSJ-H",
    "Add-RKSJ-V",
    "EUC-H",
    "EUC-V",
    "Ext-RKSJ-H",
    "Ext-RKSJ-V",
    "H",
    "V",
    "UniJIS-UCS2-H",
    "UniJIS-UCS2-V",
    "UniJIS-UCS2-HW-H",
    "UniJIS-UCS2-HW-V",
    "UniJIS-UTF16-H",
    "UniJIS-UTF16-V",
    "KSC-EUC-H",
    "KSC-EUC-V",
    "KSCms-UHC-H",
    "KSCms-UHC-V",
    "KSCms-UHC-HW-H",
    "KSCms-UHC-HW-V",
    "KSCpc-EUC-H",
    "UniKS-UCS2-H",
    "UniKS-UCS2-V",
    "UniKS-UTF16-H",
    "UniKS-UTF16-V",
    "Identity-H",
    "Identity-V",
];

/// Embedded font programs hold the tables their font type needs, and
/// TrueType and composite fonts use the encodings PDF/A permits.
///
/// Tables (ISO 32000-1 §9.9, Table 126, which embedded programs must
/// conform to under ISO 19005-1 §6.3.4 and ISO 19005-2 §6.2.11.4.1): a TrueType
/// program, and an OpenType one with glyph outlines, holds `head`, `hhea`,
/// `hmtx`, `loca`, `maxp` and `glyf`; one used by a simple font also a
/// `cmap`; an OpenType program with CFF outlines a `cmap`.
///
/// Encodings: a non-symbolic TrueType font names MacRomanEncoding or
/// WinAnsiEncoding, directly or as `/BaseEncoding`, and in parts 2 and 3 a
/// `/Differences` array only of Adobe Glyph List names over a program with a
/// (3,1) `cmap`; a symbolic one has no `/Encoding`, and its program's `cmap`
/// has exactly one subtable or (parts 2 and 3) a (3,0) one (ISO 19005-1
/// §6.3.7, ISO 19005-2 §6.2.11.6). A Type 0 font names a CMap Table 118
/// predefines, or embeds it with the `/WMode` its dictionary states (ISO
/// 19005-1 §6.3.3.3, ISO 19005-2 §6.2.11.3.3).
pub fn validate_font_programs(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    let walk = walk_resources(document);
    for place in &walk.unreadable {
        result.add_error(unreadable(place, "font programs"));
    }
    let (fonts, unreadable_fonts) = object_rules::fonts(document, &walk);
    for place in &unreadable_fonts {
        result.add_error(unreadable(place, "font programs"));
    }
    for font in &fonts {
        check_tables(font, level, result);
        check_truetype_encoding(document, font, level, result);
        check_cmap(document, font, level, result);
    }
    Ok(())
}

fn program_data(font: &FontUse) -> Option<std::result::Result<Vec<u8>, String>> {
    let (_, stream) = font.program.as_ref()?;
    Some(stream.decode_stream_data().map_err(|e| e.to_string()))
}

fn check_tables(font: &FontUse, level: PdfALevel, result: &mut ValidationResult) {
    let Some((key, stream)) = &font.program else {
        return;
    };
    let subtype3 = match stream {
        Object::Stream { dict, .. } => dict.get("Subtype").and_then(Object::as_name),
        _ => None,
    };
    let sfnt = *key == "FontFile2" || (*key == "FontFile3" && subtype3 == Some("OpenType"));
    if !sfnt {
        return;
    }
    let base = font.base_font().to_string();
    let data = match program_data(font) {
        Some(Ok(d)) => d,
        Some(Err(e)) => {
            result.add_error(unreadable(
                &format!("the font program of {base} ({}): {e}", font.location),
                "tables",
            ));
            return;
        },
        None => return,
    };
    let at = clause(level, "6.3.4", "6.2.11.4.1");
    let Some(tags) = object_rules::sfnt_tables(&data) else {
        result.add_error(
            ComplianceError::new(
                ErrorCode::FontMissingTables,
                format!(
                    "the {key} program of font {base} ({}) has no TrueType/OpenType table \
                     directory",
                    font.location
                ),
            )
            .with_location(&base)
            .with_clause(at),
        );
        return;
    };
    let has = |t: &[u8; 4]| tags.contains(t);
    let simple = font.parent.is_none() && font.subtype() == "TrueType";
    let mut required: Vec<&[u8; 4]> = Vec::new();
    if has(b"glyf") || *key == "FontFile2" {
        // A CIDFont takes its widths from /W, not hhea and hmtx, and its glyph
        // mapping from /CIDToGIDMap, not cmap; §9.9 requires those tables only
        // where the original font had them, which a file cannot show.
        required.extend([b"head", b"loca", b"maxp", b"glyf"]);
        if simple {
            required.extend([b"hhea", b"hmtx", b"cmap"]);
        }
    } else if has(b"CFF ") {
        required.push(b"cmap");
    } else {
        required.extend([b"glyf"]);
    }
    let missing: Vec<String> = required
        .into_iter()
        .filter(|t| !has(t))
        .map(|t| String::from_utf8_lossy(t).trim_end().to_string())
        .collect();
    if !missing.is_empty() {
        result.add_error(
            ComplianceError::new(
                ErrorCode::FontMissingTables,
                format!(
                    "the {key} program of font {base} ({}) lacks the table(s) {}",
                    font.location,
                    missing.join(", ")
                ),
            )
            .with_location(&base)
            .with_clause(at),
        );
    }
}

fn check_truetype_encoding(
    document: &PdfDocument,
    font: &FontUse,
    level: PdfALevel,
    result: &mut ValidationResult,
) {
    if font.parent.is_some() || font.subtype() != "TrueType" {
        return;
    }
    let base = font.base_font().to_string();
    let at = clause(level, "6.3.7", "6.2.11.6");
    let symbolic = font.flags() & 4 != 0;
    let encoding = font.font.get("Encoding").and_then(|e| match e {
        Object::Reference(r) => document.load_object(*r).ok(),
        other => Some(other.clone()),
    });
    let error = |message: String| {
        ComplianceError::new(ErrorCode::FontInvalidEncoding, message)
            .with_location(&base)
            .with_clause(&at)
    };
    let program = program_data(font).and_then(|d| d.ok());
    let encodings = program.as_deref().and_then(object_rules::cmap_encodings);
    if symbolic {
        if encoding.is_some() {
            result.add_error(error(format!(
                "symbolic TrueType font {base} ({}) has an /Encoding",
                font.location
            )));
        }
        if let Some(encodings) = encodings {
            let fits = encodings.len() == 1 || (!part1(level) && encodings.contains(&(3, 0)));
            if !fits {
                result.add_error(error(format!(
                    "the cmap of symbolic TrueType font {base} ({}) has {} subtables and {}",
                    font.location,
                    encodings.len(),
                    if part1(level) {
                        "must have exactly one"
                    } else {
                        "no (3,0) one"
                    }
                )));
            }
        }
        return;
    }
    let permitted = |n: Option<&str>| matches!(n, Some("MacRomanEncoding" | "WinAnsiEncoding"));
    match &encoding {
        Some(Object::Name(n)) if permitted(Some(n)) => {},
        Some(Object::Dictionary(d))
            if permitted(d.get("BaseEncoding").and_then(Object::as_name)) =>
        {
            if part1(level) {
                return;
            }
            let Some(Object::Array(diffs)) = d.get("Differences") else {
                return;
            };
            let unlisted: Vec<&str> = diffs
                .iter()
                .filter_map(Object::as_name)
                .filter(|g| crate::fonts::font_dict::glyph_name_to_unicode_string(g).is_none())
                .collect();
            if !unlisted.is_empty() {
                result.add_error(error(format!(
                    "non-symbolic TrueType font {base} ({}) has /Differences names the Adobe \
                     Glyph List does not list: {}",
                    font.location,
                    unlisted.join(", ")
                )));
            } else if encodings.is_some_and(|e| !e.contains(&(3, 1))) {
                result.add_error(error(format!(
                    "non-symbolic TrueType font {base} ({}) has /Differences but its program's \
                     cmap has no (3,1) subtable",
                    font.location
                )));
            }
        },
        _ => result.add_error(error(format!(
            "non-symbolic TrueType font {base} ({}) does not use MacRomanEncoding or \
             WinAnsiEncoding",
            font.location
        ))),
    }
}

fn check_cmap(
    document: &PdfDocument,
    font: &FontUse,
    level: PdfALevel,
    result: &mut ValidationResult,
) {
    if font.parent.is_some() || font.subtype() != "Type0" {
        return;
    }
    let base = font.base_font().to_string();
    let at = clause(level, "6.3.3.3", "6.2.11.3.3");
    let error = |message: String| {
        ComplianceError::new(ErrorCode::FontInvalidEncoding, message)
            .with_location(&base)
            .with_clause(&at)
    };
    let Some(encoding) = font.font.get("Encoding") else {
        result.add_error(error(format!(
            "Type 0 font {base} ({}) has no /Encoding CMap",
            font.location
        )));
        return;
    };
    let resolved = match encoding {
        Object::Reference(r) => document.load_object(*r).ok(),
        other => Some(other.clone()),
    };
    match resolved {
        None => result.add_error(unreadable(
            &format!("the /Encoding of Type 0 font {base} ({})", font.location),
            "CMap entries",
        )),
        Some(Object::Name(n)) => {
            if !PREDEFINED_CMAPS.contains(&n.as_str()) {
                result.add_error(error(format!(
                    "Type 0 font {base} ({}) names CMap /{n}, which is neither predefined nor \
                     embedded",
                    font.location
                )));
            }
        },
        Some(stream @ Object::Stream { .. }) => {
            let Object::Stream { dict, .. } = &stream else {
                return;
            };
            // An embedded CMap may build on another (§9.7.5.3, /UseCMap); that
            // one too is predefined or embedded.
            if let Some(Object::Name(used)) = dict.get("UseCMap") {
                if !PREDEFINED_CMAPS.contains(&used.as_str()) {
                    result.add_error(error(format!(
                        "the embedded CMap of Type 0 font {base} ({}) uses CMap /{used}, which is \
                         neither predefined nor embedded",
                        font.location
                    )));
                }
            }
            let declared = dict.get("WMode").and_then(Object::as_integer).unwrap_or(0);
            match stream.decode_stream_data() {
                Ok(data) => {
                    if let Some(written) = cmap_wmode(&data) {
                        if written != declared {
                            result.add_error(error(format!(
                                "the embedded CMap of Type 0 font {base} ({}) sets /WMode \
                                 {written}, its dictionary {declared}",
                                font.location
                            )));
                        }
                    }
                },
                Err(e) => result.add_error(unreadable(
                    &format!("the embedded CMap of {base} ({}): {e}", font.location),
                    "writing mode",
                )),
            }
        },
        _ => result.add_error(error(format!(
            "the /Encoding of Type 0 font {base} ({}) is neither a CMap name nor a CMap stream",
            font.location
        ))),
    }
}

/// The value a CMap program gives `/WMode` (`/WMode 1 def`), if it sets one.
pub(crate) fn cmap_wmode(data: &[u8]) -> Option<i64> {
    let at = data.windows(6).position(|w| w == b"/WMode")?;
    let rest = &data[at + 6..];
    let digits: Vec<u8> = rest
        .iter()
        .skip_while(|b| b.is_ascii_whitespace())
        .take_while(|b| b.is_ascii_digit())
        .copied()
        .collect();
    std::str::from_utf8(&digits).ok()?.parse().ok()
}

/// Every embedded ICC profile — of the `/GTS_PDFA1` output intent and of
/// every ICCBased colour space the pages use — is a valid profile of a
/// version the part permits.
///
/// Valid: an ICC header with the `acsp` signature and a size the data holds;
/// a data colour space with the number of components the colour space's
/// `/N` declares; for an output intent, a printer (`prtr`) or monitor
/// (`mntr`) class with a Gray, RGB or CMYK colour space (ISO 19005-1 §6.2.2,
/// §6.2.3.2; ISO 19005-2 §6.2.3, §6.2.4.2). Version: below 3.0 in part 1,
/// whose profiles are ICC.1:1998-09; below 5.0 in parts 2 and 3 (ICC.1:2004-10).
pub fn validate_icc_profiles(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    let max_major = if part1(level) { 2 } else { 4 };
    // The output intents' profiles.
    if let Object::Dictionary(catalog) = document.catalog()? {
        let intents = catalog
            .get("OutputIntents")
            .and_then(|o| document.resolve_object(o).ok());
        if let Some(Object::Array(intents)) = intents {
            // ISO 19005-1 §6.2.2, ISO 19005-2 §6.2.3: every output intent
            // that has a /DestOutputProfile names the same profile object.
            let profiles: HashSet<String> = intents
                .iter()
                .filter_map(|i| resolve_dict(document, i))
                .filter_map(|i| i.get("DestOutputProfile").cloned())
                .map(|p| match p {
                    Object::Reference(r) => format!("{} {} R", r.id, r.gen),
                    _ => "a direct stream".to_string(),
                })
                .collect();
            if profiles.len() > 1 {
                let mut names: Vec<String> = profiles.into_iter().collect();
                names.sort();
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::InvalidIccProfile,
                        format!(
                            "the output intents name different profiles ({}); they share one",
                            names.join(", ")
                        ),
                    )
                    .with_clause(clause(level, "6.2.2", "6.2.3")),
                );
            }
            for intent in &intents {
                let Some(intent) = resolve_dict(document, intent) else {
                    continue;
                };
                if intent.get("S").and_then(Object::as_name) != Some("GTS_PDFA1") {
                    continue;
                }
                let Some(entry) = intent.get("DestOutputProfile") else {
                    continue;
                };
                let profile = document.resolve_object(entry).unwrap_or(Object::Null);
                check_profile(
                    &profile,
                    "the GTS_PDFA1 output intent's profile",
                    true,
                    max_major,
                    level,
                    result,
                );
            }
        }
    }
    // The colour spaces' profiles.
    let walk = walk_resources(document);
    for place in &walk.unreadable {
        result.add_error(unreadable(place, "ICC profiles"));
    }
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    for (location, space) in object_rules::colour_spaces(document, &walk) {
        let mut profiles = Vec::new();
        object_rules::icc_profiles_of(document, &space, &mut seen, &mut profiles, 0);
        for p in profiles {
            check_profile(
                &p,
                &format!("the ICC profile of {location}"),
                false,
                max_major,
                level,
                result,
            );
        }
    }
    Ok(())
}

fn check_profile(
    profile: &Object,
    what: &str,
    output_intent: bool,
    max_major: u8,
    level: PdfALevel,
    result: &mut ValidationResult,
) {
    let at = if output_intent {
        clause(level, "6.2.2", "6.2.3")
    } else {
        clause(level, "6.2.3.2", "6.2.4.2")
    };
    let invalid = |message: String| {
        ComplianceError::new(ErrorCode::InvalidIccProfile, message).with_clause(&at)
    };
    let Object::Stream { dict, .. } = profile else {
        if matches!(profile, Object::Null) {
            result.add_error(unreadable(what, "contents"));
        } else {
            result.add_error(invalid(format!("{what} is not a stream")));
        }
        return;
    };
    let data = match profile.decode_stream_data() {
        Ok(d) => d,
        Err(e) => {
            result.add_error(unreadable(&format!("{what} ({e})"), "contents"));
            return;
        },
    };
    let header = match object_rules::icc_header(&data) {
        Ok(h) => h,
        Err(why) => {
            result.add_error(invalid(format!("{what} {why}")));
            return;
        },
    };
    let components = object_rules::icc_components(&header.colour_space);
    let space = String::from_utf8_lossy(&header.colour_space)
        .trim_end()
        .to_string();
    if let Some(n) = dict.get("N").and_then(Object::as_integer) {
        if components != Some(n) {
            result.add_error(invalid(format!(
                "{what} has data colour space '{space}', which does not have the {n} \
                 components its /N declares"
            )));
        }
    }
    if output_intent {
        let class_ok = matches!(&header.class, b"prtr" | b"mntr");
        let space_ok = matches!(&header.colour_space, b"GRAY" | b"RGB " | b"CMYK");
        if !class_ok || !space_ok {
            result.add_error(invalid(format!(
                "{what} has class '{}' and colour space '{space}'; an output intent's profile \
                 is a printer or monitor profile of a Gray, RGB or CMYK space",
                String::from_utf8_lossy(&header.class)
            )));
        }
    }
    if header.major > max_major {
        result.add_error(
            ComplianceError::new(
                ErrorCode::IccProfileVersionMismatch,
                format!(
                    "{what} is ICC version {}.{}; {} permits versions below {}.0",
                    header.major,
                    header.minor,
                    level,
                    max_major + 1
                ),
            )
            .with_clause(&at),
        );
    }
}

/// Image and form XObjects carry only what PDF/A permits.
///
/// An image (ISO 19005-1 §6.2.4, ISO 19005-2 §6.2.8): a `/BitsPerComponent`
/// of 1, 2, 4, 8 or 16; a `/ColorSpace` unless it is a mask or a JPEG 2000
/// image, none if it is a mask; no `/Alternates` and no `/Interpolate true`;
/// JPEG 2000 data (part 2 §6.2.8.3) with 1, 3 or 4 colour channels and a bit
/// depth of 1 to 38. A form: no `/Subtype2 /PS` and no `/PS` key (ISO
/// 19005-1 §6.2.5, ISO 19005-2 §6.2.9.1), no `/Ref` (§6.2.6, §6.2.9.2). No
/// PostScript XObject (§6.2.7, §6.2.9.3), and no `PS` operator in any
/// content stream. `/OPI` on an image or form names content outside the
/// file.
pub fn validate_xobjects(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    let walk = walk_resources_with(document, true);
    for place in &walk.unreadable {
        result.add_error(unreadable(place, "XObjects"));
    }
    for x in object_rules::xobjects(document, &walk) {
        let subtype = x
            .dict
            .get("Subtype")
            .and_then(Object::as_name)
            .unwrap_or("");
        let at = &x.location;
        if x.dict.contains_key("OPI") {
            result.add_error(
                ComplianceError::new(
                    ErrorCode::ExternalContentNotAllowed,
                    format!("{at} carries /OPI, a reference to content outside the file"),
                )
                .with_clause(if subtype == "Image" {
                    clause(level, "6.2.4", "6.2.8")
                } else {
                    clause(level, "6.2.5", "6.2.9.1")
                }),
            );
        }
        match subtype {
            "PS" => result.add_error(
                ComplianceError::new(
                    ErrorCode::PostScriptNotAllowed,
                    format!("{at} is a PostScript XObject"),
                )
                .with_clause(clause(level, "6.2.7", "6.2.9.3")),
            ),
            "Form" => {
                let ps2 = x.dict.get("Subtype2").and_then(Object::as_name) == Some("PS");
                if ps2 || x.dict.contains_key("PS") {
                    result.add_error(
                        ComplianceError::new(
                            ErrorCode::PostScriptNotAllowed,
                            format!(
                                "{at} is a form carrying PostScript ({})",
                                if ps2 { "/Subtype2 /PS" } else { "a /PS stream" }
                            ),
                        )
                        .with_clause(clause(level, "6.2.5", "6.2.9.1")),
                    );
                }
                if x.dict.contains_key("Ref") {
                    result.add_error(
                        ComplianceError::new(
                            ErrorCode::ReferenceXObjectNotAllowed,
                            format!("{at} is a reference XObject (/Ref)"),
                        )
                        .with_clause(clause(level, "6.2.6", "6.2.9.2")),
                    );
                }
            },
            "Image" => check_image(&x, level, result),
            _ => {},
        }
    }
    let (ps, unparsed) = object_rules::operator_uses(&walk, "PS");
    for place in unparsed {
        result.add_error(unreadable(&place, "operators"));
    }
    // Inline images (§8.9.7) carry the same entries, abbreviated.
    for (place, dict) in object_rules::inline_images(&walk) {
        let at = clause(level, "6.2.4", "6.2.8");
        let error =
            |m: String| ComplianceError::new(ErrorCode::InvalidImageColorSpace, m).with_clause(&at);
        let get = |long: &str, short: &str| dict.get(long).or_else(|| dict.get(short));
        if get("Interpolate", "I").and_then(Object::as_bool) == Some(true) {
            result.add_error(error(format!("an inline image in {place} sets interpolation")));
        }
        if let Some(bpc) = get("BitsPerComponent", "BPC").and_then(Object::as_integer) {
            if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
                result.add_error(error(format!(
                    "an inline image in {place} has {bpc} bits per component, not 1, 2, 4, 8 or 16"
                )));
            }
        }
    }
    for place in ps {
        result.add_error(
            ComplianceError::new(
                ErrorCode::PostScriptNotAllowed,
                format!("{place} uses the PS operator"),
            )
            .with_clause(clause(level, "6.2.10", "6.2.2")),
        );
    }
    Ok(())
}

/// Leave `rule` open for this document: a check met data it cannot judge.
fn not_evaluated(result: &mut ValidationResult, rule: &str, place: &str) {
    if !result.unchecked_rules.iter().any(|r| r == rule) {
        result.unchecked_rules.push(rule.to_string());
    }
    result.add_warning(super::types::ComplianceWarning::new(
        super::types::WarningCode::PartialCheck,
        format!("{place} could not be judged for {rule}; the rule is left unchecked"),
    ));
}

fn check_image(x: &object_rules::XObjectUse, level: PdfALevel, result: &mut ValidationResult) {
    let at = clause(level, "6.2.4", "6.2.8");
    let error =
        |m: String| ComplianceError::new(ErrorCode::InvalidImageColorSpace, m).with_clause(&at);
    let mask = x.dict.get("ImageMask").and_then(Object::as_bool) == Some(true);
    let filters: Vec<&str> = match x.dict.get("Filter") {
        Some(Object::Name(n)) => vec![n.as_str()],
        Some(Object::Array(a)) => a.iter().filter_map(Object::as_name).collect(),
        _ => Vec::new(),
    };
    let jpx = filters.contains(&"JPXDecode");
    if let Some(bpc) = x.dict.get("BitsPerComponent").and_then(Object::as_integer) {
        if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
            result.add_error(error(format!(
                "image {} has /BitsPerComponent {bpc}, not 1, 2, 4, 8 or 16",
                x.location
            )));
        }
    }
    let has_space = x.dict.contains_key("ColorSpace");
    if mask && has_space {
        result.add_error(error(format!("image mask {} has a /ColorSpace", x.location)));
    } else if !mask && !jpx && !has_space {
        result.add_error(error(format!("image {} has no /ColorSpace", x.location)));
    }
    if x.dict.contains_key("Alternates") {
        result.add_error(error(format!("image {} has /Alternates", x.location)));
    }
    if x.dict.get("Interpolate").and_then(Object::as_bool) == Some(true) {
        result.add_error(error(format!("image {} sets /Interpolate true", x.location)));
    }
    if jpx && !part1(level) {
        // The stream's own data, undecoded: JPXDecode is the data's format.
        let Object::Stream { data, .. } = &x.stream else {
            return;
        };
        // Data whose JP2 header this reader cannot take (a bare codestream,
        // or one behind another filter) leaves the rule open, not passed.
        let Some(h) = object_rules::jpx_header(data) else {
            not_evaluated(result, "InvalidImageColorSpace", &x.location);
            return;
        };
        if h.bpc == 255 {
            // Per-component depths (a bpcc box) are not read.
            not_evaluated(result, "InvalidImageColorSpace", &x.location);
        }
        let jpx_error = |m: String| {
            ComplianceError::new(ErrorCode::InvalidImageColorSpace, m).with_clause("6.2.8.3")
        };
        if !matches!(h.components, 1 | 3 | 4) {
            result.add_error(jpx_error(format!(
                "JPEG 2000 image {} has {} colour channels, not 1, 3 or 4",
                x.location, h.components
            )));
        }
        if h.bpc != 255 && !(1..=38).contains(&((h.bpc & 0x7f) + 1)) {
            result.add_error(jpx_error(format!(
                "JPEG 2000 image {} has a bit depth of {}, not 1 to 38",
                x.location,
                (h.bpc & 0x7f) + 1
            )));
        }
        // Without /ColorSpace the image's colour comes from its data.
        if !has_space {
            let specs = &h.colour_specs;
            let used = if specs.len() > 1 {
                let approx: Vec<_> = specs.iter().filter(|c| c.1 == 1).collect();
                if approx.len() != 1 {
                    result.add_error(jpx_error(format!(
                        "JPEG 2000 image {} has {} colour specifications and {} with APPROX 1, \
                         not exactly one",
                        x.location,
                        specs.len(),
                        approx.len()
                    )));
                }
                approx.first().copied()
            } else {
                specs.first()
            };
            if let Some((meth, _, enum_cs)) = used {
                if !matches!(meth, 1..=3) {
                    result.add_error(jpx_error(format!(
                        "JPEG 2000 image {} gives its colour by method {meth}, not 1, 2 or 3",
                        x.location
                    )));
                } else if *enum_cs == Some(19) {
                    result.add_error(jpx_error(format!(
                        "JPEG 2000 image {} uses the enumerated CIEJab colour space",
                        x.location
                    )));
                }
            }
        }
    }
}

/// The actions a PDF/A file may hold.
///
/// Not permitted (ISO 19005-1 §6.6.1, ISO 19005-2 §6.5.1): Sound, Movie and
/// (part 2) Rendition, which play media; ResetForm, ImportData, Hide, and
/// (part 2) SetOCGState, Trans and GoTo3DView; the deprecated set-state and
/// no-op actions; a named action other than NextPage, PrevPage, FirstPage
/// and LastPage; in parts 2 and 3, any type ISO 32000-1 does not define.
/// Launch and JavaScript actions are checked with their own codes. An `/AA`
/// is not permitted on the catalog or a page (ISO 19005-1 §6.6.2, ISO
/// 19005-2 §6.5.2), nor on a form field or widget, which in parts 2 and 3
/// carries no `/A` either (ISO 19005-1 §6.9, ISO 19005-2 §6.4.1). A RichMedia
/// annotation, not defined in ISO 32000-1, plays media too.
pub fn validate_actions(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    use crate::actions::{action_owners, triggers, OwnerKind};
    let Object::Dictionary(catalog) = document.catalog()? else {
        return Ok(());
    };
    let p1 = part1(level);
    let actions_clause = clause(level, "6.6.1", "6.5.1");
    let page_refs = document.all_page_refs().unwrap_or_default();
    let load = |r| document.load_object(r).ok();
    let mut errors = Vec::new();
    for owner in action_owners(&catalog, &page_refs, &load) {
        let whose = owner.kind.describe();
        let widget = owner.kind == OwnerKind::Field
            || (owner.kind == OwnerKind::Annotation
                && owner.dict.get("Subtype").and_then(Object::as_name) == Some("Widget"));
        if owner.dict.contains_key("AA") {
            let forbidden = match owner.kind {
                OwnerKind::Catalog | OwnerKind::Page => Some(clause(level, "6.6.2", "6.5.2")),
                _ if widget => Some(clause(level, "6.9", "6.4.1")),
                _ => None,
            };
            if let Some(at) = forbidden {
                errors.push(
                    ComplianceError::new(
                        ErrorCode::InvalidAction,
                        format!("{whose} has an additional-actions (/AA) dictionary"),
                    )
                    .with_clause(at),
                );
            }
        }
        if widget && !p1 && owner.dict.contains_key("A") {
            errors.push(
                ComplianceError::new(
                    ErrorCode::InvalidAction,
                    format!("{whose} (a form field or widget) has an /A action"),
                )
                .with_clause("6.4.1"),
            );
        }
        for (trigger, action) in triggers(&owner.dict, &load) {
            for a in action_chain(&action, &load) {
                let Some(s) = a.get("S").and_then(Object::as_name) else {
                    continue;
                };
                let at = format!("{s} action under {trigger} of {whose}");
                // Wherever attached and however deep in a /Next chain.
                if s == "Launch" {
                    errors.push(
                        ComplianceError::new(
                            ErrorCode::LaunchActionNotAllowed,
                            format!("{at} is not permitted"),
                        )
                        .with_clause(&actions_clause),
                    );
                }
                let code = match s {
                    "Launch" | "JavaScript" => None,
                    "Sound" | "Movie" => Some(ErrorCode::MultimediaNotAllowed),
                    "Rendition" if !p1 => Some(ErrorCode::MultimediaNotAllowed),
                    "ResetForm" | "ImportData" | "Hide" | "SetState" | "NOP" => {
                        Some(ErrorCode::InvalidAction)
                    },
                    "SetOCGState" | "Trans" | "GoTo3DView" if !p1 => Some(ErrorCode::InvalidAction),
                    "Named" => {
                        let n = a.get("N").and_then(Object::as_name).unwrap_or("");
                        if matches!(n, "NextPage" | "PrevPage" | "FirstPage" | "LastPage") {
                            None
                        } else {
                            errors.push(
                                ComplianceError::new(
                                    ErrorCode::InvalidAction,
                                    format!(
                                        "named action /{n} under {trigger} of {whose} is not \
                                             one of NextPage, PrevPage, FirstPage, LastPage"
                                    ),
                                )
                                .with_clause(&actions_clause),
                            );
                            None
                        }
                    },
                    "GoTo" | "GoToR" | "GoToE" | "Thread" | "URI" | "SubmitForm" | "Rendition"
                    | "SetOCGState" | "Trans" | "GoTo3DView" => None,
                    _ if !p1 => Some(ErrorCode::InvalidAction),
                    _ => None,
                };
                if let Some(code) = code {
                    errors.push(
                        ComplianceError::new(code, format!("{at} is not permitted"))
                            .with_clause(&actions_clause),
                    );
                }
            }
        }
    }
    // RichMedia annotations play media; ISO 32000-1 does not define them.
    let (annots, unread) = object_rules::annotations(document);
    for place in unread {
        result.add_error(unreadable(&place, "annotations"));
    }
    for (page, a) in annots {
        if a.get("Subtype").and_then(Object::as_name) == Some("RichMedia") {
            errors.push(
                ComplianceError::new(
                    ErrorCode::MultimediaNotAllowed,
                    format!("page {} has a RichMedia annotation", page + 1),
                )
                .with_clause(clause(level, "6.5.2", "6.3.1")),
            );
        }
    }
    for e in errors {
        result.add_error(e);
    }
    Ok(())
}

/// The action dictionaries `action` reaches: itself and its `/Next` chain,
/// each once.
fn action_chain(action: &Object, load: &dyn Fn(ObjectRef) -> Option<Object>) -> Vec<Dict> {
    let mut out = Vec::new();
    if matches!(action, Object::Array(_)) {
        return out; // a destination, not an action
    }
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    let mut stack = vec![action.clone()];
    while let Some(node) = stack.pop() {
        if out.len() > 4096 {
            break;
        }
        let dict = match node {
            Object::Dictionary(d) => d,
            Object::Reference(r) => {
                if !seen.insert(r) {
                    continue;
                }
                match load(r) {
                    Some(Object::Dictionary(d)) => d,
                    _ => continue,
                }
            },
            _ => continue,
        };
        match dict.get("Next") {
            Some(Object::Array(next)) => stack.extend(next.iter().rev().cloned()),
            Some(next) => stack.push(next.clone()),
            None => {},
        }
        out.push(dict);
    }
    out
}

/// In PDF/A-3 every file specification that embeds a file states its
/// relationship to the document with an `/AFRelationship` name (ISO 19005-3
/// §6.8). Read from the
/// `EmbeddedFiles` name tree and from every `/AF` array of the catalog, the
/// pages and their annotations.
pub fn validate_af_relationships(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    if level.part() != PdfAPart::Part3 {
        return Ok(());
    }
    let Object::Dictionary(catalog) = document.catalog()? else {
        return Ok(());
    };
    let mut specs: Vec<(String, Object)> = Vec::new();
    // The name tree's leaves.
    let tree = catalog
        .get("Names")
        .and_then(|n| resolve_dict(document, n))
        .and_then(|n| n.get("EmbeddedFiles").cloned());
    if let Some(tree) = tree {
        let mut stack = vec![(tree, 0usize)];
        let mut visited = 0usize;
        while let Some((node, depth)) = stack.pop() {
            visited += 1;
            if depth > 32 || visited > 10_000 {
                break;
            }
            let Some(node) = resolve_dict(document, &node) else {
                continue;
            };
            if let Some(Object::Array(names)) = node
                .get("Names")
                .and_then(|n| document.resolve_object(n).ok())
            {
                for pair in names.chunks(2) {
                    if let [name, spec] = pair {
                        let label = name
                            .as_string()
                            .map(|s| String::from_utf8_lossy(s).into_owned())
                            .unwrap_or_default();
                        specs.push((format!("embedded file ({label})"), spec.clone()));
                    }
                }
            }
            if let Some(Object::Array(kids)) = node
                .get("Kids")
                .and_then(|k| document.resolve_object(k).ok())
            {
                stack.extend(kids.into_iter().map(|k| (k, depth + 1)));
            }
        }
    }
    // The /AF arrays.
    let mut owners: Vec<(String, Dict)> = vec![("the catalog".to_string(), catalog.clone())];
    for (i, r) in document
        .all_page_refs()
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        if let Some(p) = resolve_dict(document, &Object::Reference(*r)) {
            owners.push((format!("page {}", i + 1), p));
        }
    }
    let (annots, _) = object_rules::annotations(document);
    for (page, a) in annots {
        owners.push((format!("an annotation on page {}", page + 1), a));
    }
    for (whose, dict) in owners {
        if let Some(Object::Array(af)) =
            dict.get("AF").and_then(|a| document.resolve_object(a).ok())
        {
            for spec in af {
                specs.push((format!("a file associated with {whose}"), spec));
            }
        }
    }
    let mut seen: HashSet<ObjectRef> = HashSet::new();
    for (what, spec) in specs {
        if let Object::Reference(r) = spec {
            if !seen.insert(r) {
                continue;
            }
        }
        let Some(spec) = resolve_dict(document, &spec) else {
            continue;
        };
        if !spec.contains_key("EF") {
            continue;
        }
        // The key is required; its value is a name — the five ISO 32000-2
        // defines, or another (ISO 19005-3 §6.8 does not restrict it).
        if spec
            .get("AFRelationship")
            .and_then(Object::as_name)
            .is_none()
        {
            result.add_error(
                ComplianceError::new(
                    ErrorCode::MissingAfRelationship,
                    format!("{what} has no /AFRelationship name"),
                )
                .with_clause("6.8"),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cmap_wmode_reads_the_programs_writing_mode() {
        assert_eq!(cmap_wmode(b"/CMapName /X def /WMode 1 def"), Some(1));
        assert_eq!(cmap_wmode(b"/CMapName /X def"), None);
    }

    #[test]
    fn test_predefined_cmaps_include_identity_and_unicode_cmaps() {
        assert!(PREDEFINED_CMAPS.contains(&"Identity-H"));
        assert!(PREDEFINED_CMAPS.contains(&"UniJIS-UTF16-V"));
        assert!(!PREDEFINED_CMAPS.contains(&"Custom-H"));
    }
}
