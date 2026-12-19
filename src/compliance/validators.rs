//! Individual PDF/A validation functions.
//!
//! This module contains the validation logic for different aspects of PDF/A compliance.

use super::types::{
    ComplianceError, ComplianceWarning, ErrorCode, PdfALevel, ValidationResult, WarningCode,
};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::{Object, ObjectRef};
use std::collections::HashMap;

/// Type alias for PDF dictionary.
type Dictionary = HashMap<String, Object>;

/// Helper to extract the catalog dictionary from a document.
///
/// Returns `None` if the catalog is not a dictionary, allowing callers
/// to handle this case appropriately.
fn get_catalog_dict(document: &PdfDocument) -> Result<Option<Dictionary>> {
    let catalog = document.catalog()?;
    match catalog {
        Object::Dictionary(d) => Ok(Some(d)),
        _ => Ok(None),
    }
}

/// Validate XMP metadata requirements.
pub fn validate_xmp_metadata(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    // Get the catalog
    let catalog_dict = match get_catalog_dict(document)? {
        Some(d) => d,
        None => {
            result.add_error(ComplianceError::new(
                ErrorCode::MissingXmpMetadata,
                "Document catalog is invalid",
            ));
            return Ok(());
        },
    };

    // Check for /Metadata entry
    if !catalog_dict.contains_key("Metadata") {
        result.add_error(
            ComplianceError::new(
                ErrorCode::MissingXmpMetadata,
                "Document is missing XMP metadata stream",
            )
            .with_clause("6.7.2"),
        );
        return Ok(());
    }

    // Parse XMP metadata and check for PDF/A identification
    match crate::extractors::xmp::XmpExtractor::extract(document) {
        Ok(Some(xmp)) => {
            let part = xmp.custom.get("pdfaid:part");
            let conformance = xmp.custom.get("pdfaid:conformance");

            if part.is_none() {
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::MissingPdfaIdentification,
                        "XMP metadata missing pdfaid:part identification",
                    )
                    .with_clause("6.7.11"),
                );
            }

            if conformance.is_none() {
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::MissingPdfaIdentification,
                        "XMP metadata missing pdfaid:conformance identification",
                    )
                    .with_clause("6.7.11"),
                );
            }

            // The identification must name the level validated against: "the
            // value of pdfaid:part shall be the part number of ISO 19005 to
            // which the file conforms", and pdfaid:conformance its level.
            if let Some(part_val) = part {
                let expected_part = level.xmp_part();
                if part_val.trim() != expected_part {
                    result.add_error(
                        ComplianceError::new(
                            ErrorCode::InvalidPdfaIdentification,
                            format!(
                                "XMP pdfaid:part is '{part_val}' but the document is validated \
                                 as PDF/A-{expected_part}"
                            ),
                        )
                        .with_clause("6.7.11"),
                    );
                }
            }
            if let Some(conf_val) = conformance {
                let expected = level.xmp_conformance();
                if !conf_val.trim().eq_ignore_ascii_case(expected) {
                    result.add_error(
                        ComplianceError::new(
                            ErrorCode::InvalidPdfaIdentification,
                            format!(
                                "XMP pdfaid:conformance is '{conf_val}' but the document is \
                                 validated at conformance level {expected}"
                            ),
                        )
                        .with_clause("6.7.11"),
                    );
                }
            }

            // ISO 19005-1 §6.7.3: each Info entry has an XMP equivalent of the
            // same value. (Parts 2 and 3 do not carry the rule over as a
            // requirement, so it is checked for part 1 only.)
            if level.part() == super::types::PdfAPart::Part1 {
                for why in info_xmp_mismatches(&info_entries(document), &xmp) {
                    result.add_error(
                        ComplianceError::new(ErrorCode::XmpMetadataMismatch, why)
                            .with_clause("6.7.3"),
                    );
                }
            }

            // Store detected level
            if let (Some(p), Some(c)) = (part, conformance) {
                result.detected_level = PdfALevel::from_xmp(p, c);
            }
        },
        Ok(None) => {
            result.add_error(
                ComplianceError::new(
                    ErrorCode::MissingXmpMetadata,
                    "Could not extract XMP metadata from document",
                )
                .with_clause("6.7.11"),
            );
        },
        Err(_) => {
            result.add_warning(ComplianceWarning::new(
                WarningCode::PartialCheck,
                "Failed to parse XMP metadata for PDF/A identification",
            ));
        },
    }

    Ok(())
}

/// Validate font embedding, and for the `a` and `u` levels the Unicode
/// mapping (ISO 19005-2 §6.2.11.7.2), over every font any resource
/// dictionary the pages use holds — the page's own or inherited ones, and
/// those of forms, Type 3 fonts, patterns and annotation appearances.
pub fn validate_fonts(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    let walk = super::resources::walk_resources(document);
    for place in &walk.unreadable {
        result.add_error(unreadable(format!(
            "{place} could not be read; its fonts were not checked"
        )));
    }
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for scope in &walk.scopes {
        let fonts = match scope.resources.get("Font") {
            Some(Object::Reference(r)) => document.load_object(*r).ok(),
            Some(other) => Some(other.clone()),
            None => None,
        };
        let Some(Object::Dictionary(fonts)) = fonts else {
            continue;
        };
        // Sorted by resource name: the dictionary is a `HashMap`, and the
        // order of reported violations must not change between runs.
        let mut names: Vec<&String> = fonts.keys().collect();
        names.sort();
        for name in names {
            let resolved = match &fonts[name] {
                Object::Reference(r) => {
                    if !seen.insert(r.id) {
                        continue;
                    }
                    match document.load_object(*r) {
                        Ok(o) => o,
                        Err(e) => {
                            result.add_error(unreadable(format!(
                                "font {name} ({} 0 R, {}) could not be read ({e}); it was not checked",
                                r.id, scope.location
                            )));
                            continue;
                        },
                    }
                },
                other => other.clone(),
            };
            check_font_embedding(&resolved, document, result, &mut seen)?;
            if level.requires_unicode() {
                check_font_unicode(&resolved, document, result, &scope.location);
            }
        }
    }
    Ok(())
}

/// For the `a` and `u` levels every font maps its codes to Unicode (ISO
/// 19005-2 §6.2.11.7.2): through `/ToUnicode`, or — for a simple font — an
/// encoding whose every code has a glyph name the Adobe Glyph List maps, or —
/// for a composite font — a CIDFont over the Adobe-GB1, -CNS1,
/// -Japan1 or -Korea1 collection.
fn check_font_unicode(
    font: &Object,
    document: &PdfDocument,
    result: &mut ValidationResult,
    location: &str,
) {
    let Some(font) = font.as_dict() else { return };
    if font.contains_key("ToUnicode") {
        return;
    }
    let resolve = |o: &Object| match o {
        Object::Reference(r) => document.load_object(*r).ok(),
        other => Some(other.clone()),
    };
    let base_font = font
        .get("BaseFont")
        .and_then(Object::as_name)
        .unwrap_or("Unknown");
    let maps = match font.get("Subtype").and_then(Object::as_name) {
        Some("Type0") => {
            let ordering = font
                .get("DescendantFonts")
                .and_then(&resolve)
                .and_then(|d| d.as_array().and_then(|a| a.first().cloned()))
                .and_then(|d| resolve(&d))
                .and_then(|d| d.as_dict().and_then(|d| d.get("CIDSystemInfo").cloned()))
                .and_then(|c| resolve(&c))
                .and_then(|c| {
                    c.as_dict().and_then(|c| {
                        c.get("Ordering")
                            .and_then(|o| o.as_string().map(|s| s.to_vec()))
                    })
                });
            // Any CMap over one of the four collections: a CID of Adobe-GB1,
            // -CNS1, -Japan1 or -Korea1 maps to Unicode through the
            // collection's published table, whether the CMap is predefined,
            // embedded or Identity.
            ordering
                .is_some_and(|o| matches!(o.as_slice(), b"GB1" | b"CNS1" | b"Japan1" | b"Korea1"))
        },
        // The two symbolic standard Type 1 fonts without an /Encoding use their
        // built-in encodings, whose glyph names ISO 32000-1 Annex D lists and
        // the ZapfDingbats and Symbol glyph lists map to Unicode.
        Some("Type1")
            if !font.contains_key("Encoding")
                && matches!(
                    base_font.rsplit('+').next().unwrap_or(base_font),
                    "ZapfDingbats" | "Symbol"
                ) =>
        {
            true
        },
        _ => match font.get("Encoding").and_then(&resolve) {
            Some(Object::Name(n)) => matches!(
                n.as_str(),
                "WinAnsiEncoding" | "MacRomanEncoding" | "MacExpertEncoding" | "StandardEncoding"
            ),
            Some(Object::Dictionary(d)) => match d.get("Differences") {
                Some(Object::Array(diffs)) => diffs.iter().all(|e| match e {
                    Object::Name(g) => {
                        crate::fonts::font_dict::glyph_name_to_unicode_string(g).is_some()
                    },
                    _ => true,
                }),
                _ => true,
            },
            _ => false,
        },
    };
    if !maps {
        result.add_error(
            ComplianceError::new(
                ErrorCode::FontMissingToUnicode,
                format!("Font {base_font} ({location}) has no /ToUnicode and no encoding that maps its codes to Unicode"),
            )
            .with_location(base_font)
            .with_clause("6.2.11.7.2"),
        );
    }
}

/// Filters PDF/A does not permit on any stream: LZWDecode (ISO 19005-2
/// §6.1.7.2, ISO 19005-1 §6.1.10), and JPXDecode in PDF/A-1, whose PDF 1.4
/// predates it. Also streams whose data is in an external file: the F,
/// FFilter and FDecodeParms keys are not permitted (ISO 19005-1 §6.1.7,
/// ISO 19005-2 §6.1.7.1).
pub fn validate_filters(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    // The objects the cross-reference data lists, not every number up to
    // the trailer's /Size, which the file states and may inflate.
    let (mut lzw, mut jpx, mut external) = (Vec::new(), Vec::new(), Vec::new());
    for id in document.every_object_id() {
        let Ok(Object::Stream { dict, .. }) =
            document.load_object(crate::object::ObjectRef::new(id, 0))
        else {
            continue;
        };
        if dict.get("Subtype").and_then(Object::as_name) == Some("Image") {
            result.stats.images_checked += 1;
        }
        if ["F", "FFilter", "FDecodeParms"]
            .iter()
            .any(|k| dict.contains_key(*k))
        {
            external.push(id);
        }
        let names: Vec<String> = match dict.get("Filter") {
            Some(Object::Name(n)) => vec![n.clone()],
            Some(Object::Array(a)) => a
                .iter()
                .filter_map(|f| f.as_name().map(str::to_string))
                .collect(),
            _ => continue,
        };
        if names.iter().any(|n| n == "LZWDecode" || n == "LZW") {
            lzw.push(id);
        }
        if !level.allows_jpeg2000() && names.iter().any(|n| n == "JPXDecode") {
            jpx.push(id);
        }
    }
    let objects = |ids: &[u32]| {
        ids.iter()
            .map(|i| format!("{i} 0 R"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if !lzw.is_empty() {
        result.add_error(
            ComplianceError::new(
                ErrorCode::LzwCompressionNotAllowed,
                format!("LZWDecode is not permitted; used by {}", objects(&lzw)),
            )
            .with_clause("6.1.7.2"),
        );
    }
    if !jpx.is_empty() {
        result.add_error(
            ComplianceError::new(
                ErrorCode::UnsupportedImageCompression,
                format!("JPXDecode is not permitted in PDF/A-1; used by {}", objects(&jpx)),
            )
            .with_clause("6.1.10"),
        );
    }
    if !external.is_empty() {
        result.add_error(
            ComplianceError::new(
                ErrorCode::ExternalContentNotAllowed,
                format!(
                    "a stream's data is in an external file (F, FFilter or FDecodeParms); \
                     used by {}",
                    objects(&external)
                ),
            )
            .with_clause("6.1.7"),
        );
    }
    Ok(())
}

fn check_font_embedding(
    font: &Object,
    document: &PdfDocument,
    result: &mut ValidationResult,
    seen: &mut std::collections::HashSet<u32>,
) -> Result<()> {
    let missing = match font_program(font, document, seen)? {
        // A descendant already checked through another font, or an object that
        // is no font: nothing was looked at.
        FontProgram::NotChecked => return Ok(()),
        FontProgram::Embedded => {
            result.stats.fonts_checked += 1;
            result.stats.fonts_embedded += 1;
            None
        },
        FontProgram::Missing(base_font, subtype) => {
            result.stats.fonts_checked += 1;
            Some((base_font, subtype))
        },
    };
    if let Some((base_font, subtype)) = missing {
        result.add_error(
            ComplianceError::new(
                ErrorCode::FontNotEmbedded,
                format!("Font '{}' ({}) has no embedded /FontFile* stream", base_font, subtype),
            )
            .with_clause("6.3.4")
            .with_location(&base_font),
        );
    }
    Ok(())
}

/// `None` when `font`'s program is embedded, else its `/BaseFont` and
/// `/Subtype`. A Type 3 font carries its glyph procedures; a Type 0 font's
/// program is its descendant CIDFont's (§9.7.1), found through
/// `/DescendantFonts`; any other font's is a `/FontFile*` of its descriptor.
/// `seen` skips a descendant already checked.
pub(crate) fn unembedded_font(
    font: &Object,
    document: &PdfDocument,
    seen: &mut std::collections::HashSet<u32>,
) -> Result<Option<(String, String)>> {
    Ok(match font_program(font, document, seen)? {
        FontProgram::Missing(base_font, subtype) => Some((base_font, subtype)),
        FontProgram::Embedded | FontProgram::NotChecked => None,
    })
}

/// What looking for a font's embedded program found.
enum FontProgram {
    /// The program is embedded (or, for a Type 3 font, carried as procedures).
    Embedded,
    /// The `/BaseFont` and `/Subtype` of a font with no embedded program.
    Missing(String, String),
    /// Nothing was looked at: the object is no font dictionary, or its CIDFont
    /// descendant was already checked through another font.
    NotChecked,
}

fn font_program(
    font: &Object,
    document: &PdfDocument,
    seen: &mut std::collections::HashSet<u32>,
) -> Result<FontProgram> {
    let Some(font_dict) = font.as_dict() else {
        return Ok(FontProgram::NotChecked);
    };
    let subtype = font_dict
        .get("Subtype")
        .and_then(|o| o.as_name())
        .unwrap_or("")
        .to_string();
    let base_font = font_dict
        .get("BaseFont")
        .and_then(|o| o.as_name())
        .unwrap_or("Unknown")
        .to_string();

    if subtype == "Type3" {
        return Ok(FontProgram::Embedded);
    }
    if subtype == "Type0" {
        let descendants = match font_dict.get("DescendantFonts") {
            Some(Object::Reference(r)) => document.load_object(*r)?,
            Some(other) => other.clone(),
            None => Object::Null,
        };
        let Some(first) = descendants.as_array().and_then(|a| a.first().cloned()) else {
            return Ok(FontProgram::Missing(base_font, subtype));
        };
        let cid = match &first {
            Object::Reference(r) => {
                if !seen.insert(r.id) {
                    return Ok(FontProgram::NotChecked);
                }
                document.load_object(*r)?
            },
            other => other.clone(),
        };
        return font_program(&cid, document, seen);
    }

    let descriptor = match font_dict.get("FontDescriptor") {
        Some(Object::Reference(r)) => document.load_object(*r).ok(),
        Some(other) => Some(other.clone()),
        None => None,
    };
    let has_file = descriptor
        .as_ref()
        .and_then(|d| d.as_dict())
        .is_some_and(|d| {
            d.contains_key("FontFile") || d.contains_key("FontFile2") || d.contains_key("FontFile3")
        });
    Ok(if has_file {
        FontProgram::Embedded
    } else {
        FontProgram::Missing(base_font, subtype)
    })
}

/// Validate color space requirements.
pub fn validate_colors(
    document: &PdfDocument,
    _level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    // Check for output intent
    let catalog_dict = match get_catalog_dict(document)? {
        Some(d) => d,
        None => return Ok(()),
    };

    // ISO 19005-2 §6.2.3: the intent a PDF/A file is characterised by has
    // /S /GTS_PDFA1 and embeds its ICC profile. Another intent — a PDF/X
    // file's GTS_PDFX — does not stand in for it.
    let pdfa_profile_channels = pdfa_output_intent_channels(document, &catalog_dict);
    let has_output_intent = pdfa_profile_channels.is_some();
    if catalog_dict.contains_key("OutputIntents") && !has_output_intent {
        result.add_error(
            ComplianceError::new(
                ErrorCode::MissingOutputIntent,
                "/OutputIntents holds no /GTS_PDFA1 intent with an embedded \
                 /DestOutputProfile",
            )
            .with_clause("6.2.3"),
        );
    }

    if !has_output_intent {
        // Without output intent, device colors may not be allowed
        result.add_warning(ComplianceWarning::new(
            WarningCode::MissingRecommendedMetadata,
            "No output intent specified; device-dependent colors may cause issues",
        ));
    }

    // A device colour space needs an output intent (ISO 19005-2 §6.2.4.3):
    // every use of one — by operator, name, image, inline image or shading,
    // on a page or inside a form, appearance, pattern or Type 3 glyph.
    let (uses, unreadable_places) = super::colour_use::colour_uses(document);
    result.stats.color_spaces_checked = uses.len();
    for place in unreadable_places {
        result.add_error(unreadable(format!(
            "{place} could not be read; its colours were not checked"
        )));
    }
    if let Some(channels) = pdfa_profile_channels {
        // §6.2.4.3: DeviceRGB is usable only under an RGB output intent, and
        // DeviceCMYK only under a CMYK one; DeviceGray under either.
        use super::colour_use::Family;
        let mut reported = std::collections::HashSet::new();
        for u in &uses {
            let fits = match u.family {
                Family::DeviceRgb => channels == 3,
                Family::DeviceCmyk => channels == 4,
                _ => true,
            };
            if !fits && reported.insert(u.location.clone()) {
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::DeviceColorWithoutIntent,
                        format!(
                            "{} uses a device colour space ({}) its {channels}-channel \
                             output intent does not characterise",
                            u.location, u.how
                        ),
                    )
                    .with_clause("6.2.4.3"),
                );
            }
        }
    }
    if !has_output_intent {
        let mut reported = std::collections::HashSet::new();
        for u in uses.iter().filter(|u| u.family.is_device()) {
            // One error per place is enough.
            if reported.insert(u.location.clone()) {
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::DeviceColorWithoutIntent,
                        format!(
                            "{} uses a device colour space ({}) without /OutputIntents",
                            u.location, u.how
                        ),
                    )
                    .with_clause("6.2.3"),
                );
            }
        }
    }

    Ok(())
}

/// The channel count of the ICC profile the catalog's `/GTS_PDFA1` output
/// intent embeds, or `None` when it has no such intent.
pub(crate) fn pdfa_output_intent_channels(
    document: &PdfDocument,
    catalog: &std::collections::HashMap<String, Object>,
) -> Option<i64> {
    let resolve = |o: &Object| match o {
        Object::Reference(r) => document.load_object(*r).ok(),
        other => Some(other.clone()),
    };
    let intents = resolve(catalog.get("OutputIntents")?)?;
    intents
        .as_array()?
        .iter()
        .filter_map(resolve)
        .find_map(|intent| {
            let intent = intent.as_dict()?;
            if intent.get("S").and_then(|s| s.as_name()) != Some("GTS_PDFA1") {
                return None;
            }
            let profile = resolve(intent.get("DestOutputProfile")?)?;
            match profile {
                Object::Stream { dict, .. } => {
                    Some(dict.get("N").and_then(|n| n.as_integer()).unwrap_or(0))
                },
                _ => None,
            }
        })
}

/// Validate encryption (must be absent).
///
/// PDF/A documents must not be encrypted.
pub fn validate_encryption(
    document: &PdfDocument,
    _level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    // Check the trailer for /Encrypt entry
    let trailer = document.trailer();
    let is_encrypted = if let Object::Dictionary(trailer_dict) = trailer {
        trailer_dict.contains_key("Encrypt")
    } else {
        false
    };

    if is_encrypted {
        result.add_error(
            ComplianceError::new(
                ErrorCode::EncryptionNotAllowed,
                "PDF/A documents must not be encrypted",
            )
            .with_clause("6.1.4"),
        );
    }
    Ok(())
}

/// Validate transparency usage (PDF/A-1 restriction).
///
/// Note: Full transparency validation requires the rendering feature.
pub fn validate_transparency(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    if level.allows_transparency() {
        return Ok(());
    }

    // PDF/A-1 admits no transparency; every named way a page can use it is
    // found by `transparency::page_transparency` (graphics-state soft masks,
    // constant alpha and blend modes, transparency groups, soft-masked
    // images, through reachable form XObjects).
    for page_num in 0..document.page_count()? {
        for found in super::transparency::page_transparency(document, page_num)? {
            result.add_error(
                ComplianceError::new(ErrorCode::TransparencyNotAllowed, found.describe())
                    .with_location(format!("page {}", page_num + 1))
                    .with_clause("6.4"),
            );
        }
    }

    Ok(())
}

/// Validate document structure (for level A).
pub fn validate_structure(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    if !level.requires_structure() {
        return Ok(());
    }

    let catalog_dict = match get_catalog_dict(document)? {
        Some(d) => d,
        None => return Ok(()),
    };

    // Check for MarkInfo with Marked = true
    let is_marked = if let Some(mark_info) = catalog_dict.get("MarkInfo") {
        let resolved_mark_info = document.resolve_references(mark_info, 1)?;
        if let Object::Dictionary(mi) = resolved_mark_info {
            matches!(mi.get("Marked"), Some(Object::Boolean(true)))
        } else {
            false
        }
    } else {
        false
    };

    if !is_marked {
        result.add_error(
            ComplianceError::new(
                ErrorCode::MissingDocumentStructure,
                "Document must be marked (Tagged PDF) for PDF/A level A conformance",
            )
            .with_clause("6.8"),
        );
    }

    // Check for StructTreeRoot
    if !catalog_dict.contains_key("StructTreeRoot") {
        result.add_error(
            ComplianceError::new(
                ErrorCode::MissingDocumentStructure,
                "Document must have a structure tree for PDF/A level A conformance",
            )
            .with_clause("6.8"),
        );
    }

    // Marking the document tagged is not tagging it: every piece of content
    // must belong to a structure element through an MCID sequence, or be an
    // artifact — ISO 19005-2 §6.8.2, on the tagged-PDF rules of
    // ISO 32000-1 §14.8.2.2.
    let (untagged, unreadable_pages) = super::tagging::untagged_content(document);
    for place in unreadable_pages {
        result.add_error(unreadable(format!(
            "{place} could not be read; its tagging was not checked"
        )));
    }
    for u in untagged {
        result.add_error(
            ComplianceError::new(
                ErrorCode::InvalidStructureTree,
                format!(
                    "Page {} has {} content outside any tagged (MCID) sequence or artifact",
                    u.page, u.operator
                ),
            )
            .with_clause("6.8.2"),
        );
    }

    // Check for Lang (language specification)
    if !catalog_dict.contains_key("Lang") {
        result.add_error(
            ComplianceError::new(
                ErrorCode::MissingLanguage,
                "Document must specify a primary language for PDF/A level A conformance",
            )
            .with_clause("6.8.1"),
        );
    }

    Ok(())
}

/// Alternate presentations and presentation steps (must be absent in
/// PDF/A-2 and PDF/A-3): "There shall be no AlternatePresentations entry in
/// the document's name dictionary", and no page dictionary shall contain a
/// PresSteps entry (ISO 19005-2 §6.10, ISO 19005-3 §6.10).
pub fn validate_alternate_presentations(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    if level.part() == crate::compliance::PdfAPart::Part1 {
        return Ok(());
    }
    let Some(catalog_dict) = get_catalog_dict(document)? else {
        return Ok(());
    };
    if let Some(names) = catalog_dict.get("Names") {
        if let Object::Dictionary(names_dict) = document.resolve_references(names, 1)? {
            if names_dict.contains_key("AlternatePresentations") {
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::AlternatePresentationNotAllowed,
                        "The name dictionary has an AlternatePresentations entry",
                    )
                    .with_clause("6.10"),
                );
            }
        }
    }
    let page_refs = match document.all_page_refs() {
        Ok(refs) => refs,
        Err(e) => {
            result.add_error(unreadable(format!("the page tree could not be read: {e}")));
            return Ok(());
        },
    };
    let with_steps: Vec<String> = page_refs
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            document
                .load_object(**r)
                .ok()
                .and_then(|p| p.as_dict().map(|d| d.contains_key("PresSteps")))
                .unwrap_or(false)
        })
        .map(|(i, _)| (i + 1).to_string())
        .collect();
    if !with_steps.is_empty() {
        result.add_error(
            ComplianceError::new(
                ErrorCode::AlternatePresentationNotAllowed,
                format!("PresSteps is not permitted; on page {}", with_steps.join(", ")),
            )
            .with_clause("6.10"),
        );
    }
    Ok(())
}

/// Validate JavaScript (must be absent).
pub fn validate_javascript(
    document: &PdfDocument,
    _level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    let catalog_dict = match get_catalog_dict(document)? {
        Some(d) => d,
        None => return Ok(()),
    };

    // Check Names dictionary for JavaScript
    if let Some(names) = catalog_dict.get("Names") {
        let resolved_names = document.resolve_references(names, 1)?;
        if let Object::Dictionary(names_dict) = resolved_names {
            if names_dict.contains_key("JavaScript") {
                result.add_error(
                    ComplianceError::new(
                        ErrorCode::JavaScriptNotAllowed,
                        "JavaScript is not allowed in PDF/A documents",
                    )
                    .with_clause("6.6.1"),
                );
            }
        }
    }

    // A JavaScript action wherever one is attached: every owner of an
    // action, and every action its /Next chain reaches (§12.6).
    let page_refs = document.all_page_refs().unwrap_or_default();
    let load = |r| document.load_object(r).ok();
    for owner in crate::actions::action_owners(&catalog_dict, &page_refs, &load) {
        for trigger in crate::actions::triggers_reaching(&owner.dict, "JavaScript", &load) {
            result.add_error(
                ComplianceError::new(
                    ErrorCode::JavaScriptNotAllowed,
                    format!(
                        "JavaScript action under {trigger} of {} is not allowed in PDF/A documents",
                        owner.kind.describe()
                    ),
                )
                .with_clause("6.6.1"),
            );
        }
    }

    Ok(())
}

/// Validate embedded files (PDF/A-1/2 restriction, PDF/A-3 requirements).
pub fn validate_embedded_files(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    let catalog_dict = match get_catalog_dict(document)? {
        Some(d) => d,
        None => return Ok(()),
    };

    // Check Names dictionary for EmbeddedFiles
    let has_embedded_files = if let Some(names) = catalog_dict.get("Names") {
        let resolved_names = document.resolve_references(names, 1)?;
        if let Object::Dictionary(names_dict) = resolved_names {
            names_dict.contains_key("EmbeddedFiles")
        } else {
            false
        }
    } else {
        false
    };

    if has_embedded_files {
        if !level.allows_embedded_files() {
            result.add_error(
                ComplianceError::new(
                    ErrorCode::EmbeddedFileNotAllowed,
                    format!("Embedded files are not allowed in {} (only PDF/A-3)", level),
                )
                .with_clause("6.9"),
            );
        } else {
            // ISO 19005-3 §6.8: each embedded file shall be associated with
            // the document or a part of it through an /AF array. The arrays
            // read here are the catalog's and the pages'.
            let mut anchored: std::collections::HashSet<ObjectRef> =
                std::collections::HashSet::new();
            let owners = std::iter::once(Object::Dictionary(catalog_dict.clone())).chain(
                document
                    .all_page_refs()
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|r| document.load_object(r).ok()),
            );
            for owner in owners.collect::<Vec<_>>() {
                if let Some(af) = owner.as_dict().and_then(|d| d.get("AF")) {
                    if let Object::Array(specs) = document.resolve_references(af, 1)? {
                        anchored.extend(specs.iter().filter_map(|s| s.as_reference()));
                    }
                }
            }

            // Each embedded file is listed in an /AF array.
            if let Some(names) = catalog_dict.get("Names") {
                let resolved_names = document.resolve_references(names, 1)?;
                if let Object::Dictionary(names_dict) = resolved_names {
                    if let Some(ef) = names_dict.get("EmbeddedFiles") {
                        // The name tree's entries as written: resolving the
                        // tree resolves them too, and an association is by
                        // reference.
                        let load = |o: &Object| match o {
                            Object::Reference(r) => document.load_object(*r).ok(),
                            other => Some(other.clone()),
                        };
                        let raw_specs: Vec<Object> = load(ef)
                            .and_then(|t| t.as_dict().and_then(|d| d.get("Names")).cloned())
                            .and_then(|n| load(&n))
                            .and_then(|n| n.as_array().cloned())
                            .unwrap_or_default();
                        let resolved_ef = document.resolve_references(ef, 1)?;
                        if let Object::Dictionary(ef_dict) = resolved_ef {
                            if let Some(Object::Array(names_arr)) = ef_dict.get("Names") {
                                // Names array: [name1, filespec1, name2, filespec2, ...]
                                for idx in 0..names_arr.len() {
                                    if idx % 2 == 1 {
                                        // This is a filespec
                                        if raw_specs
                                            .get(idx)
                                            .and_then(|s| s.as_reference())
                                            .is_some_and(|r| !anchored.contains(&r))
                                        {
                                            result.add_error(
                                                ComplianceError::new(
                                                    ErrorCode::EmbeddedFileNotAllowed,
                                                    format!(
                                                        "Embedded file at index {} is not associated through an /AF array",
                                                        idx / 2
                                                    ),
                                                )
                                                .with_clause("6.8"),
                                            );
                                        }
                                        // Its /AFRelationship is checked by
                                        // `pdfa_objects::validate_af_relationships`.
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Validate annotations.
///
/// Note: Full annotation validation requires page access. This checks catalog-level
/// info about annotations.
pub fn validate_annotations(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    use super::types::PdfAPart;
    let part1 = level.part() == PdfAPart::Part1;
    // ISO 19005-1 §6.5.2 and ISO 19005-2 §6.3.1: types a PDF/A file may not
    // hold.
    let forbidden: &[&str] = if part1 {
        &["Sound", "Movie", "FileAttachment"]
    } else {
        &["Sound", "Movie", "Screen", "3D"]
    };
    // Table 165 annotation flags.
    const HIDDEN: i64 = 1 << 1;
    const PRINT: i64 = 1 << 2;
    const NO_VIEW: i64 = 1 << 5;
    const INVISIBLE: i64 = 1 << 0;

    for page in 0..document.page_count()? {
        let annots = page_annotations(document, page)?;
        for annot in annots {
            result.stats.annotations_checked += 1;
            let subtype = annot.get("Subtype").and_then(|s| s.as_name()).unwrap_or("");
            let at = |what: &str| format!("page {} {subtype} annotation {what}", page + 1);
            if forbidden.contains(&subtype) {
                result.add_error(
                    ComplianceError::new(ErrorCode::InvalidAnnotation, at("is not permitted"))
                        .with_clause(if part1 { "6.5.2" } else { "6.3.1" }),
                );
                continue;
            }
            // §6.5.3 / §6.3.2: the Print flag set; Hidden, Invisible,
            // NoView clear. A Popup inherits its parent's.
            if subtype != "Popup" {
                let flags = match annot.get("F") {
                    Some(f) => document.resolve_references(f, 1)?.as_integer().unwrap_or(0),
                    None => 0,
                };
                if flags & PRINT == 0 || flags & (HIDDEN | INVISIBLE | NO_VIEW) != 0 {
                    result.add_error(
                        ComplianceError::new(
                            ErrorCode::InvalidAnnotation,
                            at("must be printable and visible: its /F sets Print and clears \
                                Hidden, Invisible and NoView"),
                        )
                        .with_clause(if part1 { "6.5.3" } else { "6.3.2" }),
                    );
                }
            }
            // ISO 19005-2 §6.3.3: an appearance stream, except for a Popup,
            // a Link, or an annotation of zero area.
            if !part1 && subtype != "Popup" && subtype != "Link" {
                let zero_area = match annot.get("Rect") {
                    Some(r) => match document.resolve_references(r, 1)? {
                        Object::Array(r) if r.len() == 4 => {
                            let n = |i: usize| match &r[i] {
                                Object::Integer(v) => *v as f64,
                                Object::Real(v) => *v,
                                _ => 0.0,
                            };
                            n(2) == n(0) || n(3) == n(1)
                        },
                        _ => false,
                    },
                    None => true,
                };
                let has_normal = match annot.get("AP") {
                    Some(ap) => matches!(
                        document.resolve_references(ap, 1)?,
                        Object::Dictionary(ref d) if d.contains_key("N")
                    ),
                    None => false,
                };
                if !zero_area && !has_normal {
                    result.add_error(
                        ComplianceError::new(
                            ErrorCode::MissingAppearanceStream,
                            at("has no normal appearance stream"),
                        )
                        .with_clause("6.3.3"),
                    );
                }
            }
            // A Launch action, here or anywhere in its /Next chain, is
            // reported by `pdfa_objects::validate_actions`.
        }
    }
    Ok(())
}

/// Validate the file's version and structure against the level's base PDF.
///
/// ISO 19005-1 §6.1.2 makes a PDF/A-1 file a PDF 1.4 file: a header of
/// %PDF-1.4 or lower, no later catalog `/Version`, and none of the PDF 1.5 file
/// structures — object streams and cross-reference streams. PDF/A-2 and -3
/// are based on PDF 1.7, which every version this library reads is within.
pub fn validate_file_structure(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    use super::types::PdfAPart;
    if level.part() != PdfAPart::Part1 {
        return Ok(());
    }
    let error = |message: String| {
        ComplianceError::new(ErrorCode::FileStructureNotAllowed, message).with_clause("6.1.2")
    };
    let (major, minor) = document.version();
    if (major, minor) > (1, 4) {
        result
            .add_error(error(format!("the file declares PDF {major}.{minor}; PDF/A-1 is PDF 1.4")));
    }
    let table = document.xref_table();
    let compressed = table.all_object_numbers().any(|id| {
        table
            .get(id)
            .is_some_and(|e| e.in_use && e.entry_type == crate::xref::XRefEntryType::Compressed)
    });
    if compressed {
        result.add_error(error("the file stores objects in object streams (PDF 1.5)".into()));
    }
    let xref_stream = matches!(
        document.trailer().as_dict().and_then(|t| t.get("Type")),
        Some(Object::Name(t)) if t == "XRef"
    ) || document
        .trailer()
        .as_dict()
        .is_some_and(|t| t.contains_key("XRefStm"));
    if xref_stream {
        result.add_error(error("the file uses a cross-reference stream (PDF 1.5)".into()));
    }
    Ok(())
}

/// Validate optional content.
///
/// ISO 19005-1 §6.1.13 forbids `/OCProperties` in PDF/A-1. ISO 19005-2 §6.9
/// requires, where it is present, that every optional content configuration
/// dictionary (`/D` and each of `/Configs`) have a `/Name`, that the names be
/// unique, that `/D` have no `/AS`, and that every group in `/OCGs` appear in
/// `/D`'s `/Order`.
pub fn validate_optional_content(
    document: &PdfDocument,
    level: PdfALevel,
    result: &mut ValidationResult,
) -> Result<()> {
    use super::types::PdfAPart;
    let Some(catalog) = get_catalog_dict(document)? else {
        return Ok(());
    };
    let Some(oc) = catalog.get("OCProperties") else {
        return Ok(());
    };
    let error = |message: String, clause: &str| {
        ComplianceError::new(ErrorCode::OptionalContentIssue, message).with_clause(clause)
    };
    if level.part() == PdfAPart::Part1 {
        result.add_error(error("PDF/A-1 does not permit /OCProperties".into(), "6.1.13"));
        return Ok(());
    }
    let Object::Dictionary(oc) = document.resolve_references(oc, 1)? else {
        return Ok(());
    };
    let resolve_dict = |o: &Object| match o {
        Object::Reference(r) => document
            .load_object(*r)
            .ok()
            .and_then(|o| o.as_dict().cloned()),
        Object::Dictionary(d) => Some(d.clone()),
        _ => None,
    };
    let default = oc.get("D").and_then(resolve_dict);
    let mut configs: Vec<std::collections::HashMap<String, Object>> =
        default.iter().cloned().collect();
    if let Some(list) = oc.get("Configs") {
        if let Object::Array(list) = document.resolve_references(list, 1)? {
            configs.extend(list.iter().filter_map(resolve_dict));
        }
    }
    let mut names = std::collections::HashSet::new();
    for config in &configs {
        match config.get("Name").and_then(|n| n.as_string()) {
            None => result.add_error(error(
                "an optional content configuration dictionary has no /Name".into(),
                "6.9",
            )),
            Some(name) => {
                if !names.insert(name.to_vec()) {
                    result.add_error(error(
                        format!(
                            "two optional content configurations share the /Name {}",
                            String::from_utf8_lossy(name)
                        ),
                        "6.9",
                    ));
                }
            },
        }
    }
    if let Some(d) = &default {
        if d.contains_key("AS") {
            result.add_error(error(
                "the default optional content configuration /D has an /AS entry".into(),
                "6.9",
            ));
        }
        // Every group in /OCGs appears somewhere in /D's /Order, which may
        // nest arrays and label strings.
        let mut ordered = std::collections::HashSet::new();
        let mut stack: Vec<Object> = d.get("Order").cloned().into_iter().collect();
        let mut budget = 100_000usize;
        while let Some(item) = stack.pop() {
            budget = budget.saturating_sub(1);
            if budget == 0 {
                break;
            }
            match item {
                Object::Reference(r) => match document.load_object(r) {
                    Ok(Object::Array(inner)) => stack.extend(inner),
                    _ => {
                        ordered.insert(r);
                    },
                },
                Object::Array(inner) => stack.extend(inner),
                _ => {},
            }
        }
        if let Some(Object::Array(groups)) = oc
            .get("OCGs")
            .map(|g| document.resolve_references(g, 1))
            .transpose()?
        {
            let missing = groups
                .iter()
                .filter_map(|g| g.as_reference())
                .filter(|g| !ordered.contains(g))
                .count();
            if missing > 0 {
                result.add_error(error(
                    format!("{missing} optional content group(s) are not in /D's /Order"),
                    "6.9",
                ));
            }
        }
    }
    Ok(())
}

/// The annotation dictionaries of page `page`, each resolved.
fn page_annotations(
    document: &PdfDocument,
    page: usize,
) -> Result<Vec<std::collections::HashMap<String, Object>>> {
    let page_obj = document.get_page(page)?;
    let Some(annots) = page_obj.as_dict().and_then(|d| d.get("Annots")) else {
        return Ok(Vec::new());
    };
    let Object::Array(annots) = document.resolve_references(annots, 1)? else {
        return Ok(Vec::new());
    };
    Ok(annots
        .iter()
        .filter_map(|a| match a {
            Object::Reference(r) => document.load_object(*r).ok(),
            other => Some(other.clone()),
        })
        .filter_map(|a| a.as_dict().cloned())
        .collect())
}

/// The error for something a check could not read: the check did not cover
/// it, so the document cannot be called conformant.
fn unreadable(message: String) -> ComplianceError {
    ComplianceError::new(ErrorCode::UnreadableContent, message)
}

/// The document information dictionary's text entries, decoded, by key.
pub(crate) fn info_entries(document: &PdfDocument) -> Vec<(String, String)> {
    let info = document
        .trailer()
        .as_dict()
        .and_then(|t| t.get("Info"))
        .and_then(|i| match i {
            Object::Reference(r) => document.load_object(*r).ok(),
            other => Some(other.clone()),
        });
    let Some(Object::Dictionary(info)) = info else {
        return Vec::new();
    };
    let mut out: Vec<(String, String)> = info
        .iter()
        .filter_map(|(k, v)| match v {
            Object::String(b) => Some((k.clone(), crate::text_string::decode_text_string(b))),
            _ => None,
        })
        .collect();
    out.sort();
    out
}

/// How the Info entries disagree with the XMP packet under ISO 19005-1
/// §6.7.3, Table 1: one message per entry whose XMP equivalent is missing or
/// different. Dates are compared as moments, whatever zone each is written in.
pub(crate) fn info_xmp_mismatches(
    info: &[(String, String)],
    xmp: &crate::extractors::xmp::XmpMetadata,
) -> Vec<String> {
    use super::dates::same_moment;
    let mut out = Vec::new();
    for (key, value) in info {
        let (property, agrees) = match key.as_str() {
            "Title" => ("dc:title", xmp.dc_title.as_deref() == Some(value.as_str())),
            "Author" => {
                ("dc:creator", xmp.dc_creator.first().map(String::as_str) == Some(value.as_str()))
            },
            "Subject" => ("dc:description", xmp.dc_description.as_deref() == Some(value.as_str())),
            "Keywords" => ("pdf:Keywords", xmp.pdf_keywords.as_deref() == Some(value.as_str())),
            "Creator" => {
                ("xmp:CreatorTool", xmp.xmp_creator_tool.as_deref() == Some(value.as_str()))
            },
            "Producer" => ("pdf:Producer", xmp.pdf_producer.as_deref() == Some(value.as_str())),
            "CreationDate" => (
                "xmp:CreateDate",
                xmp.xmp_create_date
                    .as_deref()
                    .is_some_and(|x| same_moment(value, x)),
            ),
            "ModDate" => (
                "xmp:ModifyDate",
                xmp.xmp_modify_date
                    .as_deref()
                    .is_some_and(|x| same_moment(value, x)),
            ),
            _ => continue,
        };
        if !agrees {
            out.push(format!("Info /{key} is {value:?} but XMP {property} does not say the same"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validation_result_updates() {
        let mut result = ValidationResult::new(PdfALevel::A2b);

        validate_encryption_mock(&mut result, false);
        assert!(!result.has_errors());

        validate_encryption_mock(&mut result, true);
        assert!(result.has_errors());
    }

    fn validate_encryption_mock(result: &mut ValidationResult, is_encrypted: bool) {
        if is_encrypted {
            result.add_error(ComplianceError::new(
                ErrorCode::EncryptionNotAllowed,
                "Document is encrypted",
            ));
        }
    }

    #[test]
    fn test_validation_result_new() {
        let result = ValidationResult::new(PdfALevel::A1a);
        assert_eq!(result.level, PdfALevel::A1a);
        assert!(!result.is_compliant);
        assert!(result.errors.is_empty());
        assert!(result.warnings.is_empty());
    }

    #[test]
    fn test_validation_result_add_warning() {
        let mut result = ValidationResult::new(PdfALevel::A2b);
        result.add_warning(ComplianceWarning::new(WarningCode::PartialCheck, "Partial check only"));
        assert!(!result.warnings.is_empty());
        assert!(!result.has_errors());
    }

    #[test]
    fn test_validation_result_add_multiple_errors() {
        let mut result = ValidationResult::new(PdfALevel::A1b);
        result.add_error(ComplianceError::new(ErrorCode::EncryptionNotAllowed, "Encrypted"));
        result.add_error(ComplianceError::new(ErrorCode::JavaScriptNotAllowed, "Has JavaScript"));
        assert_eq!(result.errors.len(), 2);
        assert!(result.has_errors());
    }

    #[test]
    fn test_compliance_error_with_clause() {
        let error =
            ComplianceError::new(ErrorCode::MissingXmpMetadata, "No XMP").with_clause("6.7.2");
        assert_eq!(error.code, ErrorCode::MissingXmpMetadata);
        assert_eq!(error.clause.as_deref(), Some("6.7.2"));
    }

    #[test]
    fn test_compliance_warning_codes() {
        let warn = ComplianceWarning::new(
            WarningCode::MissingRecommendedMetadata,
            "Missing recommended metadata",
        );
        assert_eq!(warn.code, WarningCode::MissingRecommendedMetadata);

        let warn2 = ComplianceWarning::new(WarningCode::PartialCheck, "Partial");
        assert_eq!(warn2.code, WarningCode::PartialCheck);
    }

    #[test]
    fn test_all_error_codes_debug() {
        let codes = vec![
            ErrorCode::MissingXmpMetadata,
            ErrorCode::MissingPdfaIdentification,
            ErrorCode::FontNotEmbedded,
            ErrorCode::MissingOutputIntent,
            ErrorCode::DeviceColorWithoutIntent,
            ErrorCode::JavaScriptNotAllowed,
            ErrorCode::EncryptionNotAllowed,
            ErrorCode::TransparencyNotAllowed,
            ErrorCode::EmbeddedFileNotAllowed,
            ErrorCode::MissingDocumentStructure,
            ErrorCode::MissingLanguage,
            ErrorCode::MissingAppearanceStream,
        ];
        for code in codes {
            let debug = format!("{:?}", code);
            assert!(!debug.is_empty());
        }
    }

    #[test]
    fn test_pdfa_level_allows_transparency() {
        assert!(!PdfALevel::A1a.allows_transparency());
        assert!(!PdfALevel::A1b.allows_transparency());
        assert!(PdfALevel::A2a.allows_transparency());
        assert!(PdfALevel::A2b.allows_transparency());
        assert!(PdfALevel::A3a.allows_transparency());
    }

    #[test]
    fn test_pdfa_level_requires_structure() {
        assert!(PdfALevel::A1a.requires_structure());
        assert!(!PdfALevel::A1b.requires_structure());
        assert!(PdfALevel::A2a.requires_structure());
        assert!(!PdfALevel::A2b.requires_structure());
        assert!(PdfALevel::A3a.requires_structure());
        assert!(!PdfALevel::A3b.requires_structure());
    }

    #[test]
    fn test_pdfa_level_allows_embedded_files() {
        assert!(!PdfALevel::A1a.allows_embedded_files());
        assert!(!PdfALevel::A1b.allows_embedded_files());
        assert!(!PdfALevel::A2a.allows_embedded_files());
        assert!(!PdfALevel::A2b.allows_embedded_files());
        assert!(PdfALevel::A3a.allows_embedded_files());
        assert!(PdfALevel::A3b.allows_embedded_files());
    }
}
