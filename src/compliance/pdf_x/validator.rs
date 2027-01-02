//! PDF/X validator implementation.
//!
//! This module provides the main validator that coordinates all PDF/X compliance checks.

use super::types::{PdfXLevel, XComplianceError, XErrorCode, XValidationResult};
use crate::compliance::content_use::ContentRead;
use crate::compliance::resources::{walk_resources_with, ResourceWalk};
use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::Object;
use std::collections::HashMap;

/// Type alias for PDF dictionary.
type Dictionary = HashMap<String, Object>;

/// PDF/X compliance validator.
///
/// This validator checks PDF documents against PDF/X standards (ISO 15930)
/// for print production workflows.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::api::Pdf;
/// use pdf_oxide::compliance::{PdfXValidator, PdfXLevel};
///
/// let pdf = Pdf::open("document.pdf")?;
/// let validator = PdfXValidator::new(PdfXLevel::X1a2003);
/// let result = validator.validate(&pdf.document())?;
///
/// if result.is_compliant {
///     println!("Document is PDF/X-1a:2003 compliant");
/// } else {
///     for error in &result.errors {
///         println!("Violation: {}", error);
///     }
/// }
/// ```
#[derive(Debug, Clone)]
pub struct PdfXValidator {
    /// Target PDF/X level
    level: PdfXLevel,
    /// Whether to stop on first error
    stop_on_first_error: bool,
    /// Whether to include warnings
    include_warnings: bool,
}

impl PdfXValidator {
    /// Create a new PDF/X validator for the specified level.
    pub fn new(level: PdfXLevel) -> Self {
        Self {
            level,
            stop_on_first_error: false,
            include_warnings: true,
        }
    }

    /// Configure whether to stop validation on the first error.
    pub fn stop_on_first_error(mut self, stop: bool) -> Self {
        self.stop_on_first_error = stop;
        self
    }

    /// Configure whether to include warnings in the validation result.
    pub fn include_warnings(mut self, include: bool) -> Self {
        self.include_warnings = include;
        self
    }

    /// Validate a PDF document against the configured PDF/X level.
    pub fn validate(&self, document: &PdfDocument) -> Result<XValidationResult> {
        let mut result = XValidationResult::new(self.level);
        result.unchecked_rules = Self::unchecked_rules(self.level);

        // Run all validation checks
        self.validate_output_intent(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_metadata(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_info_dict(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_encryption(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_page_boxes(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_transparency(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        let walk = walk_resources_with(document, ContentRead::DrawingAndText);
        self.validate_colors(document, &walk, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_fonts(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_annotations(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        self.validate_actions(document, &mut result)?;
        if self.should_stop(&result) {
            return Ok(self.finalize_result(result));
        }

        super::objects::validate_objects(self.level, document, &walk, &mut result)?;

        Ok(self.finalize_result(result))
    }

    /// Validate output intent requirements.
    fn validate_output_intent(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        let catalog = match self.get_catalog_dict(document)? {
            Some(d) => d,
            None => {
                result.add_error(XComplianceError::new(
                    XErrorCode::OutputIntentMissing,
                    "Document catalog is invalid",
                ));
                return Ok(());
            },
        };

        // Check for OutputIntents array
        let output_intents = match catalog.get("OutputIntents") {
            Some(Object::Array(arr)) => arr.clone(),
            Some(Object::Reference(r)) => {
                // Dereference if needed
                match document.load_object(*r)? {
                    Object::Array(arr) => arr,
                    _ => {
                        result.add_error(
                            XComplianceError::new(
                                XErrorCode::OutputIntentMissing,
                                "OutputIntents must be an array",
                            )
                            .with_clause("6.2.2"),
                        );
                        return Ok(());
                    },
                }
            },
            _ => {
                result.add_error(
                    XComplianceError::new(
                        XErrorCode::OutputIntentMissing,
                        "OutputIntents array is required for PDF/X",
                    )
                    .with_clause("6.2.2"),
                );
                return Ok(());
            },
        };

        if output_intents.is_empty() {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::OutputIntentMissing,
                    "OutputIntents array is empty",
                )
                .with_clause("6.2.2"),
            );
            return Ok(());
        }

        // Check for GTS_PDFX output intent
        let mut found_pdfx_intent = false;
        let mut seen = std::collections::HashSet::new();
        for intent_obj in &output_intents {
            // An intent listed again has nothing more to say.
            if intent_obj.as_reference().is_some_and(|r| !seen.insert(r)) {
                continue;
            }
            let intent = document.resolve_shared(intent_obj)?;
            let Object::Dictionary(intent) = &*intent else {
                continue;
            };

            // Check S (subtype) key
            if let Some(Object::Name(s)) = intent.get("S") {
                if s == "GTS_PDFX" {
                    found_pdfx_intent = true;

                    // Check OutputConditionIdentifier
                    if !intent.contains_key("OutputConditionIdentifier") {
                        result.add_error(
                            XComplianceError::new(
                                XErrorCode::OutputConditionMissing,
                                "OutputConditionIdentifier is required in output intent",
                            )
                            .with_clause("6.2.2"),
                        );
                    }

                    // Store output intent info in stats
                    if let Some(Object::String(oci)) = intent.get("OutputConditionIdentifier") {
                        result.stats.output_intent = Some(String::from_utf8_lossy(oci).to_string());
                    }

                    // The characterisation the intent gives the output
                    // condition. X-4, X-5g/n and X-6 embed it as
                    // /DestOutputProfile (ISO 15930-7 §6.2.3); X-4p and X-5pg
                    // name an external one with /DestOutputProfileRef and
                    // embed none; X-1a and X-3 embed it when the condition is
                    // not a registered one, which "Custom" says.
                    let embedded = intent.contains_key("DestOutputProfile");
                    let external = intent.contains_key("DestOutputProfileRef");
                    let custom = matches!(
                        intent.get("OutputConditionIdentifier"),
                        Some(Object::String(oci)) if oci.as_slice() == b"Custom"
                    );
                    match self.level {
                        PdfXLevel::X4p | PdfXLevel::X5pg => {
                            if embedded || !external {
                                result.add_error(
                                    XComplianceError::new(
                                        XErrorCode::OutputIntentInvalid,
                                        format!(
                                            "a {} output intent names its profile with \
                                             /DestOutputProfileRef and embeds none",
                                            self.level
                                        ),
                                    )
                                    .with_clause("6.2.3"),
                                );
                            }
                        },
                        PdfXLevel::X4 | PdfXLevel::X5g | PdfXLevel::X5n | PdfXLevel::X6 => {
                            if !embedded {
                                result.add_error(
                                    XComplianceError::new(
                                        XErrorCode::IccProfileMissing,
                                        format!(
                                            "a {} output intent embeds its ICC profile as \
                                             /DestOutputProfile",
                                            self.level
                                        ),
                                    )
                                    .with_clause("6.2.3"),
                                );
                            }
                        },
                        _ => {
                            if custom && !embedded {
                                result.add_error(
                                    XComplianceError::new(
                                        XErrorCode::IccProfileMissing,
                                        "an output intent for an unregistered (Custom) output \
                                         condition embeds its ICC profile as /DestOutputProfile",
                                    )
                                    .with_clause("6.2.2"),
                                );
                            }
                        },
                    }

                    break;
                }
            }
        }

        if !found_pdfx_intent {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::OutputIntentInvalid,
                    "GTS_PDFX output intent is required",
                )
                .with_clause("6.2.2"),
            );
        }

        Ok(())
    }

    /// Validate XMP metadata requirements.
    fn validate_metadata(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        let catalog = match self.get_catalog_dict(document)? {
            Some(d) => d,
            None => return Ok(()),
        };

        // Metadata became required with PDF/X-4; the parts based on PDF 1.3
        // and 1.4 identify a file in its Info dictionary.
        if !catalog.contains_key("Metadata") {
            if !self.level.is_identified_in_xmp() {
                return Ok(());
            }
            result.add_error(
                XComplianceError::new(
                    XErrorCode::XmpMetadataMissing,
                    "XMP metadata stream is required for PDF/X",
                )
                .with_clause("6.7.2"),
            );
        }

        // Parse XMP and validate PDF/X identification (pdfxid:GTS_PDFXVersion)
        match crate::extractors::xmp::XmpExtractor::extract(document) {
            Ok(Some(xmp)) => {
                let pdfx_version = xmp.custom.get("pdfxid:GTS_PDFXVersion");

                // From PDF/X-4 the XMP identification is the one that
                // counts (ISO 15930-7 §6.7.2); earlier levels are identified
                // in the Info dictionary, and an XMP one that says otherwise
                // is a warning.
                let xmp_identified = self.level.is_identified_in_xmp();
                let report = |result: &mut XValidationResult, message: String| {
                    let clause = "6.7.2";
                    if xmp_identified {
                        result.add_error(
                            XComplianceError::new(XErrorCode::XmpMetadataInvalid, message)
                                .with_clause(clause),
                        );
                    } else {
                        result.add_warning(
                            XComplianceError::warning(XErrorCode::XmpMetadataInvalid, message)
                                .with_clause(clause),
                        );
                    }
                };
                if pdfx_version.is_none() {
                    if xmp_identified {
                        report(
                            result,
                            "XMP metadata missing pdfxid:GTS_PDFXVersion identification"
                                .to_string(),
                        );
                    }
                } else if let Some(version_str) = pdfx_version {
                    // Validate version matches declared level
                    let expected = self.level.xmp_version();
                    if version_str != expected {
                        report(
                            result,
                            format!(
                                "XMP pdfxid:GTS_PDFXVersion is '{}' but validating against {} (expected '{}')",
                                version_str, self.level, expected
                            ),
                        );
                    }

                    // Try to detect level from XMP
                    if let Some(detected) = PdfXLevel::from_gts_version(version_str) {
                        if result.detected_level.is_none() {
                            result.detected_level = Some(detected);
                        }
                    }
                }
            },
            Ok(None) => {
                result.add_warning(
                    XComplianceError::warning(
                        XErrorCode::XmpMetadataInvalid,
                        "Could not extract XMP metadata for PDF/X identification",
                    )
                    .with_clause("6.7.2"),
                );
            },
            Err(_) => {
                result.add_warning(
                    XComplianceError::warning(
                        XErrorCode::XmpMetadataInvalid,
                        "Failed to parse XMP metadata for PDF/X identification",
                    )
                    .with_clause("6.7.2"),
                );
            },
        }

        Ok(())
    }

    /// Validate Info dictionary requirements.
    fn validate_info_dict(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        let info = match self.get_info_dict(document)? {
            Some(d) => d,
            None => {
                // Up to PDF/X-3 the Info dictionary identifies the file; from
                // PDF/X-4 the XMP metadata does.
                let missing = if self.level.is_identified_in_xmp() {
                    XComplianceError::warning(
                        XErrorCode::GtsPdfxVersionMissing,
                        "Info dictionary not found",
                    )
                } else {
                    XComplianceError::new(
                        XErrorCode::GtsPdfxVersionMissing,
                        "Info dictionary not found; it identifies a PDF/X-1a or PDF/X-3 file",
                    )
                    .with_clause("6.7.5")
                };
                result.add_error(missing);
                return Ok(());
            },
        };

        // The identification: the version, and for PDF/X-1a:2001 alone the
        // conformance level beside it.
        let text = |key: &str| match info.get(key).map(|v| document.resolve_object(v)) {
            Some(Ok(Object::String(value))) => Some(String::from_utf8_lossy(&value).into_owned()),
            _ => None,
        };
        let version = text("GTS_PDFXVersion");
        let conformance = text("GTS_PDFXConformance");
        if let Some(detected) = version.as_deref().and_then(PdfXLevel::from_gts_version) {
            result.detected_level = Some(detected);
        }
        if let Some((want_version, want_conformance)) = self.level.info_identification() {
            let checks = [
                (
                    "GTS_PDFXVersion",
                    XErrorCode::GtsPdfxVersionMissing,
                    version,
                    Some(want_version),
                ),
                (
                    "GTS_PDFXConformance",
                    XErrorCode::GtsPdfxConformanceMissing,
                    conformance,
                    want_conformance,
                ),
            ];
            for (key, code, found, wanted) in checks {
                let Some(wanted) = wanted else { continue };
                let message = match found {
                    Some(found) if found.trim() == wanted => continue,
                    Some(found) => format!(
                        "Info /{key} is ({found}); it is ({wanted}) in a {} file",
                        self.level
                    ),
                    None => format!("Info /{key} is required, ({wanted}) for {}", self.level),
                };
                result.add_error(XComplianceError::new(code, message).with_clause("6.7.5"));
            }
        }

        // ISO 15930 §6.7.5: /Trapped is required, and is /True or /False —
        // a file whose trapping state is /Unknown is not ready for print.
        let trapped = info.get("Trapped").and_then(|t| t.as_name());
        if !matches!(trapped, Some("True" | "False")) {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::TrappedKeyMissing,
                    match trapped {
                        Some(other) => format!("Info /Trapped is /{other}; it is /True or /False"),
                        None => "Info /Trapped is required, /True or /False".to_string(),
                    },
                )
                .with_clause("6.7.5"),
            );
        }

        Ok(())
    }

    /// Validate encryption (not allowed in PDF/X).
    fn validate_encryption(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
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
                XComplianceError::new(
                    XErrorCode::EncryptionNotAllowed,
                    "Encryption is not allowed in PDF/X documents",
                )
                .with_clause("6.1.12"),
            );
        }
        Ok(())
    }

    /// Validate page box requirements.
    fn validate_page_boxes(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        let page_count = document.page_count()?;
        result.stats.pages_checked = page_count;

        for page_num in 0..page_count {
            if let Ok(page_dict) = self.get_page_dict(document, page_num) {
                // Check MediaBox (required)
                if !page_dict.contains_key("MediaBox") {
                    result.add_error(
                        XComplianceError::new(XErrorCode::MediaBoxMissing, "MediaBox is required")
                            .with_page(page_num)
                            .with_clause("6.1.1"),
                    );
                }

                // Check TrimBox or ArtBox (at least one required for PDF/X)
                let has_trim = page_dict.contains_key("TrimBox");
                let has_art = page_dict.contains_key("ArtBox");

                if !has_trim && !has_art {
                    result.add_error(
                        XComplianceError::new(
                            XErrorCode::TrimOrArtBoxMissing,
                            "Either TrimBox or ArtBox is required for PDF/X",
                        )
                        .with_page(page_num)
                        .with_clause("6.1.1"),
                    );
                }

                // Validate box relationships: TrimBox ⊆ BleedBox ⊆ MediaBox
                if let Some(media_box) = Self::parse_box(page_dict.get("MediaBox")) {
                    let bleed_box = Self::parse_box(page_dict.get("BleedBox"));
                    let trim_box = Self::parse_box(page_dict.get("TrimBox"));
                    let art_box = Self::parse_box(page_dict.get("ArtBox"));

                    // BleedBox must be within MediaBox
                    if let Some(bb) = bleed_box {
                        if !Self::box_contains(&media_box, &bb) {
                            result.add_error(
                                XComplianceError::new(
                                    XErrorCode::BleedBoxInvalid,
                                    "BleedBox extends beyond MediaBox",
                                )
                                .with_page(page_num)
                                .with_clause("6.1.1"),
                            );
                        }

                        // TrimBox must be within BleedBox (if BleedBox exists)
                        if let Some(tb) = trim_box {
                            if !Self::box_contains(&bb, &tb) {
                                result.add_error(
                                    XComplianceError::new(
                                        XErrorCode::TrimBoxInvalid,
                                        "TrimBox extends beyond BleedBox",
                                    )
                                    .with_page(page_num)
                                    .with_clause("6.1.1"),
                                );
                            }
                        }
                    }

                    // TrimBox must be within MediaBox
                    if let Some(tb) = trim_box {
                        if !Self::box_contains(&media_box, &tb) {
                            result.add_error(
                                XComplianceError::new(
                                    XErrorCode::TrimBoxInvalid,
                                    "TrimBox extends beyond MediaBox",
                                )
                                .with_page(page_num)
                                .with_clause("6.1.1"),
                            );
                        }
                    }

                    // ArtBox must be within MediaBox
                    if let Some(ab) = art_box {
                        if !Self::box_contains(&media_box, &ab) {
                            result.add_error(
                                XComplianceError::new(
                                    XErrorCode::BoxesInconsistent,
                                    "ArtBox extends beyond MediaBox",
                                )
                                .with_page(page_num)
                                .with_clause("6.1.1"),
                            );
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Validate transparency requirements.
    fn validate_transparency(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        // Only check if transparency is not allowed for this level
        if self.level.allows_transparency() {
            return Ok(());
        }

        // Every way a page uses transparency — the page's /Group (direct or
        // indirect), and the ExtGState, form-group and image soft-mask entries
        // of its resources and of every form XObject reachable from them. The
        // page's own ExtGState dictionary alone missed all of it one form
        // deep, and a /Group given by reference.
        use crate::compliance::transparency::{PageTransparency, TransparencyUse};
        let mut transparency = PageTransparency::of(document);
        for page_num in 0..document.page_count()? {
            let goes_on = transparency.each_on_page(page_num, |found| {
                let code = match found {
                    TransparencyUse::SoftMask(_) => XErrorCode::SMaskNotAllowed,
                    TransparencyUse::ImageSoftMask { .. } => XErrorCode::SoftMaskNotAllowed,
                    TransparencyUse::BlendMode { .. } => XErrorCode::BlendModeNotAllowed,
                    TransparencyUse::PageGroup
                    | TransparencyUse::FormGroup(_)
                    | TransparencyUse::Alpha { .. } => XErrorCode::TransparencyNotAllowed,
                };
                result.add_error(
                    XComplianceError::new(
                        code,
                        format!(
                            "{} (transparency is not allowed in this PDF/X level)",
                            found.describe()
                        ),
                    )
                    .with_page(page_num)
                    .with_clause("6.3"),
                );
                result.stats.has_transparency = true;
                result.errors.len() <= crate::compliance::findings::MAX_FINDINGS
            })?;
            if !goes_on {
                break;
            }
        }

        Ok(())
    }

    /// Validate color space requirements.
    fn validate_colors(
        &self,
        document: &PdfDocument,
        walk: &ResourceWalk,
        result: &mut XValidationResult,
    ) -> Result<()> {
        // PDF/X-1a allows only CMYK, grey and spot colours (ISO 15930-4
        // §6.2.3): every use of an RGB space — an `rg`/`RG` operator, a named
        // space, an image, an inline image or a shading, on a page or inside
        // any form, appearance, pattern or Type 3 glyph — is an error.
        if !self.level.allows_rgb() {
            let (uses, unreadable) = crate::compliance::colour_use::colour_uses(document, walk);
            for place in unreadable {
                result.add_error(XComplianceError::new(
                    XErrorCode::UnreadableContent,
                    format!("{place} could not be read; its colours were not checked"),
                ));
            }
            let mut reported = std::collections::HashSet::new();
            for u in uses {
                let space = format!("{:?}", u.family);
                if !result.stats.color_spaces_found.contains(&space) {
                    result.stats.color_spaces_found.push(space);
                }
                if u.family.is_rgb() && reported.insert((u.location.clone(), u.how.clone())) {
                    result.add_error(
                        XComplianceError::new(
                            XErrorCode::RgbColorNotAllowed,
                            format!(
                                "RGB colour ({}, {}) not allowed in PDF/X-1a",
                                u.how, u.location
                            ),
                        )
                        .with_clause("6.2.3"),
                    );
                }
            }
        }

        // Check for device-dependent colors without output intent
        // and validate ICC profiles in color space resources
        let has_output_intent = result.stats.output_intent.is_some();
        let page_count2 = document.page_count()?;
        for page_num in 0..page_count2 {
            if let Ok(page_dict) = self.get_page_dict(document, page_num) {
                let Some(resources) = page_dict.get("Resources") else {
                    continue;
                };
                let resources = document.resolve_shared(resources)?;
                let Object::Dictionary(resources) = &*resources else {
                    continue;
                };

                if let Some(colorspaces_obj) = resources.get("ColorSpace") {
                    let colorspaces = document.resolve_shared(colorspaces_obj)?;
                    let Object::Dictionary(colorspaces) = &*colorspaces else {
                        continue;
                    };

                    // Sorted by resource name so the emitted error order is
                    // stable; see the ColorSpace sweep above.
                    let mut sorted_cs: Vec<&String> = colorspaces.keys().collect();
                    sorted_cs.sort();
                    for cs_name in sorted_cs {
                        let Some(cs_obj) = colorspaces.get(cs_name) else {
                            continue;
                        };
                        let cs_type = self.get_colorspace_name(cs_obj, document)?;

                        // Device-dependent colors without output intent
                        if !has_output_intent
                            && (cs_type == "DeviceRGB"
                                || cs_type == "DeviceCMYK"
                                || cs_type == "DeviceGray")
                        {
                            result.add_error(
                                XComplianceError::new(
                                    XErrorCode::DeviceColorWithoutIntent,
                                    format!(
                                        "Device color space '{}' ({}) used without output intent",
                                        cs_name, cs_type
                                    ),
                                )
                                .with_page(page_num)
                                .with_clause("6.2.3"),
                            );
                        }

                        // Validate ICCBased color space profiles
                        if cs_type == "ICCBased" {
                            self.validate_icc_profile(cs_obj, cs_name, page_num, document, result)?;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Every font any resource dictionary the pages use holds — the page's
    /// own or inherited ones, and those of forms, Type 3 fonts, patterns and
    /// annotation appearances — must be embedded, the Standard 14 included
    /// (ISO 15930-7 §6.3.5); a Type 0 font's program is its descendant's.
    /// What cannot be read is reported, not passed.
    fn validate_fonts(&self, document: &PdfDocument, result: &mut XValidationResult) -> Result<()> {
        let walk = crate::compliance::resources::walk_resources(document);
        for place in walk.unreadable_resources() {
            result.add_error(XComplianceError::new(
                XErrorCode::UnreadableContent,
                format!("{place} could not be read; its fonts were not checked"),
            ));
        }
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut lists = crate::compliance::resources::ListsSeen::default();
        for scope in &walk.scopes {
            if !lists.is_new(&scope.resources, "Font") {
                continue;
            }
            let Some(fonts) = scope.resources.get("Font") else {
                continue;
            };
            let fonts = document.resolve_shared(fonts).ok();
            let Some(Object::Dictionary(fonts)) = fonts.as_deref() else {
                continue;
            };
            // Sorted by resource name so the emitted error order is stable.
            let mut names: Vec<&String> = fonts.keys().collect();
            names.sort();
            for name in names {
                let font = match &fonts[name] {
                    Object::Reference(r) => {
                        if !seen.insert(r.id) {
                            continue;
                        }
                        match document.load_object_shared(*r) {
                            Ok(o) => crate::document::Resolved::Shared(o),
                            Err(e) => {
                                result.add_error(XComplianceError::new(
                                    XErrorCode::UnreadableContent,
                                    format!(
                                        "font {name} ({} 0 R, {}) could not be read ({e})",
                                        r.id, scope.location
                                    ),
                                ));
                                continue;
                            },
                        }
                    },
                    other => crate::document::Resolved::Borrowed(other),
                };
                result.stats.fonts_checked += 1;
                if font
                    .as_dict()
                    .and_then(|d| d.get("Subtype"))
                    .and_then(Object::as_name)
                    == Some("Type3")
                {
                    result.add_error(
                        XComplianceError::new(
                            XErrorCode::Type3FontNotAllowed,
                            format!(
                                "Type 3 font '{name}' ({}) not allowed in PDF/X",
                                scope.location
                            ),
                        )
                        .with_clause("6.3.5"),
                    );
                    continue;
                }
                match crate::compliance::validators::unembedded_font(&font, document, &mut seen)? {
                    None => result.stats.fonts_embedded += 1,
                    Some((base_font, subtype)) => result.add_error(
                        XComplianceError::new(
                            XErrorCode::FontNotEmbedded,
                            format!(
                                "Font '{name}' ({base_font}, {subtype}, {}) must be embedded",
                                scope.location
                            ),
                        )
                        .with_clause("6.3.5"),
                    ),
                }
            }
        }
        Ok(())
    }

    /// Validate annotation requirements.
    fn validate_annotations(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        let page_count = document.page_count()?;
        // An annotation is on one page (§12.5.2): one that is listed again, and a list
        // that several pages name, has been looked at.
        let mut seen = std::collections::HashSet::new();
        for page_num in 0..page_count {
            let page = document.page_object(page_num).ok();
            if let Some(Object::Dictionary(page_dict)) = page.as_deref() {
                let Some(annots) = page_dict.get("Annots") else {
                    continue;
                };
                if annots.as_reference().is_some_and(|r| !seen.insert(r)) {
                    continue;
                }
                let annots = document.resolve_shared(annots)?;

                for annot_obj in annots.as_array().into_iter().flatten() {
                    if annot_obj.as_reference().is_some_and(|r| !seen.insert(r)) {
                        continue;
                    }
                    result.stats.annotations_checked += 1;

                    let annot = document.resolve_shared(annot_obj)?;
                    let Object::Dictionary(annot) = &*annot else {
                        continue;
                    };

                    // Check annotation subtype
                    if let Some(Object::Name(subtype)) = annot.get("Subtype") {
                        // Only TrapNet and PrinterMark are allowed in PDF/X
                        // Other allowed: Link (with restrictions), Widget (form fields)
                        match subtype.as_str() {
                            "TrapNet" | "PrinterMark" => {
                                // Allowed
                            },
                            "Link" | "Widget" => {
                                // Allowed with restrictions - check appearance
                                if !annot.contains_key("AP") {
                                    result.add_warning(
                                        XComplianceError::warning(
                                            XErrorCode::AnnotationNotAllowed,
                                            format!(
                                                "{} annotation should have appearance stream",
                                                subtype
                                            ),
                                        )
                                        .with_page(page_num),
                                    );
                                }
                            },
                            _ => {
                                // Other annotation types may not be allowed
                                // (depends on specific PDF/X level requirements)
                                result.add_warning(
                                    XComplianceError::warning(
                                        XErrorCode::AnnotationNotAllowed,
                                        format!(
                                            "Annotation type '{}' may not be allowed in PDF/X",
                                            subtype
                                        ),
                                    )
                                    .with_page(page_num),
                                );
                            },
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Validate action requirements.
    fn validate_actions(
        &self,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        let catalog = match self.get_catalog_dict(document)? {
            Some(d) => d,
            None => return Ok(()),
        };

        // Check for JavaScript in Names dictionary
        if let Some(names_obj) = catalog.get("Names") {
            let names = match names_obj {
                Object::Dictionary(d) => d.clone(),
                Object::Reference(r) => match document.load_object(*r)? {
                    Object::Dictionary(d) => d,
                    _ => HashMap::new(),
                },
                _ => HashMap::new(),
            };
            if names.contains_key("JavaScript") {
                result.add_error(
                    XComplianceError::new(
                        XErrorCode::JavaScriptNotAllowed,
                        "JavaScript is not allowed in PDF/X documents",
                    )
                    .with_clause("6.6.1"),
                );
            }
        }

        // Every action wherever it is attached, with its /Next chain (§12.6).
        let page_refs = document.all_page_refs().unwrap_or_default();
        let load = |r| document.load_object_shared(r).ok();
        let mut reader = crate::actions::ActionReader::new(&load);
        for owner in crate::actions::action_owners(&catalog, &page_refs, &load) {
            for (trigger, action) in reader.triggers(owner.dict()) {
                for action_type in reader.types(&action) {
                    let at = format!("under {trigger} of {}", owner.kind.describe());
                    match action_type.as_str() {
                        "JavaScript" => result.add_error(
                            XComplianceError::new(
                                XErrorCode::JavaScriptNotAllowed,
                                format!("JavaScript action {at} is not allowed in PDF/X"),
                            )
                            .with_clause("6.6.1"),
                        ),
                        "Launch" | "Sound" | "Movie" | "ImportData" | "ResetForm"
                        | "SubmitForm" => result.add_error(
                            XComplianceError::new(
                                XErrorCode::ActionNotAllowed,
                                format!("Action type '{action_type}' {at} is not allowed in PDF/X"),
                            )
                            .with_clause("6.6.1"),
                        ),
                        _ => {},
                    }
                }
            }
        }

        if reader.is_spent() {
            result.add_error(XComplianceError::new(
                XErrorCode::UnreadableContent,
                "the document has more actions than are checked",
            ));
        }

        // Check AA (Additional Actions)
        if catalog.contains_key("AA") {
            result.add_warning(XComplianceError::warning(
                XErrorCode::ActionNotAllowed,
                "Additional actions (AA) may not be compatible with PDF/X",
            ));
        }

        Ok(())
    }

    // Helper methods

    fn get_catalog_dict(&self, document: &PdfDocument) -> Result<Option<Dictionary>> {
        let catalog = document.catalog()?;
        match catalog {
            Object::Dictionary(d) => Ok(Some(d)),
            _ => Ok(None),
        }
    }

    /// Get the Info dictionary from the trailer.
    fn get_info_dict(&self, document: &PdfDocument) -> Result<Option<Dictionary>> {
        let trailer = document.trailer();
        let trailer_dict = match trailer {
            Object::Dictionary(d) => d,
            _ => return Ok(None),
        };

        // Get /Info reference
        let info_ref = match trailer_dict.get("Info") {
            Some(Object::Reference(r)) => *r,
            Some(Object::Dictionary(d)) => return Ok(Some(d.clone())),
            _ => return Ok(None),
        };

        // Load the Info dictionary
        let info_obj = document.load_object(info_ref)?;
        match info_obj {
            Object::Dictionary(d) => Ok(Some(d)),
            _ => Ok(None),
        }
    }

    /// The dictionary of page `page_num`, found by the document's own
    /// page-tree walk. That walk refuses a non-positive `/Count` as a subtree
    /// size and a node that is its own descendant (ISO 32000-1:2008
    /// §7.7.3.2), and applies the inherited attributes of §7.7.3.4; the
    /// validator's previous hand-rolled descent did none of the three.
    fn get_page_dict(&self, document: &PdfDocument, page_num: usize) -> Result<Dictionary> {
        match document.get_page(page_num)? {
            Object::Dictionary(d) => Ok(d),
            other => Err(Error::InvalidPdf(format!(
                "page {page_num} is a {}, not a dictionary",
                other.type_name()
            ))),
        }
    }

    fn get_colorspace_name(&self, cs: &Object, document: &PdfDocument) -> Result<String> {
        // An object holds no reference in place of its value (§7.3.10); a
        // file may still have one, and it may lead back to itself.
        const MAX_REFERENCES: usize = 16;
        let mut cs = crate::document::Resolved::Borrowed(cs);
        for _ in 0..MAX_REFERENCES {
            let Some(reference) = cs.as_reference() else {
                break;
            };
            cs = crate::document::Resolved::Shared(document.load_object_shared(reference)?);
        }
        let family = match &*cs {
            Object::Array(items) => items.first(),
            name => Some(name),
        };
        let name = family.and_then(Object::as_name).unwrap_or("Unknown");
        Ok(name.to_string())
    }

    /// Parse a PDF rectangle array [llx, lly, urx, ury] into [f64; 4].
    fn parse_box(obj: Option<&Object>) -> Option<[f64; 4]> {
        let arr = match obj? {
            Object::Array(a) => a,
            _ => return None,
        };
        if arr.len() < 4 {
            return None;
        }
        let to_f64 = |o: &Object| -> Option<f64> {
            match o {
                Object::Real(v) => Some(*v),
                Object::Integer(v) => Some(*v as f64),
                _ => None,
            }
        };
        // `box_contains` compares corner by corner, so the corners must be in
        // the order it assumes. §7.9.5 lets a file give either diagonal, and a
        // reversed /TrimBox then fails containment against a /BleedBox that
        // does contain it — a compliance error raised against a conforming
        // file, which sends someone to repair what is already correct.
        Some(crate::geometry::normalized_corners(
            to_f64(&arr[0])?,
            to_f64(&arr[1])?,
            to_f64(&arr[2])?,
            to_f64(&arr[3])?,
        ))
    }

    /// Check if outer box fully contains inner box (with 0.01pt tolerance).
    fn box_contains(outer: &[f64; 4], inner: &[f64; 4]) -> bool {
        const TOLERANCE: f64 = 0.01;
        // outer[0] <= inner[0] (left)
        // outer[1] <= inner[1] (bottom)
        // outer[2] >= inner[2] (right)
        // outer[3] >= inner[3] (top)
        (outer[0] - TOLERANCE) <= inner[0]
            && (outer[1] - TOLERANCE) <= inner[1]
            && (outer[2] + TOLERANCE) >= inner[2]
            && (outer[3] + TOLERANCE) >= inner[3]
    }

    /// Validate an ICCBased color space profile stream.
    fn validate_icc_profile(
        &self,
        cs_obj: &Object,
        cs_name: &str,
        page_num: usize,
        document: &PdfDocument,
        result: &mut XValidationResult,
    ) -> Result<()> {
        // ICCBased is [/ICCBased, stream_ref]
        let cs = document.resolve_shared(cs_obj)?;
        let Object::Array(arr) = &*cs else {
            return Ok(());
        };
        if arr.len() < 2 {
            return Ok(());
        }

        // Get the ICC profile stream dictionary. Per ISO 32000-1 §8.6.5.5 an
        // ICCBased colour space is `[ /ICCBased stream ]` — the profile is
        // always embedded as a STREAM object, so the resolved object is
        // `Object::Stream { dict, .. }`, not a bare `Object::Dictionary`. Accept
        // both (a `Dictionary` only arises from a malformed/inline form); reading
        // /N from the stream's dictionary is what the check below needs. Failing
        // to handle `Object::Stream` here caused a false XCOLOR-005 on every
        // conforming ICCBased profile (e.g. the Ghent Workgroup PDF/X-4 suite).
        let profile = document.resolve_shared(&arr[1])?;
        let Some(profile_dict) = profile.as_dict() else {
            if arr[1].as_reference().is_some() {
                result.add_error(
                    XComplianceError::new(
                        XErrorCode::IccProfileInvalid,
                        format!("ICC profile for '{}' is not a valid stream", cs_name),
                    )
                    .with_page(page_num)
                    .with_clause("6.2.3"),
                );
            }
            return Ok(());
        };

        // Check /N entry (number of color components)
        if !profile_dict.contains_key("N") {
            result.add_error(
                XComplianceError::new(
                    XErrorCode::IccProfileInvalid,
                    format!("ICC profile for '{}' missing required /N entry", cs_name),
                )
                .with_page(page_num)
                .with_clause("6.2.3"),
            );
        }

        Ok(())
    }

    fn should_stop(&self, result: &XValidationResult) -> bool {
        self.stop_on_first_error && result.has_errors()
    }

    fn finalize_result(&self, mut result: XValidationResult) -> XValidationResult {
        result.status =
            crate::compliance::ComplianceStatus::of(result.has_errors(), &result.unchecked_rules);
        result.is_compliant = result.status == crate::compliance::ComplianceStatus::Compliant;

        if !self.include_warnings {
            result.warnings.clear();
        }

        result
    }
}

/// The PDF/X rules [`PdfXValidator`] does not check at any level: none,
/// now that every declared rule has a check. A level may still leave one
/// unchecked; see [`PdfXValidator::unchecked_rules`].
pub const PDFX_UNCHECKED_RULES: &[&str] = &[];

/// How [`PdfXValidator::unchecked_rules`] names the clauses of ISO 15930 no
/// declared rule covers.
pub const PDFX_UNAUDITED_CLAUSES: &str = "ISO 15930 clauses beyond the declared rules";

impl PdfXValidator {
    /// The rules of `level` this validator does not check. The embedded-file
    /// ban is checked for PDF/X-1a and PDF/X-3, whose parts state it; whether
    /// PDF/X-4, -5 and -6 admit embedded files is not established here, so
    /// for them the rule is reported unchecked rather than passed. A rule a
    /// document's content kept from being evaluated (a subset font whose
    /// glyphs could not be resolved) is added during validation.
    pub fn unchecked_rules(level: PdfXLevel) -> Vec<String> {
        let mut rules: Vec<String> = PDFX_UNCHECKED_RULES.iter().map(|r| r.to_string()).collect();
        // The declared rules are checked; the parts of ISO 15930 have not
        // been audited clause by clause against them, so the verdict stays
        // open rather than claim conformance to clauses no check covers.
        rules.push(PDFX_UNAUDITED_CLAUSES.to_string());
        if !matches!(
            level,
            PdfXLevel::X1a2001 | PdfXLevel::X1a2003 | PdfXLevel::X32002 | PdfXLevel::X32003
        ) {
            rules.push("EmbeddedFileNotAllowed".to_string());
        }
        rules
    }
}

/// Quick validation function for common use cases.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel};
///
/// let result = validate_pdf_x(&document, PdfXLevel::X1a2003)?;
/// println!("Compliant: {}", result.is_compliant);
/// ```
pub fn validate_pdf_x(document: &PdfDocument, level: PdfXLevel) -> Result<XValidationResult> {
    PdfXValidator::new(level).validate(document)
}

#[cfg(test)]
#[path = "_tests/validator__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/identification__tests.rs"]
mod identification_tests;
