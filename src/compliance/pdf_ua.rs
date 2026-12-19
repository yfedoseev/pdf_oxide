//! PDF/UA (Universal Accessibility) validation module.
//!
//! This module provides functionality for validating PDF documents against
//! PDF/UA (ISO 14289) accessibility standards.
//!
//! ## PDF/UA Requirements Overview
//!
//! PDF/UA documents must:
//! - Be Tagged PDFs (logical structure)
//! - Include all content in the structure tree
//! - Specify document language
//! - Use standard structure types or role-mapped types
//! - Provide alternative text for images
//! - Have accessible names for form fields
//! - Properly associate table headers with cells
//! - Follow natural reading order
//! - Not rely on JavaScript for critical content
//! - Have document title in metadata
//!
//! ## Standards Reference
//!
//! - ISO 14289-1:2014 (PDF/UA-1)
//! - ISO 14289-2 (PDF/UA-2, in development)
//!
//! ## Example
//!
//! ```ignore
//! use pdf_oxide::compliance::{PdfUaValidator, PdfUaLevel, UaValidationResult};
//!
//! let mut pdf = Pdf::open("document.pdf")?;
//!
//! let validator = PdfUaValidator::new();
//! let result = validator.validate(&pdf, PdfUaLevel::Ua1)?;
//!
//! if result.is_compliant {
//!     println!("Document is PDF/UA-1 compliant");
//! } else {
//!     for error in &result.errors {
//!         println!("Accessibility violation: {}", error);
//!     }
//! }
//! ```

use super::types::{ComplianceWarning, WarningCode};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::Object;
use std::fmt;

/// PDF/UA conformance level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PdfUaLevel {
    /// PDF/UA-1 (ISO 14289-1:2014)
    Ua1,
    /// PDF/UA-2 (in development, based on PDF 2.0)
    Ua2,
}

impl fmt::Display for PdfUaLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PdfUaLevel::Ua1 => write!(f, "PDF/UA-1"),
            PdfUaLevel::Ua2 => write!(f, "PDF/UA-2"),
        }
    }
}

impl PdfUaLevel {
    /// Get the XMP pdfuaid:part value.
    pub fn xmp_part(&self) -> &'static str {
        match self {
            PdfUaLevel::Ua1 => "1",
            PdfUaLevel::Ua2 => "2",
        }
    }
}

/// The PDF/UA rules [`PdfUaValidator`] does not check, by `UaErrorCode`
/// name: each needs a judgement about meaning or appearance that no reading
/// of the file's objects can make (ISO 14289-1 leaves them to a reviewer; the
/// Matterhorn Protocol lists the matching conditions as human checks). A
/// document is therefore never `Compliant` to PDF/UA from this validator
/// alone: it is `NonCompliant` or `Incomplete`. [`unchecked_ua_rule_reason`]
/// gives each one's reason; a test holds the list to the code.
pub const PDFUA_UNCHECKED_RULES: &[&str] = &[
    "BookmarksMismatch",
    "ColorOnlyInformation",
    "ComplexTableNoIds",
    "DecorativeNotArtifact",
    "FigureCaptionNotAssociated",
    "FormNoSubmitButton",
    "InsufficientContrast",
    "JavaScriptNoAlternative",
    "LinkTextNotDescriptive",
    "MissingActualText",
    "ReadingOrderInvalid",
    "RequiredFieldNotIndicated",
];

/// Why a rule [`PdfUaValidator::unchecked_rules`] lists is not checked;
/// `None` for a rule that is checked at every level.
pub fn unchecked_ua_rule_reason(rule: &str) -> Option<&'static str> {
    Some(match rule {
        "BookmarksMismatch" => {
            "whether the outline mirrors the headings is an editorial judgement; ISO 14289-1 \
             does not require outlines to match the structure"
        },
        "ColorOnlyInformation" => {
            "whether colour alone carries meaning is a judgement about the content"
        },
        "ComplexTableNoIds" => {
            "whether a table is complex enough to need /Headers and IDs is a judgement about \
             its meaning; tables that use /Headers are checked (TableHeadersNotAssociated)"
        },
        "DecorativeNotArtifact" => "whether content is decorative is a judgement about its meaning",
        "FigureCaptionNotAssociated" => {
            "which caption belongs to which figure is a judgement about the content"
        },
        "FormNoSubmitButton" => {
            "ISO 14289-1 does not require a form to submit; whether one should is a \
             judgement about its purpose"
        },
        "InsufficientContrast" => {
            "contrast depends on the rendered foreground and background of each glyph, which \
             this validator does not render"
        },
        "JavaScriptNoAlternative" => {
            "whether a script's effect is accessible otherwise is a judgement about its \
             behaviour"
        },
        "LinkTextNotDescriptive" => "whether link text describes its target is a judgement",
        "MissingActualText" => {
            "whether drawn shapes or images are text needing /ActualText is a judgement about \
             their meaning; unmapped character codes are checked (MissingUnicodeMapping)"
        },
        "ReadingOrderInvalid" => "whether a reading order is logical is a judgement about meaning",
        "InvalidStructureType" | "MissingRoleMapping" => {
            "unchecked for PDF/UA-2 only: its role maps go through structure namespaces (ISO \
             32000-2 §14.7.4), which the structure tree reader does not keep; checked for \
             PDF/UA-1"
        },
        "RequiredFieldNotIndicated" => {
            "how a required field is indicated (label text, tooltip, appearance) is a \
             judgement about the form's presentation"
        },
        _ => return None,
    })
}

/// Result of PDF/UA validation.
#[derive(Debug, Clone)]
pub struct UaValidationResult {
    /// Whether the document is compliant with the target level: true only
    /// when `status` is `Compliant` (no rule failed and none went unchecked).
    pub is_compliant: bool,
    /// Compliant, non-compliant, or incomplete (see `unchecked_rules`).
    pub status: crate::compliance::ComplianceStatus,
    /// The rules of the level this validator does not check yet, by name.
    pub unchecked_rules: Vec<String>,
    /// The level validated against.
    pub level: PdfUaLevel,
    /// Accessibility errors (violations).
    pub errors: Vec<UaComplianceError>,
    /// Accessibility warnings (non-fatal issues).
    pub warnings: Vec<ComplianceWarning>,
    /// Summary statistics.
    pub stats: UaValidationStats,
}

impl Default for UaValidationResult {
    fn default() -> Self {
        Self {
            is_compliant: true,
            status: crate::compliance::ComplianceStatus::Compliant,
            unchecked_rules: Vec::new(),
            level: PdfUaLevel::Ua1,
            errors: Vec::new(),
            warnings: Vec::new(),
            stats: UaValidationStats::default(),
        }
    }
}

impl UaValidationResult {
    /// Create a new validation result for a specific level.
    pub fn new(level: PdfUaLevel) -> Self {
        Self {
            level,
            ..Default::default()
        }
    }

    /// Add an error to the result.
    pub fn add_error(&mut self, error: UaComplianceError) {
        self.errors.push(error);
        self.is_compliant = false;
    }

    /// Add a warning to the result.
    pub fn add_warning(&mut self, warning: ComplianceWarning) {
        self.warnings.push(warning);
    }

    /// Check if there are any errors.
    pub fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// Check if there are any warnings.
    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }
}

/// PDF/UA validation statistics.
#[derive(Debug, Clone, Default)]
pub struct UaValidationStats {
    /// Number of structure elements checked.
    pub structure_elements_checked: usize,
    /// Number of images checked.
    pub images_checked: usize,
    /// Number of images with alt text.
    pub images_with_alt: usize,
    /// Number of tables checked.
    pub tables_checked: usize,
    /// Number of form fields checked.
    pub form_fields_checked: usize,
    /// Number of annotations checked.
    pub annotations_checked: usize,
    /// Number of pages checked.
    pub pages_checked: usize,
}

/// PDF/UA compliance error (accessibility violation).
#[derive(Debug, Clone)]
pub struct UaComplianceError {
    /// Error code.
    pub code: UaErrorCode,
    /// Human-readable message.
    pub message: String,
    /// Location in the document (if applicable).
    pub location: Option<String>,
    /// WCAG reference (if applicable).
    pub wcag_ref: Option<String>,
    /// ISO 14289 clause reference.
    pub clause: Option<String>,
}

impl UaComplianceError {
    /// Create a new compliance error.
    pub fn new(code: UaErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            location: None,
            wcag_ref: None,
            clause: None,
        }
    }

    /// Set the location.
    pub fn with_location(mut self, location: impl Into<String>) -> Self {
        self.location = Some(location.into());
        self
    }

    /// Set the WCAG reference.
    pub fn with_wcag(mut self, wcag_ref: impl Into<String>) -> Self {
        self.wcag_ref = Some(wcag_ref.into());
        self
    }

    /// Set the ISO clause reference.
    pub fn with_clause(mut self, clause: impl Into<String>) -> Self {
        self.clause = Some(clause.into());
        self
    }
}

impl fmt::Display for UaComplianceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)?;
        if let Some(ref loc) = self.location {
            write!(f, " (at {})", loc)?;
        }
        if let Some(ref wcag) = self.wcag_ref {
            write!(f, " [WCAG {}]", wcag)?;
        }
        Ok(())
    }
}

/// Error codes for PDF/UA violations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UaErrorCode {
    // Document-level errors
    /// Document is not a Tagged PDF
    NotTaggedPdf,
    /// Missing document language
    MissingLanguage,
    /// Missing document title
    MissingTitle,
    /// Document title not displayed in window title
    TitleNotDisplayed,
    /// Missing PDF/UA identification in XMP
    MissingPdfuaId,
    /// Invalid PDF/UA identification
    InvalidPdfuaId,

    // Structure errors
    /// Content not in structure tree
    ContentNotTagged,
    /// Invalid structure type
    InvalidStructureType,
    /// Role mapping missing for custom type
    MissingRoleMapping,
    /// Invalid nesting of structure elements
    InvalidStructureNesting,
    /// Heading levels not sequential
    HeadingLevelSkipped,

    // Figure/Image errors
    /// Figure missing alternative text
    FigureMissingAlt,
    /// Decorative figure not marked as artifact
    DecorativeNotArtifact,
    /// Figure caption not associated
    FigureCaptionNotAssociated,

    // Table errors
    /// Table missing headers
    TableMissingHeaders,
    /// Table header cell not TH
    TableHeaderNotTh,
    /// Table data cell not TD
    TableDataNotTd,
    /// Table headers not associated with cells
    TableHeadersNotAssociated,
    /// Table scope not specified
    TableScopeMissing,
    /// Complex table without IDs/headers
    ComplexTableNoIds,

    // Form errors
    /// Form field missing accessible name
    FormFieldMissingName,
    /// Form field missing tooltip
    FormFieldMissingTooltip,
    /// Required field not indicated
    RequiredFieldNotIndicated,
    /// Form without submit button
    FormNoSubmitButton,

    // Link errors
    /// Link text not descriptive
    LinkTextNotDescriptive,
    /// Link destination not specified
    LinkNoDestination,

    // List errors
    /// List items not properly marked
    ListItemsNotMarked,
    /// Nested list not properly structured
    NestedListInvalid,

    // Annotation errors
    /// Annotation not tagged
    AnnotationNotTagged,
    /// Annotation missing contents
    AnnotationMissingContents,
    /// Widget missing role
    WidgetMissingRole,

    // Font/Text errors
    /// Font not embedded
    FontNotEmbedded,
    /// Missing Unicode mapping
    MissingUnicodeMapping,
    /// Text without ActualText (for graphical text)
    MissingActualText,

    // Color errors
    /// Insufficient color contrast
    InsufficientContrast,
    /// Color alone conveys information
    ColorOnlyInformation,

    // Other errors
    /// JavaScript without accessible alternative
    JavaScriptNoAlternative,
    /// Audio/video without captions
    MultimediaNoCaptions,
    /// Reading order not logical. Whether an order is logical is a judgement
    /// about meaning (ISO 14289-1 §7.2), not something a program can decide,
    /// so no check raises this; it is for a reviewer's findings.
    ReadingOrderInvalid,
    /// Bookmark structure doesn't match headings
    BookmarksMismatch,
}

impl fmt::Display for UaErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = match self {
            // Document-level
            UaErrorCode::NotTaggedPdf => "UA-DOC-001",
            UaErrorCode::MissingLanguage => "UA-DOC-002",
            UaErrorCode::MissingTitle => "UA-DOC-003",
            UaErrorCode::TitleNotDisplayed => "UA-DOC-004",
            UaErrorCode::MissingPdfuaId => "UA-DOC-005",
            UaErrorCode::InvalidPdfuaId => "UA-DOC-006",

            // Structure
            UaErrorCode::ContentNotTagged => "UA-STRUCT-001",
            UaErrorCode::InvalidStructureType => "UA-STRUCT-002",
            UaErrorCode::MissingRoleMapping => "UA-STRUCT-003",
            UaErrorCode::InvalidStructureNesting => "UA-STRUCT-004",
            UaErrorCode::HeadingLevelSkipped => "UA-STRUCT-005",

            // Figure
            UaErrorCode::FigureMissingAlt => "UA-FIG-001",
            UaErrorCode::DecorativeNotArtifact => "UA-FIG-002",
            UaErrorCode::FigureCaptionNotAssociated => "UA-FIG-003",

            // Table
            UaErrorCode::TableMissingHeaders => "UA-TBL-001",
            UaErrorCode::TableHeaderNotTh => "UA-TBL-002",
            UaErrorCode::TableDataNotTd => "UA-TBL-003",
            UaErrorCode::TableHeadersNotAssociated => "UA-TBL-004",
            UaErrorCode::TableScopeMissing => "UA-TBL-005",
            UaErrorCode::ComplexTableNoIds => "UA-TBL-006",

            // Form
            UaErrorCode::FormFieldMissingName => "UA-FORM-001",
            UaErrorCode::FormFieldMissingTooltip => "UA-FORM-002",
            UaErrorCode::RequiredFieldNotIndicated => "UA-FORM-003",
            UaErrorCode::FormNoSubmitButton => "UA-FORM-004",

            // Link
            UaErrorCode::LinkTextNotDescriptive => "UA-LINK-001",
            UaErrorCode::LinkNoDestination => "UA-LINK-002",

            // List
            UaErrorCode::ListItemsNotMarked => "UA-LIST-001",
            UaErrorCode::NestedListInvalid => "UA-LIST-002",

            // Annotation
            UaErrorCode::AnnotationNotTagged => "UA-ANNOT-001",
            UaErrorCode::AnnotationMissingContents => "UA-ANNOT-002",
            UaErrorCode::WidgetMissingRole => "UA-ANNOT-003",

            // Font/Text
            UaErrorCode::FontNotEmbedded => "UA-TEXT-001",
            UaErrorCode::MissingUnicodeMapping => "UA-TEXT-002",
            UaErrorCode::MissingActualText => "UA-TEXT-003",

            // Color
            UaErrorCode::InsufficientContrast => "UA-COLOR-001",
            UaErrorCode::ColorOnlyInformation => "UA-COLOR-002",

            // Other
            UaErrorCode::JavaScriptNoAlternative => "UA-OTHER-001",
            UaErrorCode::MultimediaNoCaptions => "UA-OTHER-002",
            UaErrorCode::ReadingOrderInvalid => "UA-OTHER-003",
            UaErrorCode::BookmarksMismatch => "UA-OTHER-004",
        };
        write!(f, "{}", code)
    }
}

/// PDF/UA validator.
///
/// Validates PDF documents against PDF/UA (ISO 14289) accessibility standards.
pub struct PdfUaValidator {
    /// Check for heading level sequence.
    check_heading_sequence: bool,
    /// Check for color contrast (approximate).
    check_color_contrast: bool,
    /// Custom structure types that are allowed.
    allowed_custom_types: Vec<String>,
}

impl Default for PdfUaValidator {
    fn default() -> Self {
        Self::new()
    }
}

impl PdfUaValidator {
    /// Create a new PDF/UA validator with default settings.
    pub fn new() -> Self {
        Self {
            check_heading_sequence: true,
            check_color_contrast: false, // Requires rendering, disabled by default
            allowed_custom_types: Vec::new(),
        }
    }

    /// Enable or disable heading sequence checking.
    pub fn check_heading_sequence(mut self, enabled: bool) -> Self {
        self.check_heading_sequence = enabled;
        self
    }

    /// Enable or disable color contrast checking.
    pub fn check_color_contrast(mut self, enabled: bool) -> Self {
        self.check_color_contrast = enabled;
        self
    }

    /// Add allowed custom structure types.
    pub fn allow_custom_types(mut self, types: Vec<String>) -> Self {
        self.allowed_custom_types = types;
        self
    }

    /// The rules of `level` this validator does not check: those needing a
    /// reviewer ([`PDFUA_UNCHECKED_RULES`]), and for PDF/UA-2 the role-mapping
    /// rules, which depend on structure namespaces.
    pub fn unchecked_rules(level: PdfUaLevel) -> Vec<String> {
        let mut rules: Vec<String> = PDFUA_UNCHECKED_RULES
            .iter()
            .map(|r| r.to_string())
            .collect();
        if level == PdfUaLevel::Ua2 {
            rules.extend(["InvalidStructureType", "MissingRoleMapping"].map(String::from));
        }
        rules
    }

    /// Validate a document against the specified PDF/UA level.
    pub fn validate(
        &self,
        document: &PdfDocument,
        level: PdfUaLevel,
    ) -> Result<UaValidationResult> {
        let mut result = UaValidationResult::new(level);
        result.unchecked_rules = Self::unchecked_rules(level);

        // Core PDF/UA validations
        self.validate_tagged_pdf(document, &mut result)?;
        self.validate_language(document, &mut result)?;
        self.validate_title(document, &mut result)?;
        self.validate_structure_tree(document, &mut result)?;
        self.validate_heading_sequence(document, &mut result)?;
        self.validate_figures(document, &mut result)?;
        self.validate_tables(document, &mut result)?;
        self.validate_form_fields(document, &mut result)?;
        self.validate_annotations(document, &mut result)?;
        self.validate_fonts_embedded(document, &mut result)?;
        self.validate_identification(document, level, &mut result)?;
        self.validate_content_tagged(document, &mut result);
        if level == PdfUaLevel::Ua1 {
            self.validate_role_map(document, &mut result)?;
        }
        self.validate_nesting(document, &mut result)?;
        validate_media_clips(document, &mut result);
        result.stats.pages_checked = document.page_count()?;

        result.status = crate::compliance::ComplianceStatus::of(
            !result.errors.is_empty(),
            &result.unchecked_rules,
        );
        result.is_compliant = result.status == crate::compliance::ComplianceStatus::Compliant;

        Ok(result)
    }

    /// ISO 14289-1 §5: a conforming file identifies itself with
    /// `pdfuaid:part` in its XMP metadata, naming the part it conforms to.
    fn validate_identification(
        &self,
        document: &PdfDocument,
        level: PdfUaLevel,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let expected = match level {
            PdfUaLevel::Ua1 => "1",
            PdfUaLevel::Ua2 => "2",
        };
        let xmp = crate::extractors::xmp::XmpExtractor::extract(document)
            .ok()
            .flatten();
        match xmp.as_ref().and_then(|x| x.custom.get("pdfuaid:part")) {
            None => result.add_error(
                UaComplianceError::new(
                    UaErrorCode::MissingPdfuaId,
                    "XMP metadata has no pdfuaid:part identification",
                )
                .with_clause("5"),
            ),
            Some(part) if part.trim() != expected => result.add_error(
                UaComplianceError::new(
                    UaErrorCode::InvalidPdfuaId,
                    format!(
                        "XMP pdfuaid:part is '{part}' but the document is validated as {level}"
                    ),
                )
                .with_clause("5"),
            ),
            Some(_) => {},
        }
        Ok(())
    }

    /// ISO 14289-1 §7.1: all real content is tagged — in the structure tree
    /// through a marked-content sequence with an MCID — and everything else
    /// is an artifact. A `/Marked` flag and a structure tree over content that
    /// is neither is a shell.
    fn validate_content_tagged(&self, document: &PdfDocument, result: &mut UaValidationResult) {
        let (untagged, unreadable) = super::tagging::untagged_content(document);
        for place in unreadable {
            result.add_error(UaComplianceError::new(
                UaErrorCode::ContentNotTagged,
                format!("{place} could not be read, so its tagging could not be checked"),
            ));
        }
        for u in untagged {
            result.add_error(
                UaComplianceError::new(
                    UaErrorCode::ContentNotTagged,
                    format!(
                        "Page {} has {} content outside any tagged (MCID) sequence or artifact",
                        u.page, u.operator
                    ),
                )
                .with_clause("7.1"),
            );
        }
    }

    /// PDF/UA requires every font used in the file to be embedded, and
    /// `UaErrorCode::FontNotEmbedded` was declared and mapped to `UA-TEXT-001`
    /// for exactly that — but no code path constructed it, so a file with
    /// unembedded fonts validated as conforming. The same file correctly failed
    /// PDF/A-2b for this reason: the check existed in one validator and not the
    /// other.
    ///
    /// A conformance validator that reports success without checking is worse
    /// than no validator — it turns an open question into a false assurance,
    /// and the caller cannot tell the difference.
    ///
    /// The traversal is the PDF/A one, reused rather than rewritten: it already
    /// walks every page's `/Resources /Font`, resolves `/FontDescriptor`, and
    /// looks for `/FontFile`, `/FontFile2` or `/FontFile3`. Only the reporting
    /// differs, so the two validators cannot drift apart on what "embedded"
    /// means.
    ///
    /// No clause number is attached. ISO 14289-1 is not present in this
    /// repository, and the clause cited in the report (7.21.4.1) could not be
    /// verified against the standard; the requirement itself is not in dispute.
    /// A wrong clause number in a compliance report is worse than none, because
    /// it is the part a reader would quote.
    fn validate_fonts_embedded(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        use super::types::{ErrorCode, PdfALevel, ValidationResult};
        // The level-u font checks: embedding, and ISO 14289-1 §7.21.7, every
        // character code mapped to Unicode, through /ToUnicode or an encoding
        // or predefined CMap that maps it (the same requirement as ISO
        // 19005-2 §6.2.11.7.2).
        let mut pdfa = ValidationResult::new(PdfALevel::A2u);
        super::validators::validate_fonts(document, PdfALevel::A2u, &mut pdfa)?;
        for e in &pdfa.errors {
            let (code, clause) = match e.code {
                ErrorCode::FontNotEmbedded => (UaErrorCode::FontNotEmbedded, None),
                ErrorCode::FontMissingToUnicode => {
                    (UaErrorCode::MissingUnicodeMapping, Some("7.21.7"))
                },
                _ => continue,
            };
            let mut ua = UaComplianceError::new(code, e.message.clone());
            if let Some(c) = clause {
                ua = ua.with_clause(c);
            }
            if let Some(loc) = &e.location {
                ua = ua.with_location(loc);
            }
            result.add_error(ua);
        }
        // A ToUnicode CMap maps a code to a value that is no character:
        // U+0000, or the byte-order marks U+FEFF and U+FFFE (§7.21.7).
        let walk = super::resources::walk_resources(document);
        let (fonts, _) = super::object_rules::fonts(document, &walk);
        for f in fonts.iter().filter(|f| f.parent.is_none()) {
            let Some(tu) = f.font.get("ToUnicode") else {
                continue;
            };
            // A map that cannot be read maps nothing a reader can use.
            let data = match document.resolve_object(tu) {
                Ok(stream @ Object::Stream { .. }) => stream.decode_stream_data().ok(),
                _ => None,
            };
            let Some(data) = data else {
                result.add_error(
                    UaComplianceError::new(
                        UaErrorCode::MissingUnicodeMapping,
                        format!(
                            "the ToUnicode CMap of font {} ({}) could not be read",
                            f.base_font(),
                            f.location
                        ),
                    )
                    .with_clause("7.21.7"),
                );
                continue;
            };
            if let Some(bad) = to_unicode_non_character(&data) {
                result.add_error(
                    UaComplianceError::new(
                        UaErrorCode::MissingUnicodeMapping,
                        format!(
                            "the ToUnicode CMap of font {} ({}) maps a code to U+{bad:04X}, \
                             which is no character",
                            f.base_font(),
                            f.location
                        ),
                    )
                    .with_clause("7.21.7"),
                );
            }
        }
        Ok(())
    }

    /// The role map maps every non-standard type to a standard one, and no
    /// standard type to another.
    ///
    /// ISO 14289-1 §7.1 (Matterhorn 02-001, 02-002, 02-004): a structure
    /// type that is not standard is role-mapped, directly or through other
    /// non-standard types, to a standard one, without a cycle; a standard type
    /// is not remapped; standard is ISO 32000-1's set. (PDF/UA-2 maps through
    /// structure namespaces, ISO 32000-2 §14.7.4, which the structure tree
    /// reader does not keep, so for it these rules are reported unchecked.)
    /// Types the caller allowed with
    /// [`PdfUaValidator::allow_custom_types`] are accepted unmapped.
    fn validate_role_map(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        use crate::structure::StructType;
        let Some(tree) = document.structure_tree()? else {
            return Ok(());
        };
        let standard = |name: &str| match StructType::from_str(name) {
            StructType::Custom(_) => false,
            ty => !ty.follows_role_map(),
        };
        let mut keys: Vec<&String> = tree.role_map.keys().collect();
        keys.sort();
        for key in keys {
            if standard(key) && tree.role_map[key] != *key {
                result.add_error(
                    UaComplianceError::new(
                        UaErrorCode::InvalidStructureType,
                        format!(
                            "the role map remaps standard type /{key} to /{}",
                            tree.role_map[key]
                        ),
                    )
                    .with_clause("7.1"),
                );
            }
        }
        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        visit_elements(&tree, &mut |elem, _| {
            let name = match (&elem.source_role, &elem.struct_type) {
                (Some(original), _) => original.clone(),
                (None, StructType::Custom(n)) => n.clone(),
                (None, ty) => format!("{ty:?}"),
            };
            names.insert(name);
        });
        for name in names {
            if standard(&name) || self.allowed_custom_types.contains(&name) {
                continue;
            }
            let mut seen = vec![name.clone()];
            let mut current = name.clone();
            let outcome = loop {
                match tree.role_map.get(&current) {
                    None => break Err(false),
                    Some(next) if seen.contains(next) => break Err(true),
                    Some(next) if standard(next) => break Ok(()),
                    Some(next) => {
                        seen.push(next.clone());
                        current = next.clone();
                    },
                }
            };
            match outcome {
                Ok(()) => {},
                Err(true) => result.add_error(
                    UaComplianceError::new(
                        UaErrorCode::InvalidStructureType,
                        format!("the role map maps /{name} in a cycle ({})", seen.join(" -> ")),
                    )
                    .with_clause("7.1"),
                ),
                Err(false) => result.add_error(
                    UaComplianceError::new(
                        UaErrorCode::MissingRoleMapping,
                        format!(
                            "structure type /{name} is not standard and the role map does not \
                             map it to a standard type"
                        ),
                    )
                    .with_clause("7.1"),
                ),
            }
        }
        Ok(())
    }

    /// Structure elements nest as ISO 32000-1 §14.8.4 defines.
    ///
    /// ISO 14289-1 §7.1 requires the standard types to be used as ISO 32000-1
    /// defines them (Matterhorn 09-004 to 09-008). Lists (Table 336): an `L`
    /// holds an optional `Caption` and `LI`s, an `LI` holds `Lbl` and `LBody`,
    /// an `LBody` is in an `LI`, and a nested list is inside an `LBody`, not
    /// directly in an `L` or `LI`. Tables (Table 337): a `Table` holds `TR`,
    /// `THead`, `TBody`, `TFoot` and a `Caption`; row groups are in a `Table`;
    /// a `TR` is in a `Table` or a row group and holds only `TH` and `TD`
    /// cells, which are in a `TR`. A `TOCI` is in a `TOC` (Table 333); ruby
    /// and warichu parts are in a `Ruby` and a `Warichu` (Table 338).
    fn validate_nesting(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let Some(tree) = document.structure_tree()? else {
            return Ok(());
        };
        let mut errors: Vec<(UaErrorCode, String)> = Vec::new();
        fn walk(
            elem: &crate::structure::StructElem,
            role_map: &std::collections::HashMap<String, String>,
            parent: Option<&crate::structure::StructType>,
            errors: &mut Vec<(UaErrorCode, String)>,
            depth: usize,
        ) {
            use crate::structure::{StructChild, StructType as T};
            if depth > 256 {
                return;
            }
            let ty = resolved_type(elem, role_map);
            if let Some(p) =
                parent.filter(|p| !matches!(p, T::Custom(_)) && !matches!(ty, T::Custom(_)))
            {
                let bad = |code: UaErrorCode, why: &str| (code, format!("/{ty:?} {why} /{p:?}"));
                let finding = match (p, &ty) {
                    // A list may hold a sub-list directly (a common reading of
                    // Table 336's "should", and how conforming tools treat it).
                    (T::L, T::LI | T::Caption | T::L) => None,
                    (T::L, _) => {
                        Some(bad(UaErrorCode::ListItemsNotMarked, "is not a list item, inside"))
                    },
                    (T::LI, T::Lbl | T::LBody) => None,
                    (T::LI, T::L) => {
                        Some(bad(UaErrorCode::NestedListInvalid, "is directly inside"))
                    },
                    (T::LI, _) => Some(bad(
                        UaErrorCode::ListItemsNotMarked,
                        "is neither Lbl nor LBody, inside",
                    )),
                    (_, T::LI) => {
                        Some(bad(UaErrorCode::ListItemsNotMarked, "is outside a list, inside"))
                    },
                    (_, T::LBody) => {
                        Some(bad(UaErrorCode::ListItemsNotMarked, "is outside a list item, inside"))
                    },
                    (T::TR, T::TH | T::TD) => None,
                    (T::TR, _) => {
                        Some(bad(UaErrorCode::TableDataNotTd, "is not a TH or TD cell, inside"))
                    },
                    (_, T::TH | T::TD) => Some(bad(
                        UaErrorCode::InvalidStructureNesting,
                        "is a cell outside a row, inside",
                    )),
                    (T::Table, T::TR | T::THead | T::TBody | T::TFoot | T::Caption) => None,
                    (T::Table, _) => Some(bad(
                        UaErrorCode::InvalidStructureNesting,
                        "is not a row, row group or caption, inside",
                    )),
                    (T::THead | T::TBody | T::TFoot, T::TR) => None,
                    (T::THead | T::TBody | T::TFoot, _) => {
                        Some(bad(UaErrorCode::InvalidStructureNesting, "is not a row, inside"))
                    },
                    (_, T::TR) => Some(bad(
                        UaErrorCode::InvalidStructureNesting,
                        "is a row outside a table, inside",
                    )),
                    (_, T::THead | T::TBody | T::TFoot) => Some(bad(
                        UaErrorCode::InvalidStructureNesting,
                        "is a row group outside a table, inside",
                    )),
                    (T::TOC, _) => None,
                    (_, T::TOCI) => {
                        Some(bad(UaErrorCode::InvalidStructureNesting, "is outside a TOC, inside"))
                    },
                    (T::Ruby, _) | (T::Warichu, _) => None,
                    (_, T::RB | T::RT | T::RP) => {
                        Some(bad(UaErrorCode::InvalidStructureNesting, "is outside a Ruby, inside"))
                    },
                    (_, T::WT | T::WP) => Some(bad(
                        UaErrorCode::InvalidStructureNesting,
                        "is outside a Warichu, inside",
                    )),
                    _ => None,
                };
                errors.extend(finding);
            }
            sequence_problems(elem, &ty, role_map, errors);
            for child in &elem.children {
                if let StructChild::StructElem(c) = child {
                    walk(c, role_map, Some(&ty), errors, depth + 1);
                }
            }
        }
        for root in &tree.root_elements {
            walk(root, &tree.role_map, None, &mut errors, 0);
        }
        for (code, message) in errors {
            result.add_error(UaComplianceError::new(code, message).with_clause("7.1"));
        }
        Ok(())
    }

    /// Check if document is a Tagged PDF.
    fn validate_tagged_pdf(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let catalog = document.catalog()?;
        let catalog_dict = match catalog {
            Object::Dictionary(d) => d,
            _ => {
                result.add_error(
                    UaComplianceError::new(UaErrorCode::NotTaggedPdf, "Invalid document catalog")
                        .with_clause("7.1"),
                );
                return Ok(());
            },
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
                UaComplianceError::new(
                    UaErrorCode::NotTaggedPdf,
                    "Document must be a Tagged PDF (MarkInfo/Marked = true)",
                )
                .with_clause("7.1")
                .with_wcag("1.3.1"),
            );
        }

        // Check for StructTreeRoot
        if !catalog_dict.contains_key("StructTreeRoot") {
            result.add_error(
                UaComplianceError::new(
                    UaErrorCode::NotTaggedPdf,
                    "Document must have a structure tree (StructTreeRoot)",
                )
                .with_clause("7.1")
                .with_wcag("1.3.1"),
            );
        }

        Ok(())
    }

    /// Check for document language specification.
    fn validate_language(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let catalog = document.catalog()?;
        let catalog_dict = match catalog {
            Object::Dictionary(d) => d,
            _ => return Ok(()),
        };

        // Check for /Lang in catalog
        if !catalog_dict.contains_key("Lang") {
            result.add_error(
                UaComplianceError::new(
                    UaErrorCode::MissingLanguage,
                    "Document must specify a primary language (/Lang in catalog)",
                )
                .with_clause("7.2")
                .with_wcag("3.1.1"),
            );
        } else {
            // Validate language tag format (should be BCP 47)
            if let Some(Object::String(lang)) = catalog_dict.get("Lang") {
                let lang_str = String::from_utf8_lossy(lang);
                if lang_str.is_empty() || !is_valid_language_tag(&lang_str) {
                    result.add_warning(ComplianceWarning::new(
                        WarningCode::MissingRecommendedMetadata,
                        format!("Language tag '{}' may not be a valid BCP 47 tag", lang_str),
                    ));
                }
            }
        }

        Ok(())
    }

    /// Check for document title.
    fn validate_title(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let catalog = document.catalog()?;
        let catalog_dict = match catalog {
            Object::Dictionary(d) => d,
            _ => return Ok(()),
        };

        // Check ViewerPreferences for DisplayDocTitle
        let display_title = if let Some(vp) = catalog_dict.get("ViewerPreferences") {
            let resolved_vp = document.resolve_references(vp, 1)?;
            if let Object::Dictionary(vp_dict) = resolved_vp {
                matches!(vp_dict.get("DisplayDocTitle"), Some(Object::Boolean(true)))
            } else {
                false
            }
        } else {
            false
        };

        if !display_title {
            result.add_error(
                UaComplianceError::new(
                    UaErrorCode::TitleNotDisplayed,
                    "ViewerPreferences/DisplayDocTitle must be true",
                )
                .with_clause("7.1")
                .with_wcag("2.4.2"),
            );
        }

        // ISO 14289-1 §7.1: "The Metadata stream in the document catalog
        // shall include a dc:title entry". The Info dictionary's /Title is
        // not what the clause asks for, and reading only it passed a document
        // titled there alone and failed one titled in its XMP alone.
        let has_title = crate::extractors::xmp::XmpExtractor::extract(document)
            .ok()
            .flatten()
            .and_then(|xmp| xmp.dc_title)
            .is_some_and(|title| !title.trim().is_empty());

        if !has_title {
            result.add_error(
                UaComplianceError::new(
                    UaErrorCode::MissingTitle,
                    "The catalog's XMP metadata must carry a dc:title",
                )
                .with_clause("7.1")
                .with_wcag("2.4.2"),
            );
        }

        Ok(())
    }

    /// Validate structure tree.
    fn validate_structure_tree(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let catalog = document.catalog()?;
        let catalog_dict = match catalog {
            Object::Dictionary(d) => d,
            _ => return Ok(()),
        };

        let struct_tree_root = match catalog_dict.get("StructTreeRoot") {
            Some(obj) => document.resolve_references(obj, 1)?,
            None => return Ok(()), // Already reported in validate_tagged_pdf
        };

        if let Object::Dictionary(str_dict) = struct_tree_root {
            // Check for RoleMap (custom structure types need role mapping)
            let has_role_map = str_dict.contains_key("RoleMap");

            // Check for K (children)
            if !str_dict.contains_key("K") {
                result.add_warning(ComplianceWarning::new(
                    WarningCode::PartialCheck,
                    "Structure tree root has no children",
                ));
            }

            result.stats.structure_elements_checked += 1;

            // Suppress unused variable warning
            let _ = has_role_map;
        }

        Ok(())
    }

    /// Numbered headings begin at H1 and do not skip a level.
    ///
    /// ISO 14289-1 §7.4.2 (Matterhorn Protocol 14-002 and 14-003): a document
    /// that uses numbered headings starts at H1, and a heading may be at most
    /// one level deeper than the one before it. The unnumbered `H` is a
    /// separate scheme and is not part of the sequence.
    fn validate_heading_sequence(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        if !self.check_heading_sequence {
            return Ok(());
        }
        let Some(tree) = document.structure_tree()? else {
            return Ok(());
        };
        let mut previous = 0u8;
        let mut skips: Vec<(u8, u8)> = Vec::new();
        visit_elements(&tree, &mut |_, resolved| {
            if *resolved == crate::structure::StructType::H {
                return;
            }
            if let Some(level) = resolved.heading_level() {
                if level > previous + 1 {
                    skips.push((previous, level));
                }
                previous = level;
            }
        });
        for (from, to) in skips {
            let message = if from == 0 {
                format!("the first numbered heading is H{to}, not H1")
            } else {
                format!("H{to} follows H{from}, skipping a heading level")
            };
            result.add_error(
                UaComplianceError::new(UaErrorCode::HeadingLevelSkipped, message)
                    .with_clause("7.4.2"),
            );
        }
        Ok(())
    }

    /// Every figure carries an alternate description.
    ///
    /// ISO 32000-1:2008 §14.9.3 gives a structure element its alternate
    /// description in `/Alt` — or `/ActualText`, which replaces the content
    /// outright — and a `Figure` is content an assistive technology cannot
    /// read without one.
    fn validate_figures(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let Some(tree) = document.structure_tree()? else {
            return Ok(());
        };
        let mut missing = 0usize;
        let mut figures = 0usize;
        visit_elements(&tree, &mut |elem, resolved| {
            if *resolved == crate::structure::StructType::Figure {
                figures += 1;
                let described =
                    |v: &Option<String>| v.as_deref().is_some_and(|t| !t.trim().is_empty());
                if !described(&elem.alt_text) && !described(&elem.actual_text) {
                    missing += 1;
                }
            }
        });
        result.stats.images_checked += figures;
        result.stats.images_with_alt += figures - missing;
        for _ in 0..missing {
            result.add_error(UaComplianceError::new(
                UaErrorCode::FigureMissingAlt,
                "Figure structure element has no /Alt or /ActualText",
            ));
        }
        Ok(())
    }

    /// Every table has header cells.
    ///
    /// §14.8.4.3.4 makes `TH` the table's header cell, the thing that tells a
    /// reader what a data cell is; a `Table` with no `TH` anywhere beneath it
    /// has no headers to associate.
    fn validate_tables(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let Some(tree) = document.structure_tree()? else {
            return Ok(());
        };
        use crate::structure::StructType;
        let mut errors: Vec<UaComplianceError> = Vec::new();
        let mut tables = 0usize;
        visit_elements(&tree, &mut |elem, resolved| {
            if *resolved != StructType::Table {
                return;
            }
            tables += 1;
            if !has_descendant(elem, &tree.role_map, &StructType::TH) {
                errors.push(UaComplianceError::new(
                    UaErrorCode::TableMissingHeaders,
                    "Table structure element has no TH header cell",
                ));
                return;
            }
            // ISO 14289-1 §7.5 (Matterhorn 15-003, 15-005): a table whose data
            // cells name their headers through `/Headers` must name header
            // cells by their `/ID`; one that does not must give every header
            // cell a `/Scope`.
            let (mut headers, mut data) = (Vec::new(), Vec::new());
            table_cells(elem, &tree.role_map, &mut headers, &mut data);
            let associated = data.iter().any(|td| td.attributes.contains_key("Headers"));
            if associated {
                let ids: std::collections::HashSet<&[u8]> =
                    headers.iter().filter_map(|th| th.id.as_deref()).collect();
                let data_ids: std::collections::HashSet<&[u8]> =
                    data.iter().filter_map(|td| td.id.as_deref()).collect();
                for td in &data {
                    let Some(Object::Array(named)) = td.attributes.get("Headers") else {
                        continue;
                    };
                    // §7.5: a cell's headers are header cells. An ID that
                    // names a data cell is a header tagged TD.
                    if named.iter().any(|n| {
                        n.as_string()
                            .is_some_and(|id| !ids.contains(id) && data_ids.contains(id))
                    }) {
                        errors.push(
                            UaComplianceError::new(
                                UaErrorCode::TableHeaderNotTh,
                                "a table cell's /Headers names a cell tagged TD, not TH",
                            )
                            .with_clause("7.5"),
                        );
                        continue;
                    }
                    if named
                        .iter()
                        .any(|n| n.as_string().is_none_or(|id| !ids.contains(id)))
                    {
                        errors.push(
                            UaComplianceError::new(
                                UaErrorCode::TableHeadersNotAssociated,
                                "a table cell's /Headers names an ID no header cell of its \
                                 table carries",
                            )
                            .with_clause("7.5"),
                        );
                    }
                }
            } else {
                for _ in headers
                    .iter()
                    .filter(|th| !th.attributes.contains_key("Scope"))
                {
                    errors.push(
                        UaComplianceError::new(
                            UaErrorCode::TableScopeMissing,
                            "a header cell has no /Scope, and its table does not associate \
                             cells through /Headers",
                        )
                        .with_clause("7.5"),
                    );
                }
            }
        });
        result.stats.tables_checked += tables;
        for error in errors {
            result.add_error(error);
        }
        Ok(())
    }

    /// Validate form fields have accessible names.
    fn validate_form_fields(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        let catalog = document.catalog()?;
        let catalog_dict = match catalog {
            Object::Dictionary(d) => d,
            _ => return Ok(()),
        };

        // Check for AcroForm
        let acro_form = match catalog_dict.get("AcroForm") {
            Some(obj) => document.resolve_references(obj, 1)?,
            None => return Ok(()), // No forms
        };

        if let Object::Dictionary(form_dict) = acro_form {
            // Check for Fields
            if let Some(fields) = form_dict.get("Fields") {
                let resolved_fields = document.resolve_references(fields, 1)?;
                if let Object::Array(fields_arr) = resolved_fields {
                    let mut visited = std::collections::HashSet::new();
                    let tagging = AnnotationTagging::of(document);
                    for field in &fields_arr {
                        check_field_names(
                            document,
                            tagging.as_ref(),
                            field,
                            "",
                            0,
                            &mut visited,
                            result,
                        );
                    }
                }
            }
        }

        Ok(())
    }

    /// Every annotation other than a widget or a pop-up carries `/Contents`.
    ///
    /// §12.5.2 (Table 164) gives an annotation its `/Contents`: the text it
    /// displays, or, where it displays none, an alternate description of it.
    /// A widget's description is its field's (`/TU`, checked with the form
    /// fields), and a pop-up belongs to its parent.
    fn validate_annotations(
        &self,
        document: &PdfDocument,
        result: &mut UaValidationResult,
    ) -> Result<()> {
        // The structure tree the annotations are tagged in; without one the
        // document is already reported as untagged.
        let structure = AnnotationTagging::of(document);
        for page_num in 0..document.page_count()? {
            let Object::Dictionary(page) = document.get_page(page_num)? else {
                continue;
            };
            let annots = match page.get("Annots") {
                Some(Object::Array(a)) => a.clone(),
                Some(Object::Reference(r)) => match document.load_object(*r)? {
                    Object::Array(a) => a,
                    _ => continue,
                },
                _ => continue,
            };
            for annot in annots {
                let dict = match annot {
                    Object::Dictionary(d) => d,
                    Object::Reference(r) => match document.load_object(r)? {
                        Object::Dictionary(d) => d,
                        _ => continue,
                    },
                    _ => continue,
                };
                result.stats.annotations_checked += 1;
                let subtype = match dict.get("Subtype") {
                    Some(Object::Name(n)) => n.as_str(),
                    _ => "",
                };
                // ISO 14289-1 §7.18.1: an annotation, other than a pop-up and
                // the print-production ones, is tagged: it has a
                // `/StructParent` that the parent tree maps to a structure
                // element (§14.7.4.4). §7.18.4: a widget's element is a
                // `Form`; §7.18.5: a link's is a `Link`.
                let tagged_as = structure.as_ref().map(|s| s.role_of(document, &dict));
                if !matches!(subtype, "Popup" | "PrinterMark" | "TrapNet") {
                    if let Some(role) = tagged_as {
                        let wanted = match subtype {
                            "Widget" => Some("Form"),
                            "Link" => Some("Link"),
                            _ => None,
                        };
                        let location = format!("page {}", page_num + 1);
                        match (role.as_deref(), wanted) {
                            (None, Some("Form")) => result.add_error(
                                UaComplianceError::new(
                                    UaErrorCode::WidgetMissingRole,
                                    "a widget annotation is not in the structure tree",
                                )
                                .with_location(location)
                                .with_clause("7.18.4"),
                            ),
                            (Some(found), Some("Form")) if found != "Form" => result.add_error(
                                UaComplianceError::new(
                                    UaErrorCode::WidgetMissingRole,
                                    format!(
                                        "a widget annotation is in a /{found} element, not a Form"
                                    ),
                                )
                                .with_location(location)
                                .with_clause("7.18.4"),
                            ),
                            (None, _) => result.add_error(
                                UaComplianceError::new(
                                    UaErrorCode::AnnotationNotTagged,
                                    format!("/{subtype} annotation is not in the structure tree"),
                                )
                                .with_location(location)
                                .with_clause("7.18.1"),
                            ),
                            (Some(found), Some("Link")) if found != "Link" => result.add_error(
                                UaComplianceError::new(
                                    UaErrorCode::AnnotationNotTagged,
                                    format!(
                                        "a link annotation is in a /{found} element, not a Link"
                                    ),
                                )
                                .with_location(location)
                                .with_clause("7.18.5"),
                            ),
                            _ => {},
                        }
                    }
                }
                // A link leads somewhere: through an action (/A) or a
                // destination (/Dest, ISO 32000-1 Table 173). One with
                // neither does nothing when activated.
                if subtype == "Link" && !dict.contains_key("A") && !dict.contains_key("Dest") {
                    result.add_error(
                        UaComplianceError::new(
                            UaErrorCode::LinkNoDestination,
                            "a link annotation has neither an /A action nor a /Dest",
                        )
                        .with_location(format!("page {}", page_num + 1))
                        .with_wcag("2.4.4"),
                    );
                }
                if matches!(subtype, "Widget" | "Popup") {
                    continue;
                }
                let described = match dict.get("Contents") {
                    Some(Object::String(b)) => !b.is_empty(),
                    Some(Object::Reference(_)) => true,
                    _ => false,
                };
                if !described {
                    result.add_error(
                        UaComplianceError::new(
                            UaErrorCode::AnnotationMissingContents,
                            format!("/{subtype} annotation has no /Contents"),
                        )
                        .with_location(format!("page {}", page_num + 1)),
                    );
                }
            }
        }
        Ok(())
    }
}

/// The order and count of an element's children that Tables 333, 336 and
/// 337 of ISO 32000-1 fix: a list's and a table of contents' `Caption` is
/// its first child, a table's its first or last, and there is at most one;
/// a table has at most one `THead` and one `TFoot`, and either only with a
/// `TBody`; and a table's rows, counting each cell's `RowSpan` and
/// `ColSpan`, form a rectangular grid none of whose cells spans past the
/// last row.
fn sequence_problems(
    elem: &crate::structure::StructElem,
    ty: &crate::structure::StructType,
    role_map: &std::collections::HashMap<String, String>,
    errors: &mut Vec<(UaErrorCode, String)>,
) {
    use crate::structure::{StructChild, StructType as T};
    if !matches!(ty, T::L | T::TOC | T::Table) {
        return;
    }
    let kids: Vec<(T, &crate::structure::StructElem)> = elem
        .children
        .iter()
        .filter_map(|c| match c {
            StructChild::StructElem(c) => Some((resolved_type(c, role_map), c.as_ref())),
            _ => None,
        })
        .collect();
    let mut problem =
        |code: UaErrorCode, why: String| errors.push((code, format!("/{ty:?} {why}")));
    let captions: Vec<usize> = kids
        .iter()
        .enumerate()
        .filter(|(_, (t, _))| *t == T::Caption)
        .map(|(i, _)| i)
        .collect();
    let list_like = matches!(ty, T::L | T::TOC);
    let code = if *ty == T::L {
        UaErrorCode::ListItemsNotMarked
    } else {
        UaErrorCode::InvalidStructureNesting
    };
    if captions.len() > 1 {
        problem(code, format!("has {} Caption children, not one", captions.len()));
    } else if let Some(&at) = captions.first() {
        let placed = at == 0 || (!list_like && at + 1 == kids.len());
        if !placed {
            problem(
                code,
                format!(
                    "has its Caption as child {} of {}, not {}",
                    at + 1,
                    kids.len(),
                    if list_like {
                        "the first"
                    } else {
                        "the first or last"
                    }
                ),
            );
        }
    }
    if *ty != T::Table {
        return;
    }
    let count = |want: &T| kids.iter().filter(|(t, _)| t == want).count();
    let (heads, bodies, feet) = (count(&T::THead), count(&T::TBody), count(&T::TFoot));
    if heads > 1 || feet > 1 {
        problem(
            UaErrorCode::InvalidStructureNesting,
            format!("has {heads} THead and {feet} TFoot children; at most one of each"),
        );
    }
    if (heads > 0 || feet > 0) && bodies == 0 {
        problem(
            UaErrorCode::InvalidStructureNesting,
            "has a THead or TFoot but no TBody".to_string(),
        );
    }
    // The rows in order, through the row groups.
    let mut rows: Vec<&crate::structure::StructElem> = Vec::new();
    for (t, k) in &kids {
        match t {
            T::TR => rows.push(k),
            T::THead | T::TBody | T::TFoot => {
                for c in &k.children {
                    if let StructChild::StructElem(r) = c {
                        if resolved_type(r, role_map) == T::TR {
                            rows.push(r);
                        }
                    }
                }
            },
            _ => {},
        }
    }
    if let Some(why) = grid_problem(&rows, role_map) {
        problem(UaErrorCode::InvalidStructureNesting, why);
    }
}

/// Lay the rows' cells out on a grid (§14.8.5.7, `RowSpan` and `ColSpan`,
/// each 1 by default) and say what keeps it from being rectangular.
fn grid_problem(
    rows: &[&crate::structure::StructElem],
    role_map: &std::collections::HashMap<String, String>,
) -> Option<String> {
    use crate::structure::{StructChild, StructType as T};
    const MAX_TABLE_CELLS: usize = 100_000;
    let span = |c: &crate::structure::StructElem, key: &str| -> usize {
        c.attributes
            .get(key)
            .and_then(Object::as_integer)
            .filter(|v| *v >= 1)
            .map_or(1, |v| {
                usize::try_from(v)
                    .unwrap_or(usize::MAX)
                    .min(MAX_TABLE_CELLS + 1)
            })
    };
    let n = rows.len();
    // occupied[r] = columns of row r already filled by cells above.
    let mut occupied: Vec<std::collections::BTreeSet<usize>> = vec![Default::default(); n];
    let mut widths = vec![0usize; n];
    let mut placed = 0usize;
    for (r, row) in rows.iter().enumerate() {
        let mut col = 0usize;
        for c in &row.children {
            let StructChild::StructElem(cell) = c else {
                continue;
            };
            if !matches!(resolved_type(cell, role_map), T::TH | T::TD) {
                continue;
            }
            while occupied[r].contains(&col) {
                col += 1;
            }
            let (rs, cs) = (span(cell, "RowSpan"), span(cell, "ColSpan"));
            if rs > n - r {
                return Some(format!(
                    "has a cell in row {} spanning {rs} rows, past the table's {n}",
                    r + 1
                ));
            }
            // Bounded before any cell is laid out: a grid past the budget is
            // not judged rather than built.
            placed = placed.saturating_add(rs.saturating_mul(cs));
            if placed > MAX_TABLE_CELLS {
                return None;
            }
            for rr in r..r + rs {
                for cc in col..col + cs {
                    occupied[rr].insert(cc);
                }
            }
            col += cs;
        }
    }
    for (r, cols) in occupied.iter().enumerate() {
        widths[r] = cols.iter().next_back().map_or(0, |c| c + 1);
        if cols.len() != widths[r] {
            return Some(format!("leaves a gap in row {}", r + 1));
        }
    }
    let first = *widths.first()?;
    widths
        .iter()
        .position(|w| *w != first)
        .map(|r| format!("has rows of {} and {} columns (row {})", first, widths[r], r + 1))
}

/// The most renditions one Screen annotation's actions are followed through.
const RENDITION_BUDGET: usize = 1024;

/// Every media clip a Screen annotation's rendition actions play has a
/// content type and an alternate description: ISO 14289-1 §7.18.6.2 requires
/// a media clip data dictionary (ISO 32000-1 §13.2.4.2) to carry `/CT` and
/// `/Alt`. The clip is reached through the action's `/R`, a media rendition
/// (`/S /MR`) or a selector (`/S /SR`) of renditions.
fn validate_media_clips(document: &PdfDocument, result: &mut UaValidationResult) {
    let (annots, _) = crate::compliance::object_rules::annotations(document);
    let load = |r| document.load_object(r).ok();
    let dict_of = |o: &Object| match o {
        Object::Reference(r) => document
            .load_object(*r)
            .ok()
            .and_then(|o| o.as_dict().cloned()),
        Object::Dictionary(d) => Some(d.clone()),
        _ => None,
    };
    for (page, annot) in annots {
        if annot.get("Subtype").and_then(Object::as_name) != Some("Screen") {
            continue;
        }
        for (_, action) in crate::actions::triggers(&annot, &load) {
            let Some(action) = dict_of(&action) else {
                continue;
            };
            if action.get("S").and_then(Object::as_name) != Some("Rendition") {
                continue;
            }
            let mut stack: Vec<(Object, usize)> = action
                .get("R")
                .cloned()
                .into_iter()
                .map(|r| (r, 0))
                .collect();
            // Renditions are visited once each, and at most a bounded number
            // of them: selectors may share or repeat entries.
            let mut seen: std::collections::HashSet<crate::object::ObjectRef> =
                std::collections::HashSet::new();
            let mut visited = 0usize;
            while let Some((rendition, depth)) = stack.pop() {
                visited += 1;
                if depth > 16 || visited > RENDITION_BUDGET {
                    break;
                }
                if let Object::Reference(r) = &rendition {
                    if !seen.insert(*r) {
                        continue;
                    }
                }
                let Some(r) = dict_of(&rendition) else {
                    continue;
                };
                match r.get("S").and_then(Object::as_name) {
                    Some("SR") => {
                        if let Some(Object::Array(rs)) =
                            r.get("R").and_then(|v| document.resolve_object(v).ok())
                        {
                            stack.extend(rs.into_iter().map(|x| (x, depth + 1)));
                        }
                    },
                    Some("MR") => {
                        let Some(clip) = r.get("C").and_then(dict_of) else {
                            continue;
                        };
                        if clip.get("S").and_then(Object::as_name) != Some("MCD") {
                            continue;
                        }
                        // /Alt is a multi-language text array, [lang text ...]
                        // (§14.9.2.2): it describes only if some text is not empty.
                        let alt_text = clip
                            .get("Alt")
                            .and_then(|a| document.resolve_object(a).ok())
                            .and_then(|a| a.as_array().cloned())
                            .is_some_and(|a| {
                                a.iter()
                                    .skip(1)
                                    .step_by(2)
                                    .any(|t| t.as_string().is_some_and(|b| !b.is_empty()))
                            });
                        let missing: Vec<&str> =
                            [("CT", clip.contains_key("CT")), ("Alt", alt_text)]
                                .into_iter()
                                .filter(|(_, present)| !present)
                                .map(|(k, _)| k)
                                .collect();
                        if !missing.is_empty() {
                            result.add_error(
                                UaComplianceError::new(
                                    UaErrorCode::MultimediaNoCaptions,
                                    format!("a media clip has no /{}", missing.join(" and no /")),
                                )
                                .with_location(format!("page {}", page + 1))
                                .with_clause("7.18.6.2"),
                            );
                        }
                    },
                    _ => {},
                }
            }
        }
    }
}

/// The structure tree an annotation is tagged in: its parent tree and role
/// map (§14.7.4.4, §14.7.2).
struct AnnotationTagging {
    parent_tree: Object,
    role_map: std::collections::HashMap<String, String>,
}

impl AnnotationTagging {
    /// The document's structure tree, `None` when it has none.
    fn of(document: &PdfDocument) -> Option<Self> {
        let catalog = document.catalog().ok()?;
        let root = document
            .resolve_object(catalog.as_dict()?.get("StructTreeRoot")?)
            .ok()?;
        let root = root.as_dict()?;
        let parent_tree = match root.get("ParentTree") {
            Some(tree) => document.resolve_object(tree).ok()?,
            None => Object::Null,
        };
        let role_map = root
            .get("RoleMap")
            .and_then(|r| document.resolve_object(r).ok())
            .and_then(|r| r.as_dict().cloned())
            .map(|d| {
                d.into_iter()
                    .filter_map(|(k, v)| v.as_name().map(|n| (k, n.to_string())))
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            parent_tree,
            role_map,
        })
    }

    /// The standard role of the structure element the annotation's
    /// `/StructParent` leads to through the parent tree, `None` when the
    /// annotation has no such key or the tree does not map it.
    fn role_of(
        &self,
        document: &PdfDocument,
        annotation: &std::collections::HashMap<String, Object>,
    ) -> Option<String> {
        let element = self.element_of(document, annotation)?;
        let kind = document.resolve_object(element.get("S")?).ok()?;
        let mut role = kind.as_name()?.to_string();
        for _ in 0..16 {
            match self.role_map.get(&role) {
                Some(mapped) if *mapped != role => role = mapped.clone(),
                _ => break,
            }
        }
        Some(role)
    }
}

impl AnnotationTagging {
    /// The structure element the annotation's `/StructParent` leads to
    /// through the parent tree.
    fn element_of(
        &self,
        document: &PdfDocument,
        annotation: &std::collections::HashMap<String, Object>,
    ) -> Option<std::collections::HashMap<String, Object>> {
        let key = document
            .resolve_object(annotation.get("StructParent")?)
            .ok()?
            .as_integer()?;
        let mut budget = NUMBER_TREE_NODE_BUDGET;
        let element = number_tree_lookup(document, &self.parent_tree, key, 0, &mut budget)?;
        document.resolve_object(&element).ok()?.as_dict().cloned()
    }
}

/// The most nodes one lookup in a number tree visits. A tree is a tree, but
/// a file can make `/Kids` list a node more than once or point back up; the
/// budget ends such a walk instead of letting it fan out.
pub(crate) const NUMBER_TREE_NODE_BUDGET: usize = 10_000;

/// The value a number tree (§7.9.7) holds for `key`, visiting at most
/// `budget` nodes.
pub(crate) fn number_tree_lookup(
    document: &PdfDocument,
    node: &Object,
    key: i64,
    depth: usize,
    budget: &mut usize,
) -> Option<Object> {
    const MAX_DEPTH: usize = 32;
    if depth > MAX_DEPTH || *budget == 0 {
        return None;
    }
    *budget -= 1;
    let node = document.resolve_object(node).ok()?;
    let node = node.as_dict()?;
    if let Some(nums) = node
        .get("Nums")
        .and_then(|n| document.resolve_object(n).ok())
    {
        for pair in nums.as_array().map(|a| a.chunks(2)).into_iter().flatten() {
            let [k, v] = pair else { continue };
            if document.resolve_object(k).ok().and_then(|k| k.as_integer()) == Some(key) {
                return Some(v.clone());
            }
        }
    }
    if let Some(kids) = node
        .get("Kids")
        .and_then(|k| document.resolve_object(k).ok())
    {
        for kid in kids.as_array().into_iter().flatten() {
            let Ok(resolved) = document.resolve_object(kid) else {
                continue;
            };
            let limits: Vec<i64> = resolved
                .as_dict()
                .and_then(|d| d.get("Limits"))
                .and_then(|l| document.resolve_object(l).ok())
                .and_then(|l| {
                    l.as_array()
                        .map(|a| a.iter().filter_map(Object::as_integer).collect())
                })
                .unwrap_or_default();
            if let [low, high] = limits[..] {
                if key < low || key > high {
                    continue;
                }
            }
            if let Some(found) = number_tree_lookup(document, &resolved, key, depth + 1, budget) {
                return Some(found);
            }
        }
    }
    None
}

/// A structure element's type after following the role map (§14.8.4.2): a
/// custom type maps to a standard one, possibly through other custom types.
fn resolved_type(
    elem: &crate::structure::StructElem,
    role_map: &std::collections::HashMap<String, String>,
) -> crate::structure::StructType {
    let mut ty = elem.struct_type.clone();
    for _ in 0..16 {
        if !ty.follows_role_map() {
            break;
        }
        let name = match &ty {
            crate::structure::StructType::Custom(name) => name.clone(),
            other => format!("{other:?}"),
        };
        match role_map.get(&name) {
            Some(mapped) if *mapped != name => ty = crate::structure::StructType::from_str(mapped),
            _ => break,
        }
    }
    ty
}

/// Visit every element of the tree with its role-mapped type.
fn visit_elements(
    tree: &crate::structure::StructTreeRoot,
    f: &mut dyn FnMut(&crate::structure::StructElem, &crate::structure::StructType),
) {
    fn walk(
        elem: &crate::structure::StructElem,
        role_map: &std::collections::HashMap<String, String>,
        f: &mut dyn FnMut(&crate::structure::StructElem, &crate::structure::StructType),
        depth: usize,
    ) {
        if depth > 256 {
            return;
        }
        f(elem, &resolved_type(elem, role_map));
        for child in &elem.children {
            if let crate::structure::StructChild::StructElem(c) = child {
                walk(c, role_map, f, depth + 1);
            }
        }
    }
    for root in &tree.root_elements {
        walk(root, &tree.role_map, f, 0);
    }
}

/// Whether an element of (role-mapped) type `want` lies beneath `elem`.
/// Check the accessible name of `field` and of every field beneath it.
///
/// ISO 14289-1 §7.18.1: a form field needs a name an assistive technology can
/// announce. A terminal field with neither `/TU` nor `/T` has none, which is
/// an error; one with `/T` but no `/TU` is named only by its partial name,
/// which is reported. A kid without `/T` is a widget of its parent field
/// (§12.7.3.1), named by it; a kid with `/T` is a field of its own and is
/// checked in turn.
fn check_field_names(
    document: &PdfDocument,
    tagging: Option<&AnnotationTagging>,
    field: &Object,
    parent_name: &str,
    depth: usize,
    visited: &mut std::collections::HashSet<crate::object::ObjectRef>,
    result: &mut UaValidationResult,
) {
    if depth > 32 || field.as_reference().is_some_and(|r| !visited.insert(r)) {
        return;
    }
    let resolved = match field {
        Object::Reference(r) => document.load_object(*r).ok(),
        other => Some(other.clone()),
    };
    let Some(Object::Dictionary(dict)) = resolved else {
        return;
    };
    let partial = dict
        .get("T")
        .and_then(|t| t.as_string())
        .map(crate::optional_content::decode_pdf_text_string);
    let name = match (&partial, parent_name.is_empty()) {
        (Some(t), true) => t.clone(),
        (Some(t), false) => format!("{parent_name}.{t}"),
        (None, _) => parent_name.to_string(),
    };
    let kid_fields: Vec<Object> = match dict.get("Kids") {
        Some(kids) => match document.resolve_references(kids, 1) {
            Ok(Object::Array(kids)) => kids,
            _ => Vec::new(),
        },
        None => Vec::new(),
    }
    .into_iter()
    .filter(|kid| {
        let kid = match kid {
            Object::Reference(r) => document.load_object(*r).ok(),
            other => Some(other.clone()),
        };
        kid.as_ref()
            .and_then(|k| k.as_dict())
            .is_some_and(|k| k.contains_key("T"))
    })
    .collect();
    if !kid_fields.is_empty() {
        for kid in &kid_fields {
            check_field_names(document, tagging, kid, &name, depth + 1, visited, result);
        }
        return;
    }
    result.stats.form_fields_checked += 1;
    let tooltip = dict
        .get("TU")
        .and_then(|t| document.resolve_object(t).ok())
        .and_then(|t| t.as_string().map(|b| !b.is_empty()));
    if tooltip == Some(true) {
        return;
    }
    // ISO 14289-1 §7.18.1 (Matterhorn 28-005): without /TU a field is
    // described by the /Alt of the Form element its widget is tagged in.
    let widgets: Vec<std::collections::HashMap<String, Object>> =
        if dict.get("Subtype").and_then(Object::as_name) == Some("Widget") {
            vec![dict.clone()]
        } else {
            match dict.get("Kids").map(|k| document.resolve_references(k, 1)) {
                Some(Ok(Object::Array(kids))) => kids
                    .iter()
                    .filter_map(|k| document.resolve_object(k).ok())
                    .filter_map(|k| k.as_dict().cloned())
                    .collect(),
                _ => Vec::new(),
            }
        };
    let described = tagging.is_some_and(|t| {
        widgets.iter().any(|w| {
            t.element_of(document, w).is_some_and(|e| {
                e.get("Alt")
                    .and_then(|a| document.resolve_object(a).ok())
                    .and_then(|a| a.as_string().map(|b| !b.is_empty()))
                    .unwrap_or(false)
            })
        })
    });
    if described {
        return;
    }
    // A field no one sees needs no description: every widget hidden
    // (Table 165, Hidden) or wholly outside its page's crop box.
    let unseen = !widgets.is_empty() && widgets.iter().all(|w| widget_unseen(document, w));
    if unseen {
        return;
    }
    if partial.is_none() {
        result.add_error(
            UaComplianceError::new(
                UaErrorCode::FormFieldMissingName,
                "a form field has neither /TU nor /T, so it has no name",
            )
            .with_clause("7.18.1"),
        );
    } else {
        result.add_error(
            UaComplianceError::new(
                UaErrorCode::FormFieldMissingTooltip,
                format!(
                    "form field {name} has no /TU and its Form element no /Alt; it is named \
                     only by its partial name"
                ),
            )
            .with_clause("7.18.1"),
        );
    }
}

/// The first destination of a ToUnicode CMap's `bfchar` or `bfrange`
/// entries that is U+0000, U+FEFF or U+FFFE, if any.
fn to_unicode_non_character(data: &[u8]) -> Option<u32> {
    let text = String::from_utf8_lossy(data);
    let hexes = |section: &str| -> Vec<Vec<String>> {
        let mut out = Vec::new();
        let mut rest = text.as_ref();
        let (begin, end) = (format!("begin{section}"), format!("end{section}"));
        while let Some(b) = rest.find(&begin) {
            let after = &rest[b + begin.len()..];
            let Some(e) = after.find(&end) else { break };
            // The entries' hex strings in order, wherever the lines break.
            let tokens: Vec<String> = after[..e]
                .split(['<', '>'])
                .enumerate()
                .filter(|(i, _)| i % 2 == 1)
                .map(|(_, t)| t.trim().to_string())
                .collect();
            if !tokens.is_empty() {
                out.push(tokens);
            }
            rest = &after[e..];
        }
        out
    };
    let bad = |hex: &str| -> Option<u32> {
        let v = u32::from_str_radix(hex, 16).ok()?;
        (hex.len() <= 4 && matches!(v, 0 | 0xFEFF | 0xFFFE)).then_some(v)
    };
    for entry in hexes("bfchar") {
        for pair in entry.chunks(2) {
            if let Some(v) = pair.get(1).and_then(|d| bad(d)) {
                return Some(v);
            }
        }
    }
    // A bfrange entry is <lo> <hi> <dst> or <lo> <hi> [<dst> ...]; read as
    // hex strings only, the array form cannot be told apart, so only a
    // section of simple entries is checked.
    for entry in hexes("bfrange") {
        if entry.len() % 3 == 0 {
            for triple in entry.chunks(3) {
                if let Some(v) = bad(&triple[2]) {
                    return Some(v);
                }
            }
        }
    }
    None
}

/// Whether a widget is hidden (`/F` Hidden) or lies wholly outside its
/// page's crop box (else media box).
fn widget_unseen(
    document: &PdfDocument,
    widget: &std::collections::HashMap<String, Object>,
) -> bool {
    const HIDDEN: i64 = 1 << 1;
    let flags = widget
        .get("F")
        .and_then(|f| document.resolve_object(f).ok())
        .and_then(|f| f.as_integer())
        .unwrap_or(0);
    if flags & HIDDEN != 0 {
        return true;
    }
    let rect = |o: Option<&Object>| -> Option<[f64; 4]> {
        let a = document.resolve_object(o?).ok()?;
        let a = a.as_array()?;
        let n = |i: usize| match a.get(i)? {
            Object::Integer(v) => Some(*v as f64),
            Object::Real(v) => Some(*v),
            _ => None,
        };
        let (x0, y0, x1, y1) = (n(0)?, n(1)?, n(2)?, n(3)?);
        Some([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
    };
    let Some(r) = rect(widget.get("Rect")) else {
        return false;
    };
    let page = widget
        .get("P")
        .and_then(|p| document.resolve_object(p).ok())
        .and_then(|p| p.as_dict().cloned());
    let Some(page) = page else { return false };
    let Some(b) = rect(page.get("CropBox")).or_else(|| rect(page.get("MediaBox"))) else {
        return false;
    };
    r[2] <= b[0] || r[0] >= b[2] || r[3] <= b[1] || r[1] >= b[3]
}

/// The header (`TH`) and data (`TD`) cells of a table, not those of tables
/// nested inside it.
fn table_cells<'a>(
    elem: &'a crate::structure::StructElem,
    role_map: &std::collections::HashMap<String, String>,
    headers: &mut Vec<&'a crate::structure::StructElem>,
    data: &mut Vec<&'a crate::structure::StructElem>,
) {
    use crate::structure::{StructChild, StructType};
    for child in &elem.children {
        let StructChild::StructElem(c) = child else {
            continue;
        };
        match resolved_type(c, role_map) {
            StructType::TH => headers.push(c),
            StructType::TD => data.push(c),
            StructType::Table => continue,
            _ => {},
        }
        table_cells(c, role_map, headers, data);
    }
}

fn has_descendant(
    elem: &crate::structure::StructElem,
    role_map: &std::collections::HashMap<String, String>,
    want: &crate::structure::StructType,
) -> bool {
    elem.children.iter().any(|child| match child {
        crate::structure::StructChild::StructElem(c) => {
            resolved_type(c, role_map) == *want || has_descendant(c, role_map, want)
        },
        _ => false,
    })
}

/// Simple validation of BCP 47 language tag format.
fn is_valid_language_tag(tag: &str) -> bool {
    // Basic validation: 2-3 letter primary tag, optionally followed by subtags
    let parts: Vec<&str> = tag.split('-').collect();
    if parts.is_empty() {
        return false;
    }

    // Primary language subtag should be 2-3 letters
    let primary = parts[0];
    (2..=3).contains(&primary.len()) && primary.chars().all(|c| c.is_ascii_alphabetic())
}

/// Convenience function to validate a document against PDF/UA-1.
pub fn validate_pdf_ua(document: &PdfDocument, level: PdfUaLevel) -> Result<UaValidationResult> {
    let validator = PdfUaValidator::new();
    validator.validate(document, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pdf_ua_level_display() {
        assert_eq!(format!("{}", PdfUaLevel::Ua1), "PDF/UA-1");
        assert_eq!(format!("{}", PdfUaLevel::Ua2), "PDF/UA-2");
    }

    #[test]
    fn test_pdf_ua_level_xmp() {
        assert_eq!(PdfUaLevel::Ua1.xmp_part(), "1");
        assert_eq!(PdfUaLevel::Ua2.xmp_part(), "2");
    }

    #[test]
    fn test_validation_result() {
        let mut result = UaValidationResult::new(PdfUaLevel::Ua1);
        assert!(result.is_compliant);
        assert!(!result.has_errors());

        result.add_error(UaComplianceError::new(UaErrorCode::NotTaggedPdf, "Not tagged"));
        assert!(result.has_errors());
        assert!(!result.is_compliant);
    }

    #[test]
    fn test_compliance_error_display() {
        let error = UaComplianceError::new(UaErrorCode::FigureMissingAlt, "Image without alt text")
            .with_location("Page 1")
            .with_wcag("1.1.1");
        let display = format!("{}", error);
        assert!(display.contains("[UA-FIG-001]"));
        assert!(display.contains("Page 1"));
        assert!(display.contains("WCAG 1.1.1"));
    }

    #[test]
    fn test_error_code_display() {
        assert_eq!(format!("{}", UaErrorCode::NotTaggedPdf), "UA-DOC-001");
        assert_eq!(format!("{}", UaErrorCode::FigureMissingAlt), "UA-FIG-001");
        assert_eq!(format!("{}", UaErrorCode::TableMissingHeaders), "UA-TBL-001");
    }

    #[test]
    fn test_language_tag_validation() {
        assert!(is_valid_language_tag("en"));
        assert!(is_valid_language_tag("en-US"));
        assert!(is_valid_language_tag("zh-Hans"));
        assert!(is_valid_language_tag("de-AT"));
        assert!(!is_valid_language_tag(""));
        assert!(!is_valid_language_tag("e")); // Too short
        assert!(!is_valid_language_tag("english")); // Too long for primary
    }

    #[test]
    fn test_validator_builder() {
        let validator = PdfUaValidator::new()
            .check_heading_sequence(false)
            .check_color_contrast(true)
            .allow_custom_types(vec!["MyHeading".to_string()]);

        assert!(!validator.check_heading_sequence);
        assert!(validator.check_color_contrast);
        assert!(validator
            .allowed_custom_types
            .contains(&"MyHeading".to_string()));
    }
}
