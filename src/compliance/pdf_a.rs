//! PDF/A validator implementation.
//!
//! This module provides the main validator that coordinates all PDF/A compliance checks.

use super::types::{ComplianceStatus, PdfALevel, PdfAPart, ValidationResult};
use super::validators;
use crate::document::PdfDocument;
use crate::error::Result;

/// PDF/A compliance validator.
///
/// This validator checks PDF documents against PDF/A standards
/// (ISO 19005-1, 19005-2, 19005-3) and reports any violations.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::api::Pdf;
/// use pdf_oxide::compliance::{PdfAValidator, PdfALevel};
///
/// let pdf = Pdf::open("document.pdf")?;
/// let validator = PdfAValidator::new();
/// let result = validator.validate(pdf.document(), PdfALevel::A2b)?;
///
/// if result.is_compliant {
///     println!("Document is PDF/A-2b compliant");
/// } else {
///     for error in &result.errors {
///         println!("Violation: {}", error);
///     }
/// }
/// ```
#[derive(Debug, Clone, Default)]
pub struct PdfAValidator {
    /// Whether to stop on first error
    stop_on_first_error: bool,
    /// Whether to include warnings in validation
    include_warnings: bool,
}

impl PdfAValidator {
    /// Create a new PDF/A validator with default settings.
    pub fn new() -> Self {
        Self {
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

    /// Validate a PDF document against the specified PDF/A level.
    ///
    /// # Arguments
    ///
    /// * `document` - The PDF document to validate
    /// * `level` - The PDF/A conformance level to validate against
    ///
    /// # Returns
    ///
    /// A `ValidationResult` containing compliance status, errors, and warnings.
    pub fn validate(&self, document: &PdfDocument, level: PdfALevel) -> Result<ValidationResult> {
        let mut result = ValidationResult::new(level);
        result.unchecked_rules = Self::unchecked_rules(level);
        result.stats.pages_checked = document.page_count()?;

        // Macro to run a validator and check for early return
        macro_rules! run_validator {
            ($validator:expr) => {
                $validator(document, level, &mut result)?;
                if self.should_stop(&result) {
                    return Ok(self.finalize_result(result));
                }
            };
        }

        // Run all validators in order
        run_validator!(validators::validate_xmp_metadata);
        run_validator!(validators::validate_fonts);
        run_validator!(validators::validate_filters);
        run_validator!(validators::validate_colors);
        run_validator!(validators::validate_encryption);
        run_validator!(validators::validate_transparency);
        run_validator!(validators::validate_structure);
        run_validator!(validators::validate_javascript);
        run_validator!(validators::validate_alternate_presentations);
        run_validator!(validators::validate_embedded_files);
        run_validator!(validators::validate_optional_content);
        run_validator!(validators::validate_file_structure);
        run_validator!(super::pdfa_objects::validate_font_programs);
        run_validator!(super::pdfa_objects::validate_icc_profiles);
        run_validator!(super::pdfa_objects::validate_xobjects);
        run_validator!(super::pdfa_objects::validate_actions);
        run_validator!(super::pdfa_objects::validate_af_relationships);

        // Last validator doesn't need early return check
        validators::validate_annotations(document, level, &mut result)?;

        Ok(self.finalize_result(result))
    }

    /// Check a specific aspect of PDF/A compliance.
    ///
    /// This allows checking individual requirements without running
    /// the full validation suite.
    pub fn check_fonts(
        &self,
        document: &PdfDocument,
        level: PdfALevel,
    ) -> Result<ValidationResult> {
        let mut result = ValidationResult::new(level);
        validators::validate_fonts(document, level, &mut result)?;
        validators::validate_filters(document, level, &mut result)?;
        Ok(self.finalize_result(result))
    }

    /// Check XMP metadata compliance.
    pub fn check_metadata(
        &self,
        document: &PdfDocument,
        level: PdfALevel,
    ) -> Result<ValidationResult> {
        let mut result = ValidationResult::new(level);
        validators::validate_xmp_metadata(document, level, &mut result)?;
        Ok(self.finalize_result(result))
    }

    /// Check color space compliance.
    pub fn check_colors(
        &self,
        document: &PdfDocument,
        level: PdfALevel,
    ) -> Result<ValidationResult> {
        let mut result = ValidationResult::new(level);
        validators::validate_colors(document, level, &mut result)?;
        Ok(self.finalize_result(result))
    }

    /// Check transparency usage (relevant for PDF/A-1).
    pub fn check_transparency(
        &self,
        document: &PdfDocument,
        level: PdfALevel,
    ) -> Result<ValidationResult> {
        let mut result = ValidationResult::new(level);
        validators::validate_transparency(document, level, &mut result)?;
        Ok(self.finalize_result(result))
    }

    /// Check document structure (relevant for level A conformance).
    pub fn check_structure(
        &self,
        document: &PdfDocument,
        level: PdfALevel,
    ) -> Result<ValidationResult> {
        let mut result = ValidationResult::new(level);
        validators::validate_structure(document, level, &mut result)?;
        Ok(self.finalize_result(result))
    }

    /// Determine if validation should stop based on current result.
    fn should_stop(&self, result: &ValidationResult) -> bool {
        self.stop_on_first_error && result.has_errors()
    }

    /// Finalize the validation result.
    fn finalize_result(&self, mut result: ValidationResult) -> ValidationResult {
        result.status = ComplianceStatus::of(result.has_errors(), &result.unchecked_rules);
        result.is_compliant = result.status == ComplianceStatus::Compliant;

        // Remove warnings if not requested
        if !self.include_warnings {
            result.warnings.clear();
        }

        result
    }
}

/// The PDF/A rules [`PdfAValidator`] does not check yet, by `ErrorCode`
/// name. Shrinks as rules are implemented; a test holds it to the code.
pub const PDFA_UNCHECKED_RULES: &[&str] = &[];

impl PdfAValidator {
    /// What of `level` this validator does not check. Every declared rule
    /// ([`ErrorCode`](super::types::ErrorCode)) has a check, so no rule name
    /// is listed; but clauses of the standard remain that no check covers in
    /// full, each listed by clause, and while any is listed a document no
    /// check faults is `Incomplete`, not `Compliant`.
    pub fn unchecked_rules(level: PdfALevel) -> Vec<String> {
        let (standard, clauses) = match level.part() {
            PdfAPart::Part1 => ("ISO 19005-1", PDFA1_UNCHECKED_CLAUSES),
            PdfAPart::Part2 => ("ISO 19005-2", PDFA2_UNCHECKED_CLAUSES),
            // Part 3 takes part 2's clauses (and adds §6.8, which is checked).
            PdfAPart::Part3 => ("ISO 19005-3", PDFA2_UNCHECKED_CLAUSES),
        };
        PDFA_UNCHECKED_RULES
            .iter()
            .map(|r| r.to_string())
            .chain(
                clauses
                    .iter()
                    .map(|(clause, topic)| format!("{standard} §{clause} ({topic})")),
            )
            .collect()
    }
}

/// Clauses of ISO 19005-1 no check covers in full: the file syntax and
/// limits, graphics-state entries, rendering intents, composite-font and
/// subset details, font metrics against the program, metadata schemas,
/// logical structure and interactive forms.
const PDFA1_UNCHECKED_CLAUSES: &[(&str, &str)] = &[
    ("6.1.2", "file header"),
    ("6.1.3", "file trailer"),
    ("6.1.4", "cross-reference table"),
    ("6.1.6", "string objects"),
    ("6.1.8", "indirect objects"),
    ("6.1.12", "implementation limits"),
    ("6.2.8", "extended graphics state"),
    ("6.2.9", "rendering intents"),
    ("6.3.3", "composite fonts"),
    ("6.3.5", "font subsets"),
    ("6.3.6", "font metrics"),
    ("6.7.2", "metadata properties"),
    ("6.7.8", "metadata extension schemas"),
    ("6.8", "logical structure"),
    ("6.9", "interactive forms"),
];

/// Clauses of ISO 19005-2 no check covers in full.
const PDFA2_UNCHECKED_CLAUSES: &[(&str, &str)] = &[
    ("6.1.2", "file header"),
    ("6.1.3", "file trailer"),
    ("6.1.4", "cross-reference table"),
    ("6.1.6", "string objects"),
    ("6.1.7.1", "stream objects"),
    ("6.1.8", "name objects"),
    ("6.1.13", "implementation limits"),
    ("6.2.2", "content streams"),
    ("6.2.4.2", "overprinting with ICCBased CMYK spaces"),
    ("6.2.4.4", "Separation and DeviceN colour spaces"),
    ("6.2.5", "extended graphics state"),
    ("6.2.6", "rendering intents"),
    ("6.2.11.3", "composite fonts: CIDSystemInfo and CIDToGIDMap"),
    ("6.2.11.4", "glyphs a font program defines, and subset CIDSet and CharSet"),
    ("6.2.11.5", "font metrics against the program"),
    ("6.2.11.7.3", "Unicode values of the private use area"),
    ("6.2.11.8", "use of the .notdef glyph"),
    ("6.4", "interactive forms and XFA"),
    ("6.6.2", "metadata streams, schemas and extension schemas"),
];

/// Quick validation function for common use cases.
///
/// # Example
///
/// ```ignore
/// use pdf_oxide::compliance::{validate_pdf_a, PdfALevel};
///
/// let result = validate_pdf_a(&document, PdfALevel::A2b)?;
/// println!("Compliant: {}", result.is_compliant);
/// ```
pub fn validate_pdf_a(document: &PdfDocument, level: PdfALevel) -> Result<ValidationResult> {
    PdfAValidator::new().validate(document, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validator_creation() {
        let validator = PdfAValidator::new();
        assert!(!validator.stop_on_first_error);
        assert!(validator.include_warnings);
    }

    #[test]
    fn test_validator_builder() {
        let validator = PdfAValidator::new()
            .stop_on_first_error(true)
            .include_warnings(false);

        assert!(validator.stop_on_first_error);
        assert!(!validator.include_warnings);
    }

    #[test]
    fn test_validation_result_finalization() {
        let validator = PdfAValidator::new();
        let result = ValidationResult::new(PdfALevel::A2b);
        let finalized = validator.finalize_result(result);

        // No errors means compliant
        assert!(finalized.is_compliant);
    }

    #[test]
    fn test_validation_result_finalization_without_warnings() {
        let validator = PdfAValidator::new().include_warnings(false);
        let mut result = ValidationResult::new(PdfALevel::A2b);
        result.add_warning(super::super::types::ComplianceWarning::new(
            super::super::types::WarningCode::MissingRecommendedMetadata,
            "Test warning",
        ));

        let finalized = validator.finalize_result(result);
        assert!(finalized.warnings.is_empty());
    }
}
