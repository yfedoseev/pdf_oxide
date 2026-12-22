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
