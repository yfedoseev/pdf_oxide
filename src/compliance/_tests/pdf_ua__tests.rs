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
