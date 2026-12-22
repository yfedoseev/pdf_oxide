use super::*;

#[test]
fn test_pdf_x_level_properties() {
    // X-1a doesn't allow transparency or RGB
    assert!(!PdfXLevel::X1a2001.allows_transparency());
    assert!(!PdfXLevel::X1a2001.allows_rgb());
    assert!(!PdfXLevel::X1a2003.allows_layers());

    // X-3 allows RGB but not transparency
    assert!(!PdfXLevel::X32003.allows_transparency());
    assert!(PdfXLevel::X32003.allows_rgb());

    // X-4 allows everything
    assert!(PdfXLevel::X4.allows_transparency());
    assert!(PdfXLevel::X4.allows_rgb());
    assert!(PdfXLevel::X4.allows_layers());

    // X-4p allows external ICC
    assert!(PdfXLevel::X4p.allows_external_icc());
    assert!(!PdfXLevel::X4.allows_external_icc());

    // X-5g allows external graphics
    assert!(PdfXLevel::X5g.allows_external_graphics());
    assert!(!PdfXLevel::X4.allows_external_graphics());
}

#[test]
fn test_pdf_x_level_versions() {
    assert_eq!(PdfXLevel::X1a2001.required_pdf_version(), "1.3");
    assert_eq!(PdfXLevel::X1a2003.required_pdf_version(), "1.4");
    assert_eq!(PdfXLevel::X4.required_pdf_version(), "1.6");
    assert_eq!(PdfXLevel::X6.required_pdf_version(), "2.0");
}

#[test]
fn test_pdf_x_level_display() {
    assert_eq!(format!("{}", PdfXLevel::X1a2001), "PDF/X-1a:2001");
    assert_eq!(format!("{}", PdfXLevel::X4), "PDF/X-4");
    assert_eq!(format!("{}", PdfXLevel::X5pg), "PDF/X-5pg");
}

#[test]
fn test_pdf_x_level_from_gts() {
    assert_eq!(PdfXLevel::from_gts_version("PDF/X-1a:2001"), Some(PdfXLevel::X1a2001));
    assert_eq!(PdfXLevel::from_gts_version("PDF/X-4"), Some(PdfXLevel::X4));
    assert_eq!(PdfXLevel::from_gts_version("invalid"), None);
}

#[test]
fn test_pdf_x_level_iso_standard() {
    assert_eq!(PdfXLevel::X1a2001.iso_standard(), "ISO 15930-1:2001");
    assert_eq!(PdfXLevel::X4.iso_standard(), "ISO 15930-7:2010");
    assert_eq!(PdfXLevel::X6.iso_standard(), "ISO 15930-9:2020");
}

#[test]
fn test_compliance_error() {
    let error = XComplianceError::new(XErrorCode::RgbColorNotAllowed, "RGB color space found")
        .with_page(0)
        .with_clause("6.2.3");

    assert!(error.is_error());
    assert_eq!(error.page, Some(0));
    assert_eq!(error.clause, Some("6.2.3".to_string()));

    let display = format!("{}", error);
    assert!(display.contains("[XCOLOR-001]"));
    assert!(display.contains("page 1"));
}

#[test]
fn test_validation_result() {
    let mut result = XValidationResult::new(PdfXLevel::X1a2003);
    assert!(result.is_compliant);
    assert!(!result.has_errors());

    result.add_error(XComplianceError::new(XErrorCode::FontNotEmbedded, "Font not embedded"));

    assert!(!result.is_compliant);
    assert!(result.has_errors());
    assert_eq!(result.errors.len(), 1);
}
