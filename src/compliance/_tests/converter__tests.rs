use super::*;

#[test]
fn test_conversion_config_default() {
    let config = ConversionConfig::default();
    assert!(config.embed_fonts);
    assert!(config.remove_javascript);
    assert!(config.remove_encryption);
    assert!(config.flatten_transparency);
}

/// An unembedded Symbol or ZapfDingbats stays a `FontNotEmbedded` error
/// and the result stays non-compliant: ISO 19005 has no exemption from
/// embedding (§6.3.5), and a validator such as veraPDF fails the file. A
/// warning says why the converter could not fix it.
#[test]
fn test_a_known_unembeddable_font_stays_an_error() {
    use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult, WarningCode};

    let mut v = ValidationResult::new(PdfALevel::A2b);
    v.errors.push(
        ComplianceError::new(ErrorCode::FontNotEmbedded, "font 'Symbol' not embedded")
            .with_location("Symbol"),
    );
    v.is_compliant = false;

    explain_known_unembeddable_fonts(&mut v);

    assert_eq!(v.errors.len(), 1, "the error was removed");
    assert_eq!(v.errors[0].code, ErrorCode::FontNotEmbedded);
    assert!(!v.is_compliant, "an unembedded font was called compliant");
    assert!(v
        .warnings
        .iter()
        .any(|w| w.code == WarningCode::KnownUnembeddableFont));
}

/// An unembedded font outside the known set gets no explanation.
#[test]
fn explanation_is_only_for_known_unembeddable_fonts() {
    use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

    let mut v = ValidationResult::new(PdfALevel::A1b);
    v.errors.push(
        ComplianceError::new(ErrorCode::FontNotEmbedded, "font 'Helvetica' not embedded")
            .with_location("Helvetica"),
    );
    v.is_compliant = false;

    explain_known_unembeddable_fonts(&mut v);

    assert_eq!(v.errors.len(), 1);
    assert!(v.warnings.is_empty(), "no warning should be emitted");
    assert!(!v.is_compliant);
}

#[test]
fn explanation_covers_zapf_dingbats_and_subset_prefixes() {
    // PDF subset fonts use the `ABCDEF+FontName` six-tag-char prefix
    // convention (ISO 32000-1 §9.6.4); they match the underlying font.
    use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

    let mut v = ValidationResult::new(PdfALevel::A1b);
    for name in ["ZapfDingbats", "ABCDEF+Symbol"] {
        v.errors.push(
            ComplianceError::new(ErrorCode::FontNotEmbedded, format!("font '{name}' not embedded"))
                .with_location(name),
        );
    }
    v.is_compliant = false;

    explain_known_unembeddable_fonts(&mut v);
    assert_eq!(v.errors.len(), 2, "the errors stay");
    assert_eq!(v.warnings.len(), 2);
    assert!(!v.is_compliant);
}

#[test]
fn explanation_rejects_substring_match() {
    // Names that merely _contain_ "Symbol" or "ZapfDingbats" as a
    // substring must NOT match — `MySymbolFont`, `ZapfDingbatsITC`,
    // etc. are arbitrary fonts unrelated to the unembeddable
    // Standard14 set.
    use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

    let mut v = ValidationResult::new(PdfALevel::A1b);
    for name in ["MySymbolFont", "ZapfDingbatsITC"] {
        v.errors.push(
            ComplianceError::new(ErrorCode::FontNotEmbedded, format!("font '{name}' not embedded"))
                .with_location(name),
        );
    }
    explain_known_unembeddable_fonts(&mut v);
    assert!(v.warnings.is_empty());
}

#[test]
fn explanation_carries_the_location() {
    use crate::compliance::types::{ComplianceError, ErrorCode, ValidationResult};

    let mut v = ValidationResult::new(PdfALevel::A1b);
    v.errors.push(
        ComplianceError::new(ErrorCode::FontNotEmbedded, "font 'Symbol' not embedded")
            .with_location("ABCDEF+Symbol"),
    );

    explain_known_unembeddable_fonts(&mut v);
    assert_eq!(v.warnings.len(), 1);
    assert_eq!(v.warnings[0].location.as_deref(), Some("ABCDEF+Symbol"));
}

#[test]
fn test_conversion_config_builder() {
    let config = ConversionConfig::new()
        .embed_fonts(false)
        .remove_javascript(false)
        .flatten_transparency(false);

    assert!(!config.embed_fonts);
    assert!(!config.remove_javascript);
    assert!(!config.flatten_transparency);
}

#[test]
fn test_converter_creation() {
    let converter = PdfAConverter::new(PdfALevel::A2b);
    assert_eq!(converter.level(), PdfALevel::A2b);
}

#[test]
fn test_conversion_result() {
    let mut result = ConversionResult::new(PdfALevel::A2b);
    assert!(!result.success);
    assert_eq!(result.level, PdfALevel::A2b);
    assert!(result.actions.is_empty());
    assert!(result.errors.is_empty());

    result.add_action(ConversionAction::new(ActionType::AddedXmpMetadata, "Test action"));
    assert_eq!(result.actions.len(), 1);

    result.add_error(ConversionError::new(ErrorCode::FontNotEmbedded, "Test error"));
    assert_eq!(result.errors.len(), 1);
}

#[test]
fn test_xmp_generation() {
    let converter = PdfAConverter::new(PdfALevel::A2b);
    let xmp = converter.generate_xmp_metadata();

    assert!(xmp.contains("<pdfaid:part>2</pdfaid:part>"));
    assert!(xmp.contains("<pdfaid:conformance>B</pdfaid:conformance>"));
}

#[test]
fn test_action_type() {
    let action = ConversionAction::new(ActionType::AddedXmpMetadata, "Added metadata")
        .with_fixed_error(ErrorCode::MissingXmpMetadata);

    assert_eq!(action.action_type, ActionType::AddedXmpMetadata);
    assert_eq!(action.fixed_error, Some(ErrorCode::MissingXmpMetadata));
}

#[test]
fn test_conversion_config_remove_encryption() {
    let config = ConversionConfig::default();
    assert!(config.remove_encryption);
    assert!(config.remove_embedded_files);
    assert!(!config.add_structure);
    assert!(config.icc_profile.is_none());
}

#[test]
fn test_conversion_config_with_icc_profile() {
    let profile = vec![1, 2, 3, 4];
    let config = ConversionConfig::new().with_icc_profile(profile.clone());
    assert_eq!(config.icc_profile.unwrap(), profile);
}

#[test]
fn test_converter_with_config() {
    let config = ConversionConfig::new().embed_fonts(false);
    let converter = PdfAConverter::new(PdfALevel::A1b).with_config(config);
    assert_eq!(converter.level(), PdfALevel::A1b);
}

#[test]
fn test_converter_levels() {
    for level in [
        PdfALevel::A1a,
        PdfALevel::A1b,
        PdfALevel::A2a,
        PdfALevel::A2b,
        PdfALevel::A2u,
        PdfALevel::A3a,
        PdfALevel::A3b,
        PdfALevel::A3u,
    ] {
        let converter = PdfAConverter::new(level);
        assert_eq!(converter.level(), level);
    }
}

#[test]
fn test_xmp_generation_a1b() {
    let converter = PdfAConverter::new(PdfALevel::A1b);
    let xmp = converter.generate_xmp_metadata();
    assert!(xmp.contains("<pdfaid:part>1</pdfaid:part>"));
    assert!(xmp.contains("<pdfaid:conformance>B</pdfaid:conformance>"));
    assert!(xmp.contains("xmpmeta"));
    assert!(xmp.contains("xpacket"));
}

#[test]
fn test_xmp_generation_a3a() {
    let converter = PdfAConverter::new(PdfALevel::A3a);
    let xmp = converter.generate_xmp_metadata();
    assert!(xmp.contains("<pdfaid:part>3</pdfaid:part>"));
    assert!(xmp.contains("<pdfaid:conformance>A</pdfaid:conformance>"));
}

#[test]
fn test_xmp_generation_a2u() {
    let converter = PdfAConverter::new(PdfALevel::A2u);
    let xmp = converter.generate_xmp_metadata();
    assert!(xmp.contains("<pdfaid:part>2</pdfaid:part>"));
    assert!(xmp.contains("<pdfaid:conformance>U</pdfaid:conformance>"));
}

#[test]
fn test_conversion_result_new() {
    let result = ConversionResult::new(PdfALevel::A2b);
    assert!(!result.success);
    assert_eq!(result.level, PdfALevel::A2b);
    assert!(result.actions.is_empty());
    assert!(result.errors.is_empty());
}

#[test]
fn test_conversion_result_add_action() {
    let mut result = ConversionResult::new(PdfALevel::A1b);
    result.add_action(ConversionAction::new(ActionType::RemovedJavaScript, "Removed JS"));
    result.add_action(ConversionAction::new(ActionType::RemovedEncryption, "Removed encryption"));
    assert_eq!(result.actions.len(), 2);
}

#[test]
fn test_conversion_result_add_error() {
    let mut result = ConversionResult::new(PdfALevel::A1b);
    result.add_error(ConversionError::new(ErrorCode::FontNotEmbedded, "Cannot embed font"));
    assert_eq!(result.errors.len(), 1);
    assert_eq!(result.errors[0].error_code, ErrorCode::FontNotEmbedded);
    assert_eq!(result.errors[0].reason, "Cannot embed font");
}

#[test]
fn test_conversion_action_debug_clone() {
    let action = ConversionAction::new(ActionType::AddedLanguage, "Added en");
    let cloned = action.clone();
    assert_eq!(cloned.action_type, ActionType::AddedLanguage);
    let debug = format!("{:?}", action);
    assert!(debug.contains("AddedLanguage"));
}

#[test]
fn test_conversion_error_debug_clone() {
    let error = ConversionError::new(ErrorCode::EncryptionNotAllowed, "Encrypted");
    let cloned = error.clone();
    assert_eq!(cloned.error_code, ErrorCode::EncryptionNotAllowed);
    let debug = format!("{:?}", error);
    assert!(debug.contains("EncryptionNotAllowed"));
}

#[test]
fn test_all_action_types() {
    let types = vec![
        ActionType::AddedXmpMetadata,
        ActionType::AddedPdfaIdentification,
        ActionType::EmbeddedFont,
        ActionType::AddedOutputIntent,
        ActionType::RemovedJavaScript,
        ActionType::RemovedEncryption,
        ActionType::FlattenedTransparency,
        ActionType::RemovedEmbeddedFiles,
        ActionType::AddedStructure,
        ActionType::FixedAnnotation,
        ActionType::AddedLanguage,
    ];
    for t in types {
        let copy = t;
        assert_eq!(t, copy);
        let debug = format!("{:?}", t);
        assert!(!debug.is_empty());
    }
}

#[test]
fn test_converter_debug_clone() {
    let converter = PdfAConverter::new(PdfALevel::A2b);
    let cloned = converter.clone();
    assert_eq!(cloned.level(), PdfALevel::A2b);
    let debug = format!("{:?}", converter);
    assert!(debug.contains("PdfAConverter"));
}

#[test]
fn test_srgb_icc_profile() {
    let profile = PdfAConverter::get_srgb_icc_profile();
    assert!(!profile.is_empty());
}

#[test]
fn test_conversion_config_debug_clone() {
    let config = ConversionConfig::new().embed_fonts(false);
    let cloned = config.clone();
    assert!(!cloned.embed_fonts);
    let debug = format!("{:?}", config);
    assert!(debug.contains("ConversionConfig"));
}

#[test]
fn test_conversion_result_debug_clone() {
    let result = ConversionResult::new(PdfALevel::A1a);
    let cloned = result.clone();
    assert_eq!(cloned.level, PdfALevel::A1a);
    let debug = format!("{:?}", result);
    assert!(debug.contains("ConversionResult"));
}
