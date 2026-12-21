use super::*;

/// Every error code, kept exhaustive by the match below: adding a variant
/// fails to compile until it is listed here.
fn every_error_code() -> Vec<ErrorCode> {
    use ErrorCode::*;
    let all = vec![
        MissingXmpMetadata,
        MissingPdfaIdentification,
        InvalidPdfaIdentification,
        XmpMetadataMismatch,
        FontNotEmbedded,
        FontMissingTables,
        FontInvalidEncoding,
        FontMissingToUnicode,
        DeviceColorWithoutIntent,
        MissingOutputIntent,
        InvalidIccProfile,
        IccProfileVersionMismatch,
        UnsupportedImageCompression,
        InvalidImageColorSpace,
        LzwCompressionNotAllowed,
        MissingDocumentStructure,
        InvalidStructureTree,
        MissingLanguage,
        TransparencyNotAllowed,
        JavaScriptNotAllowed,
        MultimediaNotAllowed,
        ExternalContentNotAllowed,
        EncryptionNotAllowed,
        AlternatePresentationNotAllowed,
        InvalidAnnotation,
        MissingAppearanceStream,
        InvalidAction,
        LaunchActionNotAllowed,
        EmbeddedFileNotAllowed,
        MissingAfRelationship,
        PostScriptNotAllowed,
        ReferenceXObjectNotAllowed,
        OptionalContentIssue,
        FileStructureNotAllowed,
        UnreadableContent,
    ];
    for code in &all {
        match code {
            MissingXmpMetadata
            | MissingPdfaIdentification
            | InvalidPdfaIdentification
            | XmpMetadataMismatch
            | FontNotEmbedded
            | FontMissingTables
            | FontInvalidEncoding
            | FontMissingToUnicode
            | DeviceColorWithoutIntent
            | MissingOutputIntent
            | InvalidIccProfile
            | IccProfileVersionMismatch
            | UnsupportedImageCompression
            | InvalidImageColorSpace
            | LzwCompressionNotAllowed
            | MissingDocumentStructure
            | InvalidStructureTree
            | MissingLanguage
            | TransparencyNotAllowed
            | JavaScriptNotAllowed
            | MultimediaNotAllowed
            | ExternalContentNotAllowed
            | EncryptionNotAllowed
            | AlternatePresentationNotAllowed
            | InvalidAnnotation
            | MissingAppearanceStream
            | InvalidAction
            | LaunchActionNotAllowed
            | EmbeddedFileNotAllowed
            | MissingAfRelationship
            | PostScriptNotAllowed
            | ReferenceXObjectNotAllowed
            | OptionalContentIssue
            | FileStructureNotAllowed
            | UnreadableContent => {},
        }
    }
    all
}

#[test]
fn test_no_two_error_codes_display_alike() {
    let mut seen = std::collections::HashMap::new();
    for code in every_error_code() {
        let shown = code.to_string();
        if let Some(other) = seen.insert(shown.clone(), code) {
            panic!("{other:?} and {code:?} both display as {shown}");
        }
    }
}

#[test]
fn test_pdf_a_level_properties() {
    assert_eq!(PdfALevel::A1a.part(), PdfAPart::Part1);
    assert_eq!(PdfALevel::A2b.part(), PdfAPart::Part2);
    assert_eq!(PdfALevel::A3u.part(), PdfAPart::Part3);

    assert!(PdfALevel::A1a.requires_structure());
    assert!(!PdfALevel::A1b.requires_structure());
    assert!(PdfALevel::A2a.requires_structure());

    assert!(!PdfALevel::A1a.allows_transparency());
    assert!(PdfALevel::A2b.allows_transparency());

    assert!(!PdfALevel::A2b.allows_embedded_files());
    assert!(PdfALevel::A3b.allows_embedded_files());
}

#[test]
fn test_pdf_a_level_xmp() {
    assert_eq!(PdfALevel::A1b.xmp_part(), "1");
    assert_eq!(PdfALevel::A1b.xmp_conformance(), "B");
    assert_eq!(PdfALevel::A2u.xmp_conformance(), "U");
}

#[test]
fn test_pdf_a_level_from_xmp() {
    assert_eq!(PdfALevel::from_xmp("1", "A"), Some(PdfALevel::A1a));
    assert_eq!(PdfALevel::from_xmp("2", "b"), Some(PdfALevel::A2b));
    assert_eq!(PdfALevel::from_xmp("3", "U"), Some(PdfALevel::A3u));
    assert_eq!(PdfALevel::from_xmp("4", "A"), None);
}

#[test]
fn test_pdf_a_level_display() {
    assert_eq!(format!("{}", PdfALevel::A1b), "PDF/A-1b");
    assert_eq!(format!("{}", PdfALevel::A2u), "PDF/A-2u");
}

#[test]
fn test_validation_result() {
    let mut result = ValidationResult::new(PdfALevel::A2b);
    assert!(!result.is_compliant);
    assert!(!result.has_errors());

    result.add_error(ComplianceError::new(
        ErrorCode::FontNotEmbedded,
        "Font 'Arial' is not embedded",
    ));
    assert!(result.has_errors());
    assert!(!result.is_compliant);
}

#[test]
fn test_compliance_error_display() {
    let error = ComplianceError::new(ErrorCode::FontNotEmbedded, "Font not embedded")
        .with_location("Page 1");
    let display = format!("{}", error);
    assert!(display.contains("[FONT-001]"));
    assert!(display.contains("Page 1"));
}
