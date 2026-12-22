use super::*;

// Popup tests
#[test]
fn test_popup_new() {
    let rect = Rect::new(300.0, 500.0, 200.0, 150.0);
    let popup = PopupAnnotation::new(rect);

    assert_eq!(popup.rect, rect);
    assert!(!popup.open);
}

#[test]
fn test_popup_open() {
    let rect = Rect::new(300.0, 500.0, 200.0, 150.0);
    let popup = PopupAnnotation::open(rect);

    assert!(popup.open);
}

#[test]
fn test_popup_build() {
    let popup = PopupAnnotation::new(Rect::new(100.0, 100.0, 200.0, 150.0));

    let dict = popup.build(&[]);

    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Popup".to_string())));
    assert_eq!(dict.get("Open"), Some(&Object::Boolean(false)));
}

// Caret tests
#[test]
fn test_caret_new() {
    let rect = Rect::new(100.0, 700.0, 10.0, 10.0);
    let caret = CaretAnnotation::new(rect);

    assert_eq!(caret.rect, rect);
    assert_eq!(caret.symbol, CaretSymbol::None);
}

#[test]
fn test_caret_paragraph() {
    let rect = Rect::new(100.0, 700.0, 10.0, 10.0);
    let caret = CaretAnnotation::paragraph(rect);

    assert_eq!(caret.symbol, CaretSymbol::Paragraph);
}

#[test]
fn test_caret_symbol_names() {
    assert_eq!(CaretSymbol::None.pdf_name(), "None");
    assert_eq!(CaretSymbol::Paragraph.pdf_name(), "P");
}

#[test]
fn test_caret_build() {
    let caret =
        CaretAnnotation::new(Rect::new(100.0, 700.0, 10.0, 10.0)).with_contents("Insert here");

    let dict = caret.build(&[]);

    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Caret".to_string())));
    assert_eq!(dict.get("Sy"), Some(&Object::Name("None".to_string())));
    assert!(dict.contains_key("Contents"));
}

#[test]
fn test_caret_fluent_builder() {
    let caret = CaretAnnotation::new(Rect::new(100.0, 700.0, 10.0, 10.0))
        .with_symbol(CaretSymbol::Paragraph)
        .with_contents("Insert paragraph")
        .with_author("Editor");

    assert_eq!(caret.symbol, CaretSymbol::Paragraph);
    assert_eq!(caret.contents, Some("Insert paragraph".to_string()));
    assert_eq!(caret.author, Some("Editor".to_string()));
}

// FileAttachment tests
#[test]
fn test_file_attachment_new() {
    let rect = Rect::new(72.0, 600.0, 24.0, 24.0);
    let file = FileAttachmentAnnotation::new(rect, "document.pdf");

    assert_eq!(file.rect, rect);
    assert_eq!(file.file_name, "document.pdf");
    assert_eq!(file.icon, FileAttachmentIcon::PushPin);
}

#[test]
fn test_file_attachment_icons() {
    assert_eq!(FileAttachmentIcon::PushPin.pdf_name(), "PushPin");
    assert_eq!(FileAttachmentIcon::Graph.pdf_name(), "Graph");
    assert_eq!(FileAttachmentIcon::Paperclip.pdf_name(), "Paperclip");
    assert_eq!(FileAttachmentIcon::Tag.pdf_name(), "Tag");
}

#[test]
fn test_file_attachment_build() {
    let file = FileAttachmentAnnotation::new(Rect::new(72.0, 600.0, 24.0, 24.0), "report.xlsx")
        .with_icon(FileAttachmentIcon::Paperclip)
        .with_description("Monthly report");

    let dict = file.build(&[]);

    assert_eq!(dict.get("Subtype"), Some(&Object::Name("FileAttachment".to_string())));
    assert_eq!(dict.get("Name"), Some(&Object::Name("Paperclip".to_string())));
    assert!(dict.contains_key("FS"));
}

// Redact tests
#[test]
fn test_redact_new() {
    let rect = Rect::new(72.0, 500.0, 200.0, 20.0);
    let redact = RedactAnnotation::new(rect);

    assert_eq!(redact.rect, rect);
    assert!(redact.interior_color.is_some());
}

#[test]
fn test_redact_with_overlay() {
    let redact = RedactAnnotation::new(Rect::new(72.0, 500.0, 200.0, 20.0))
        .with_overlay_text("REDACTED")
        .with_overlay_text_alignment(1); // Center

    assert_eq!(redact.overlay_text, Some("REDACTED".to_string()));
    assert_eq!(redact.overlay_text_alignment, 1);
}

#[test]
fn test_redact_build() {
    let redact = RedactAnnotation::new(Rect::new(72.0, 500.0, 200.0, 20.0))
        .with_overlay_text("CONFIDENTIAL")
        .with_interior_color(AnnotationColor::black());

    let dict = redact.build(&[]);

    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Redact".to_string())));
    assert!(dict.contains_key("IC"));
    assert!(dict.contains_key("OverlayText"));
}

#[test]
fn test_redact_with_quads() {
    let rect = Rect::new(72.0, 500.0, 200.0, 20.0);
    let quads = vec![[72.0, 500.0, 272.0, 500.0, 272.0, 520.0, 72.0, 520.0]];
    let redact = RedactAnnotation::with_quads(rect, quads);

    assert!(redact.quad_points.is_some());

    let dict = redact.build(&[]);
    assert!(dict.contains_key("QuadPoints"));
}
