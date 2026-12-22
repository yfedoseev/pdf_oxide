use super::*;

#[test]
fn test_freetext_new() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let ft = FreeTextAnnotation::new(rect, "Test text");

    assert_eq!(ft.contents, "Test text");
    assert!(matches!(ft.alignment, TextAlignment::Left));
    assert!(matches!(ft.intent, FreeTextIntent::FreeText));
    assert!(ft.default_appearance.contains("/Helv"));
}

#[test]
fn test_freetext_callout() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let callout = vec![100.0, 600.0, 150.0, 650.0, 172.0, 700.0];
    let ft = FreeTextAnnotation::callout(rect, "Callout text", callout.clone());

    assert!(matches!(ft.intent, FreeTextIntent::FreeTextCallout));
    assert_eq!(ft.callout_line, Some(callout));
}

#[test]
fn test_freetext_typewriter() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let ft = FreeTextAnnotation::typewriter(rect, "Typed text");

    assert!(matches!(ft.intent, FreeTextIntent::FreeTextTypeWriter));
}

#[test]
fn test_freetext_with_font() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let ft = FreeTextAnnotation::new(rect, "Text").with_font("Courier", 14.0);

    assert!(ft.default_appearance.contains("/Cour"));
    assert!(ft.default_appearance.contains("14"));
}

#[test]
fn test_freetext_with_alignment() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let ft = FreeTextAnnotation::new(rect, "Centered").with_alignment(TextAlignment::Center);

    assert!(matches!(ft.alignment, TextAlignment::Center));

    let dict = ft.build(&[]);
    assert_eq!(dict.get("Q"), Some(&Object::Integer(1)));
}

#[test]
fn test_freetext_build() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let ft = FreeTextAnnotation::new(rect, "Test content")
        .with_font("Helvetica", 12.0)
        .with_alignment(TextAlignment::Right)
        .with_background_color(1.0, 1.0, 0.8) // Light yellow
        .with_border(BorderStyleType::Solid, 1.0)
        .with_author("Author");

    let dict = ft.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("FreeText".to_string())));
    assert!(dict.contains_key("DA")); // Default Appearance
    assert_eq!(dict.get("Q"), Some(&Object::Integer(2))); // Right alignment
    assert!(dict.contains_key("IC")); // Interior color
    assert!(dict.contains_key("BS")); // Border style
    assert!(dict.contains_key("T")); // Author
}

#[test]
fn test_freetext_callout_build() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let callout = vec![50.0, 650.0, 72.0, 700.0];
    let ft = FreeTextAnnotation::callout(rect, "Note", callout)
        .with_line_ending(LineEndingStyle::OpenArrow);

    let dict = ft.build(&[]);

    assert_eq!(dict.get("IT"), Some(&Object::Name("FreeTextCallout".to_string())));
    assert!(dict.contains_key("CL"));
    assert_eq!(dict.get("LE"), Some(&Object::Name("OpenArrow".to_string())));
}

#[test]
fn test_freetext_fluent_builder() {
    let rect = Rect::new(100.0, 500.0, 150.0, 30.0);
    let ft = FreeTextAnnotation::new(rect, "Text")
        .with_font("Times", 10.0)
        .with_alignment(TextAlignment::Center)
        .with_background_color(0.9, 0.9, 1.0)
        .with_opacity(0.9)
        .with_padding(5.0, 5.0, 5.0, 5.0)
        .with_author("Reviewer")
        .with_subject("Comment");

    assert!(matches!(ft.alignment, TextAlignment::Center));
    assert_eq!(ft.opacity, Some(0.9));
    assert_eq!(ft.rect_differences, Some([5.0, 5.0, 5.0, 5.0]));
    assert_eq!(ft.author, Some("Reviewer".to_string()));
    assert_eq!(ft.subject, Some("Comment".to_string()));
}

#[test]
fn test_freetext_no_border() {
    let rect = Rect::new(72.0, 700.0, 200.0, 50.0);
    let ft = FreeTextAnnotation::new(rect, "Text").with_no_border();

    assert_eq!(ft.border_width, Some(0.0));
}
