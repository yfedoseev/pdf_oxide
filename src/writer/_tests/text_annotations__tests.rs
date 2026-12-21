use super::*;

#[test]
fn test_text_annotation_new() {
    let rect = Rect::new(72.0, 720.0, 24.0, 24.0);
    let note = TextAnnotation::new(rect, "Test note");

    assert_eq!(note.contents, "Test note");
    assert!(matches!(note.icon, TextAnnotationIcon::Note));
    assert!(!note.open);
    assert!(note.color.is_some());
}

#[test]
fn test_text_annotation_comment() {
    let rect = Rect::new(72.0, 720.0, 24.0, 24.0);
    let comment = TextAnnotation::comment(rect, "This is a comment");

    assert!(matches!(comment.icon, TextAnnotationIcon::Comment));
}

#[test]
fn test_text_annotation_icons() {
    let rect = Rect::new(72.0, 720.0, 24.0, 24.0);

    assert!(matches!(TextAnnotation::note(rect, "").icon, TextAnnotationIcon::Note));
    assert!(matches!(TextAnnotation::help(rect, "").icon, TextAnnotationIcon::Help));
    assert!(matches!(TextAnnotation::key(rect, "").icon, TextAnnotationIcon::Key));
    assert!(matches!(TextAnnotation::insert(rect, "").icon, TextAnnotationIcon::Insert));
    assert!(matches!(
        TextAnnotation::paragraph(rect, "").icon,
        TextAnnotationIcon::Paragraph
    ));
    assert!(matches!(
        TextAnnotation::new_paragraph(rect, "").icon,
        TextAnnotationIcon::NewParagraph
    ));
}

#[test]
fn test_text_annotation_build() {
    let rect = Rect::new(72.0, 720.0, 24.0, 24.0);
    let note = TextAnnotation::new(rect, "Important note")
        .with_icon(TextAnnotationIcon::Comment)
        .with_open(true)
        .with_color(1.0, 0.8, 0.0) // Orange
        .with_author("Reviewer")
        .with_subject("Review");

    let dict = note.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Text".to_string())));
    assert_eq!(dict.get("Name"), Some(&Object::Name("Comment".to_string())));
    assert_eq!(dict.get("Open"), Some(&Object::Boolean(true)));
    assert!(dict.contains_key("Contents"));
    assert!(dict.contains_key("C")); // Color
    assert!(dict.contains_key("T")); // Author
    assert!(dict.contains_key("Subj")); // Subject
}

#[test]
fn test_text_annotation_fluent_builder() {
    let rect = Rect::new(100.0, 500.0, 20.0, 20.0);
    let note = TextAnnotation::new(rect, "Test")
        .with_icon(TextAnnotationIcon::Help)
        .with_open(true)
        .with_opacity(0.8)
        .with_author("Author")
        .with_subject("Subject")
        .with_state("Accepted", "Review");

    assert!(matches!(note.icon, TextAnnotationIcon::Help));
    assert!(note.open);
    assert_eq!(note.opacity, Some(0.8));
    assert_eq!(note.author, Some("Author".to_string()));
    assert_eq!(note.subject, Some("Subject".to_string()));
    assert_eq!(note.state, Some("Accepted".to_string()));
    assert_eq!(note.state_model, Some("Review".to_string()));
}
