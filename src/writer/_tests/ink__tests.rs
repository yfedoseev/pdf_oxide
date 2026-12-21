use super::*;

#[test]
fn test_ink_annotation_new() {
    let ink = InkAnnotation::new();
    assert!(ink.strokes.is_empty());
    assert!(ink.color.is_some());
    assert_eq!(ink.line_width, Some(1.0));
}

#[test]
fn test_ink_with_single_stroke() {
    let stroke = vec![(100.0, 100.0), (150.0, 120.0), (200.0, 100.0)];
    let ink = InkAnnotation::with_stroke(stroke.clone());

    assert_eq!(ink.strokes.len(), 1);
    assert_eq!(ink.strokes[0], stroke);
}

#[test]
fn test_ink_with_multiple_strokes() {
    let strokes = vec![
        vec![(100.0, 100.0), (150.0, 120.0)],
        vec![(200.0, 200.0), (250.0, 220.0)],
    ];
    let ink = InkAnnotation::with_strokes(strokes.clone());

    assert_eq!(ink.strokes.len(), 2);
}

#[test]
fn test_ink_add_stroke() {
    let ink = InkAnnotation::new()
        .add_stroke(vec![(100.0, 100.0), (150.0, 120.0)])
        .add_stroke(vec![(200.0, 200.0), (250.0, 220.0)]);

    assert_eq!(ink.strokes.len(), 2);
}

#[test]
fn test_ink_calculate_rect() {
    let ink = InkAnnotation::new()
        .add_stroke(vec![(100.0, 100.0), (200.0, 200.0)])
        .with_line_width(2.0);

    let rect = ink.calculate_rect();

    // Should encompass all points with margin
    assert!(rect.x < 100.0);
    assert!(rect.y < 100.0);
    assert!(rect.x + rect.width > 200.0);
    assert!(rect.y + rect.height > 200.0);
}

#[test]
fn test_ink_build() {
    let ink = InkAnnotation::new()
        .add_stroke(vec![(100.0, 100.0), (150.0, 120.0), (200.0, 100.0)])
        .with_stroke_color(1.0, 0.0, 0.0)
        .with_line_width(2.0);

    let dict = ink.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Ink".to_string())));
    assert!(dict.contains_key("InkList"));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("C")); // Color
    assert!(dict.contains_key("BS")); // Border style
}

#[test]
fn test_ink_with_dashed_stroke() {
    let ink = InkAnnotation::new()
        .add_stroke(vec![(100.0, 100.0), (200.0, 100.0)])
        .with_dash_pattern(vec![3.0, 2.0]);

    assert_eq!(ink.dash_pattern, Some(vec![3.0, 2.0]));
    assert!(matches!(ink.border_style, Some(BorderStyleType::Dashed)));

    let dict = ink.build(&[]);
    assert!(dict.contains_key("BS"));
}

#[test]
fn test_ink_fluent_builder() {
    let ink = InkAnnotation::new()
        .add_stroke(vec![(100.0, 100.0), (200.0, 200.0)])
        .with_stroke_color(0.0, 0.0, 1.0)
        .with_line_width(3.0)
        .with_opacity(0.8)
        .with_author("Artist")
        .with_subject("Drawing")
        .with_contents("A simple line");

    assert_eq!(ink.line_width, Some(3.0));
    assert_eq!(ink.opacity, Some(0.8));
    assert_eq!(ink.author, Some("Artist".to_string()));
    assert_eq!(ink.subject, Some("Drawing".to_string()));
    assert_eq!(ink.contents, Some("A simple line".to_string()));
}

#[test]
fn test_ink_empty_strokes() {
    let ink = InkAnnotation::new();
    let rect = ink.calculate_rect();

    // Empty strokes should produce a zero-size rect
    assert_eq!(rect.width, 0.0);
    assert_eq!(rect.height, 0.0);
}
