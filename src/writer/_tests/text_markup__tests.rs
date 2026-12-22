use super::*;

#[test]
fn test_highlight_annotation() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![[72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0]];

    let highlight = TextMarkupAnnotation::highlight(rect, quads);

    assert!(matches!(highlight.markup_type, TextMarkupType::Highlight));
    assert!(matches!(highlight.color, Some(AnnotationColor::Rgb(1.0, 1.0, 0.0))));
}

#[test]
fn test_underline_annotation() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![[72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0]];

    let underline = TextMarkupAnnotation::underline(rect, quads);

    assert!(matches!(underline.markup_type, TextMarkupType::Underline));
}

#[test]
fn test_strikeout_annotation() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![[72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0]];

    let strikeout = TextMarkupAnnotation::strikeout(rect, quads);

    assert!(matches!(strikeout.markup_type, TextMarkupType::StrikeOut));
}

#[test]
fn test_squiggly_annotation() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![[72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0]];

    let squiggly = TextMarkupAnnotation::squiggly(rect, quads);

    assert!(matches!(squiggly.markup_type, TextMarkupType::Squiggly));
}

#[test]
fn test_from_rect() {
    let rect = Rect::new(100.0, 200.0, 50.0, 20.0);
    let highlight = TextMarkupAnnotation::from_rect(TextMarkupType::Highlight, rect);

    assert_eq!(highlight.quad_points.len(), 1);
    let quad = &highlight.quad_points[0];
    assert_eq!(quad[0], 100.0); // x1
    assert_eq!(quad[1], 200.0); // y1
    assert_eq!(quad[2], 150.0); // x2
}

#[test]
fn test_build_highlight() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![[72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0]];

    let highlight = TextMarkupAnnotation::highlight(rect, quads)
        .with_opacity(0.5)
        .with_contents("Important text")
        .with_author("Test User");

    let dict = highlight.build(&[]);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Highlight".to_string())));
    assert!(dict.contains_key("QuadPoints"));
    assert!(dict.contains_key("C")); // Color
    assert!(dict.contains_key("CA")); // Opacity
    assert!(dict.contains_key("Contents"));
    assert!(dict.contains_key("T")); // Author
}

#[test]
fn test_quad_points_serialization() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![
        [72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0],
        [72.0, 700.0, 172.0, 700.0, 172.0, 712.0, 72.0, 712.0],
    ];

    let highlight = TextMarkupAnnotation::highlight(rect, quads);
    let dict = highlight.build(&[]);

    if let Some(Object::Array(quad_array)) = dict.get("QuadPoints") {
        assert_eq!(quad_array.len(), 16); // 2 quads × 8 values
    } else {
        panic!("QuadPoints should be an array");
    }
}

#[test]
fn test_fluent_builder() {
    let rect = Rect::new(72.0, 720.0, 100.0, 12.0);
    let quads = vec![[72.0, 720.0, 172.0, 720.0, 172.0, 732.0, 72.0, 732.0]];

    let highlight = TextMarkupAnnotation::highlight(rect, quads)
        .with_color(0.5, 0.8, 0.2)
        .with_opacity(0.7)
        .with_contents("Note")
        .with_author("Reviewer")
        .with_subject("Important");

    assert!(matches!(highlight.color, Some(AnnotationColor::Rgb(0.5, 0.8, 0.2))));
    assert_eq!(highlight.opacity, Some(0.7));
    assert_eq!(highlight.contents, Some("Note".to_string()));
    assert_eq!(highlight.author, Some("Reviewer".to_string()));
    assert_eq!(highlight.subject, Some("Important".to_string()));
}
