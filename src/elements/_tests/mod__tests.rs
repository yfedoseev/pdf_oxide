use super::*;

#[test]
fn test_content_element_bbox() {
    let text = TextContent {
        artifact_type: None,
        text: "Test".to_string(),
        bbox: Rect::new(10.0, 20.0, 50.0, 12.0),
        font: FontSpec::default(),
        style: TextStyle::default(),
        reading_order: Some(0),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    };

    let element = ContentElement::Text(text);
    let bbox = element.bbox();

    assert_eq!(bbox.x, 10.0);
    assert_eq!(bbox.y, 20.0);
    assert_eq!(bbox.width, 50.0);
    assert_eq!(bbox.height, 12.0);
}

#[test]
fn test_content_element_type_checks() {
    let text = ContentElement::Text(TextContent {
        artifact_type: None,
        text: "Test".to_string(),
        bbox: Rect::new(0.0, 0.0, 10.0, 10.0),
        font: FontSpec::default(),
        style: TextStyle::default(),
        reading_order: None,
        origin: None,
        rotation_degrees: None,
        matrix: None,
    });

    assert!(text.is_text());
    assert!(!text.is_image());
    assert!(!text.is_path());
    assert!(text.as_text().is_some());
    assert!(text.as_image().is_none());
}

#[test]
fn test_reading_order() {
    let text = ContentElement::Text(TextContent {
        artifact_type: None,
        text: "First".to_string(),
        bbox: Rect::new(0.0, 0.0, 10.0, 10.0),
        font: FontSpec::default(),
        style: TextStyle::default(),
        reading_order: Some(5),
        origin: None,
        rotation_degrees: None,
        matrix: None,
    });

    assert_eq!(text.reading_order(), Some(5));
}
