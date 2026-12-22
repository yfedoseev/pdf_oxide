use super::*;

#[test]
fn test_text_style_font_mapping() {
    let mut style = TextStyle::default();
    assert_eq!(style.pdf_font_name(), "Helvetica");

    style.bold = true;
    assert_eq!(style.pdf_font_name(), "Helvetica-Bold");

    style.italic = true;
    assert_eq!(style.pdf_font_name(), "Helvetica-BoldOblique");

    style.bold = false;
    assert_eq!(style.pdf_font_name(), "Helvetica-Oblique");
}

#[test]
fn test_text_style_times_font() {
    let mut style = TextStyle {
        font_name: Some("Times New Roman".to_string()),
        ..Default::default()
    };
    assert_eq!(style.pdf_font_name(), "Times-Roman");

    style.bold = true;
    assert_eq!(style.pdf_font_name(), "Times-Bold");

    style.italic = true;
    assert_eq!(style.pdf_font_name(), "Times-BoldItalic");
}

#[test]
fn test_parse_color_hex() {
    let color = parse_color("FF0000").unwrap();
    assert!((color.0 - 1.0).abs() < 0.01);
    assert!(color.1 < 0.01);
    assert!(color.2 < 0.01);
}

#[test]
fn test_parse_color_named() {
    assert_eq!(parse_color("black"), Some((0.0, 0.0, 0.0)));
    assert_eq!(parse_color("white"), Some((1.0, 1.0, 1.0)));
    assert_eq!(parse_color("red"), Some((1.0, 0.0, 0.0)));
}

#[test]
fn test_half_points_to_points() {
    assert_eq!(half_points_to_points(24), 12.0);
    assert_eq!(half_points_to_points(22), 11.0);
}
