use super::*;
use crate::annotation_types::AnnotationSubtype;
use crate::annotations::Annotation as ReadAnnotation;
use crate::elements::{
    ColorSpace, FontSpec, ImageContent, ImageFormat, LineCap, LineJoin, PathContent, PathOperation,
    TableCellContent, TableContent, TableDetectionInfo, TableRowContent, TextStyle,
};
use crate::layout::Color;
use crate::writer::LinkAnnotation;

// =========================================================================
// Helper constructors
// =========================================================================

fn create_test_text(text: &str, x: f32, y: f32) -> TextContent {
    TextContent {
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(x, y, 100.0, 12.0),
        font: FontSpec {
            name: "Helvetica".to_string(),
            size: 12.0,
        },
        style: TextStyle::default(),
        reading_order: None,
        origin: None,
        rotation_degrees: None,
        matrix: None,
    }
}

fn create_test_image(x: f32, y: f32, w: u32, h: u32) -> ImageContent {
    ImageContent::new(Rect::new(x, y, 200.0, 150.0), ImageFormat::Jpeg, vec![0u8; 100], w, h)
}

fn create_test_path() -> PathContent {
    PathContent::from_operations(vec![
        PathOperation::MoveTo(10.0, 10.0),
        PathOperation::LineTo(100.0, 10.0),
        PathOperation::LineTo(100.0, 100.0),
        PathOperation::ClosePath,
    ])
    .with_stroke(Color::new(1.0, 0.0, 0.0))
    .with_fill(Color::new(0.0, 0.0, 1.0))
    .with_stroke_width(2.0)
}

fn create_test_table() -> TableContent {
    let mut table = TableContent::new(Rect::new(50.0, 400.0, 300.0, 100.0));
    table.add_row(TableRowContent::header(vec![
        TableCellContent::header("Name"),
        TableCellContent::header("Value"),
    ]));
    table.add_row(TableRowContent::new(vec![
        TableCellContent::new("Alpha"),
        TableCellContent::new("100"),
    ]));
    table.add_row(TableRowContent::new(vec![
        TableCellContent::new("Beta"),
        TableCellContent::new("200"),
    ]));
    table
}

fn create_test_page_with_texts() -> PdfPage {
    let text1 = create_test_text("Hello", 10.0, 700.0);
    let text2 = create_test_text("World", 10.0, 680.0);
    let text3 = create_test_text("Foo", 10.0, 660.0);

    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![
            ContentElement::Text(text1),
            ContentElement::Text(text2),
            ContentElement::Text(text3),
        ],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    PdfPage::from_structure(0, root, 612.0, 792.0)
}

fn create_mixed_page() -> PdfPage {
    let text = create_test_text("Sample text", 10.0, 700.0);
    let image = create_test_image(10.0, 500.0, 800, 600);
    let path = create_test_path();
    let table = create_test_table();

    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![
            ContentElement::Text(text),
            ContentElement::Image(image),
            ContentElement::Path(path),
            ContentElement::Table(table),
        ],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    PdfPage::from_structure(0, root, 612.0, 792.0)
}

fn create_nested_page() -> PdfPage {
    let text1 = create_test_text("Top level", 10.0, 750.0);
    let nested_text = create_test_text("Nested text", 20.0, 600.0);
    let nested_image = create_test_image(20.0, 400.0, 640, 480);

    let inner_structure = StructureElement {
        structure_type: "P".to_string(),
        bbox: Rect::new(15.0, 350.0, 500.0, 300.0),
        children: vec![
            ContentElement::Text(nested_text),
            ContentElement::Image(nested_image),
        ],
        reading_order: Some(1),
        alt_text: None,
        language: None,
    };

    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![
            ContentElement::Text(text1),
            ContentElement::Structure(inner_structure),
        ],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    PdfPage::from_structure(0, root, 612.0, 792.0)
}

fn create_read_annotation() -> ReadAnnotation {
    ReadAnnotation {
        annotation_type: "Annot".to_string(),
        subtype: Some("Text".to_string()),
        subtype_enum: AnnotationSubtype::Text,
        contents: Some("A note".to_string()),
        rect: Some([100.0, 200.0, 300.0, 400.0]),
        author: None,
        creation_date: None,
        modification_date: None,
        subject: None,
        destination: None,
        action: None,
        quad_points: None,
        color: Some(vec![1.0, 0.0, 0.0]),
        opacity: None,
        flags: crate::annotation_types::AnnotationFlags::empty(),
        border: None,
        interior_color: None,
        field_type: None,
        field_name: None,
        field_value: None,
        default_value: None,
        field_flags: None,
        options: None,
        appearance_state: None,
        markup_3d: None,
        raw_dict: None,
        uri_is_map: false,
        new_window: None,
        file_specification: None,
        name: None,
        popup: None,
        in_reply_to: None,
        reply_type: None,
        state: None,
        state_model: None,
        additional_actions: Vec::new(),
        subtype_entries: None,
        border_style: None,
    }
}

// =========================================================================
// ElementId tests
// =========================================================================

#[test]
fn test_element_id_generation() {
    let id1 = ElementId::new();
    let id2 = ElementId::new();
    assert_ne!(id1, id2);
}

#[test]
fn test_element_id_default() {
    let id1 = ElementId::default();
    let id2 = ElementId::default();
    assert_ne!(id1, id2);
}

#[test]
fn test_element_id_clone_eq() {
    let id = ElementId::new();
    let cloned = id;
    assert_eq!(id, cloned);
}

#[test]
fn test_element_id_hash() {
    let id = ElementId::new();
    let mut set = HashSet::new();
    set.insert(id);
    assert!(set.contains(&id));
}

#[test]
fn test_element_id_debug() {
    let id = ElementId::new();
    let debug = format!("{:?}", id);
    assert!(debug.starts_with("ElementId("));
}

// =========================================================================
// ElementPath tests
// =========================================================================

#[test]
fn test_element_path_new() {
    let path = ElementPath::new();
    assert!(path.path.is_empty());
}

#[test]
fn test_element_path_with_child() {
    let path = ElementPath::new();
    let child = path.with_child(3);
    assert_eq!(child.path, vec![3]);
    // Original path is unchanged
    assert!(path.path.is_empty());
}

#[test]
fn test_element_path_chained() {
    let path = ElementPath::new().with_child(0).with_child(2).with_child(1);
    assert_eq!(path.path, vec![0, 2, 1]);
}

#[test]
fn test_element_path_debug() {
    let path = ElementPath::new().with_child(5);
    let debug = format!("{:?}", path);
    assert!(debug.contains("5"));
}

// =========================================================================
// PdfText tests
// =========================================================================

#[test]
fn test_pdf_text_font_name() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    assert_eq!(text.font_name(), "Helvetica");
}

#[test]
fn test_pdf_text_font_size() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    assert_eq!(text.font_size(), 12.0);
}

#[test]
fn test_pdf_text_bbox() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 50.0, 100.0),
        path: ElementPath::new(),
    };
    let bbox = text.bbox();
    assert_eq!(bbox.x, 50.0);
    assert_eq!(bbox.y, 100.0);
}

#[test]
fn test_pdf_text_is_bold_and_italic() {
    let mut content = create_test_text("Bold text", 0.0, 0.0);
    content.style = TextStyle::bold_italic();
    let text = PdfText {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    assert!(text.is_bold());
    assert!(text.is_italic());
}

#[test]
fn test_pdf_text_color() {
    let mut content = create_test_text("Red text", 0.0, 0.0);
    content.style.color = Color::new(1.0, 0.0, 0.0);
    let text = PdfText {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let color = text.color();
    assert_eq!(color.r, 1.0);
    assert_eq!(color.g, 0.0);
    assert_eq!(color.b, 0.0);
}

#[test]
fn test_pdf_text_set_text() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Original", 0.0, 0.0),
        path: ElementPath::new(),
    };
    text.set_text("Updated");
    assert_eq!(text.text(), "Updated");
}

#[test]
fn test_pdf_text_set_style() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    text.set_style(TextStyle::bold());
    assert!(text.is_bold());
}

#[test]
fn test_pdf_text_value_alias() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };

    // Test value() alias
    assert_eq!(text.value(), "Hello");
    assert_eq!(text.text(), text.value());

    // Test set_value() alias
    text.set_value("Goodbye");
    assert_eq!(text.value(), "Goodbye");
}

#[test]
fn test_pdf_text_append() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };

    text.append(" World");
    assert_eq!(text.text(), "Hello World");
}

#[test]
fn test_pdf_text_replace() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello Hello Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };

    let count = text.replace("Hello", "Hi");
    assert_eq!(count, 3);
    assert_eq!(text.text(), "Hi Hi Hi");
}

#[test]
fn test_pdf_text_replace_no_match() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    let count = text.replace("xyz", "abc");
    assert_eq!(count, 0);
    assert_eq!(text.text(), "Hello");
}

#[test]
fn test_pdf_text_clear() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };

    text.clear();
    assert!(text.is_empty());
    assert_eq!(text.len(), 0);
}

#[test]
fn test_pdf_text_contains() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello World", 0.0, 0.0),
        path: ElementPath::new(),
    };

    assert!(text.contains("World"));
    assert!(!text.contains("Foo"));
}

#[test]
fn test_pdf_text_starts_with_ends_with() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello World", 0.0, 0.0),
        path: ElementPath::new(),
    };

    assert!(text.starts_with("Hello"));
    assert!(text.ends_with("World"));
    assert!(!text.starts_with("World"));
    assert!(!text.ends_with("Hello"));
}

#[test]
fn test_pdf_text_origin() {
    let mut content = create_test_text("Hello", 0.0, 0.0);
    content.origin = Some(crate::geometry::Point::new(50.0, 100.0));
    let text = PdfText {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let origin = text.origin().unwrap();
    assert_eq!(origin.x, 50.0);
    assert_eq!(origin.y, 100.0);
}

#[test]
fn test_pdf_text_origin_none() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    assert!(text.origin().is_none());
}

#[test]
fn test_pdf_text_rotation_degrees() {
    let mut content = create_test_text("Rotated", 0.0, 0.0);
    content.rotation_degrees = Some(45.0);
    let text = PdfText {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    assert_eq!(text.rotation_degrees(), Some(45.0));
    assert!(text.is_rotated());
}

#[test]
fn test_pdf_text_rotation_radians() {
    let mut content = create_test_text("Rotated", 0.0, 0.0);
    content.rotation_degrees = Some(180.0);
    let text = PdfText {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let radians = text.rotation_radians().unwrap();
    assert!((radians - std::f32::consts::PI).abs() < 0.01);
}

#[test]
fn test_pdf_text_not_rotated() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Normal", 0.0, 0.0),
        path: ElementPath::new(),
    };
    assert!(!text.is_rotated());
    assert!(text.rotation_degrees().is_none());
    assert!(text.rotation_radians().is_none());
}

#[test]
fn test_pdf_text_matrix() {
    let mut content = create_test_text("Hello", 0.0, 0.0);
    content.matrix = Some([1.0, 0.0, 0.0, 1.0, 100.0, 200.0]);
    let text = PdfText {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let m = text.matrix().unwrap();
    assert_eq!(m, [1.0, 0.0, 0.0, 1.0, 100.0, 200.0]);
}

#[test]
fn test_pdf_text_set_matrix() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    text.set_matrix([0.707, 0.707, -0.707, 0.707, 50.0, 50.0]);
    let m = text.matrix().unwrap();
    assert_eq!(m[0], 0.707);
}

#[test]
fn test_pdf_text_set_origin() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    text.set_origin(crate::geometry::Point::new(25.0, 75.0));
    let origin = text.origin().unwrap();
    assert_eq!(origin.x, 25.0);
    assert_eq!(origin.y, 75.0);
}

#[test]
fn test_pdf_text_set_rotation() {
    let mut text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    text.set_rotation(90.0);
    assert_eq!(text.rotation_degrees(), Some(90.0));
    assert!(text.is_rotated());
}

#[test]
fn test_pdf_text_len_nonempty() {
    let text = PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    };
    assert_eq!(text.len(), 5);
    assert!(!text.is_empty());
}

// =========================================================================
// PdfImage tests
// =========================================================================

#[test]
fn test_pdf_image_id() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 800, 600),
        path: ElementPath::new(),
    };
    // id() should return the same id
    let _ = image.id();
}

#[test]
fn test_pdf_image_bbox() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(50.0, 100.0, 800, 600),
        path: ElementPath::new(),
    };
    let bbox = image.bbox();
    assert_eq!(bbox.x, 50.0);
    assert_eq!(bbox.y, 100.0);
}

#[test]
fn test_pdf_image_format() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 800, 600),
        path: ElementPath::new(),
    };
    assert_eq!(image.format(), ImageFormat::Jpeg);
}

#[test]
fn test_pdf_image_dimensions() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 1920, 1080),
        path: ElementPath::new(),
    };
    assert_eq!(image.dimensions(), (1920, 1080));
}

#[test]
fn test_pdf_image_aspect_ratio() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 1920, 1080),
        path: ElementPath::new(),
    };
    let ratio = image.aspect_ratio();
    assert!((ratio - (1920.0 / 1080.0)).abs() < 0.01);
}

#[test]
fn test_pdf_image_is_grayscale() {
    let mut content = create_test_image(0.0, 0.0, 100, 100);
    content.color_space = ColorSpace::Gray;
    let image = PdfImage {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    assert!(image.is_grayscale());
}

#[test]
fn test_pdf_image_not_grayscale() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 100, 100),
        path: ElementPath::new(),
    };
    assert!(!image.is_grayscale());
}

#[test]
fn test_pdf_image_alt_text() {
    let mut content = create_test_image(0.0, 0.0, 100, 100);
    content.alt_text = Some("A landscape photo".to_string());
    let image = PdfImage {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    assert_eq!(image.alt_text(), Some("A landscape photo"));
}

#[test]
fn test_pdf_image_alt_text_none() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 100, 100),
        path: ElementPath::new(),
    };
    assert!(image.alt_text().is_none());
}

#[test]
fn test_pdf_image_set_alt_text() {
    let mut image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 100, 100),
        path: ElementPath::new(),
    };
    image.set_alt_text("New alt text");
    assert_eq!(image.alt_text(), Some("New alt text"));
}

#[test]
fn test_pdf_image_resolution() {
    // 200px in 200pt width => 200 / (200/72) = 72 DPI
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 200, 150),
        path: ElementPath::new(),
    };
    let res = image.resolution();
    assert!(res.is_some());
}

#[test]
fn test_pdf_image_horizontal_vertical_dpi() {
    let image = PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 200, 150),
        path: ElementPath::new(),
    };
    assert!(image.horizontal_dpi().is_some());
    assert!(image.vertical_dpi().is_some());
}

#[test]
fn test_pdf_image_resolution_classification() {
    // 600px in 144pt (2 inches) = 300 DPI => high resolution
    let high_res =
        ImageContent::new(Rect::new(0.0, 0.0, 144.0, 144.0), ImageFormat::Png, vec![], 600, 600);
    let image = PdfImage {
        id: ElementId::new(),
        content: high_res,
        path: ElementPath::new(),
    };
    assert!(image.is_high_resolution());
    assert!(!image.is_low_resolution());
    assert!(!image.is_medium_resolution());
}

#[test]
fn test_pdf_image_low_resolution() {
    // 72px in 72pt (1 inch) = 72 DPI => low
    let low_res =
        ImageContent::new(Rect::new(0.0, 0.0, 72.0, 72.0), ImageFormat::Png, vec![], 72, 72);
    let image = PdfImage {
        id: ElementId::new(),
        content: low_res,
        path: ElementPath::new(),
    };
    assert!(image.is_low_resolution());
    assert!(!image.is_high_resolution());
}

#[test]
fn test_pdf_image_medium_resolution() {
    // 200px in 72pt (1 inch) = 200 DPI => medium
    let med_res =
        ImageContent::new(Rect::new(0.0, 0.0, 72.0, 72.0), ImageFormat::Png, vec![], 200, 200);
    let image = PdfImage {
        id: ElementId::new(),
        content: med_res,
        path: ElementPath::new(),
    };
    assert!(image.is_medium_resolution());
}

// =========================================================================
// PdfPath tests
// =========================================================================

#[test]
fn test_pdf_path_id_and_bbox() {
    let id = ElementId::new();
    let path_content = create_test_path();
    let pdf_path = PdfPath {
        id,
        content: path_content,
        path: ElementPath::new(),
    };
    assert_eq!(pdf_path.id(), id);
    let bbox = pdf_path.bbox();
    assert_eq!(bbox.x, 10.0);
    assert_eq!(bbox.y, 10.0);
}

#[test]
fn test_pdf_path_operations() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    assert_eq!(pdf_path.operations().len(), 4);
}

#[test]
fn test_pdf_path_stroke_and_fill_colors() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    let stroke = pdf_path.stroke_color().unwrap();
    assert_eq!(stroke.r, 1.0);
    assert_eq!(stroke.g, 0.0);

    let fill = pdf_path.fill_color().unwrap();
    assert_eq!(fill.b, 1.0);
}

#[test]
fn test_pdf_path_stroke_width() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    assert_eq!(pdf_path.stroke_width(), 2.0);
}

#[test]
fn test_pdf_path_has_stroke_and_fill() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    assert!(pdf_path.has_stroke());
    assert!(pdf_path.has_fill());
}

#[test]
fn test_pdf_path_line_cap_and_join() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    assert_eq!(pdf_path.line_cap(), LineCap::Butt);
    assert_eq!(pdf_path.line_join(), LineJoin::Miter);
}

#[test]
fn test_pdf_path_is_closed() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    assert!(pdf_path.is_closed());
}

#[test]
fn test_pdf_path_not_closed() {
    let content = PathContent::line(0.0, 0.0, 100.0, 100.0);
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    assert!(!pdf_path.is_closed());
}

#[test]
fn test_pdf_path_set_stroke_color() {
    let mut pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    pdf_path.set_stroke_color(Some(Color::new(0.0, 1.0, 0.0)));
    let stroke = pdf_path.stroke_color().unwrap();
    assert_eq!(stroke.g, 1.0);
}

#[test]
fn test_pdf_path_set_fill_color() {
    let mut pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    pdf_path.set_fill_color(None);
    assert!(!pdf_path.has_fill());
    assert!(pdf_path.fill_color().is_none());
}

#[test]
fn test_pdf_path_set_stroke_width() {
    let mut pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    pdf_path.set_stroke_width(5.0);
    assert_eq!(pdf_path.stroke_width(), 5.0);
}

#[test]
fn test_pdf_path_to_svg_move_and_line() {
    let content = PathContent::line(10.0, 20.0, 100.0, 200.0);
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("M 10 20"));
    assert!(svg.contains("L 100 200"));
    assert!(svg.starts_with("<path"));
    assert!(svg.ends_with("/>"));
}

#[test]
fn test_pdf_path_to_svg_curve() {
    let content = PathContent::from_operations(vec![
        PathOperation::MoveTo(0.0, 0.0),
        PathOperation::CurveTo(10.0, 20.0, 30.0, 40.0, 50.0, 60.0),
    ]);
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("C 10 20 30 40 50 60"));
}

#[test]
fn test_pdf_path_to_svg_rectangle() {
    let content = PathContent::rect(10.0, 20.0, 50.0, 30.0);
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("M 10 20"));
    assert!(svg.contains("Z"));
}

#[test]
fn test_pdf_path_to_svg_close_path() {
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("Z"));
}

#[test]
fn test_pdf_path_to_svg_stroke_attributes() {
    let content = create_test_path();
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    // Has stroke color (red)
    assert!(svg.contains("stroke=\"rgb(255,0,0)\""));
    assert!(svg.contains("stroke-width=\"2\""));
    // Has fill color (blue)
    assert!(svg.contains("fill=\"rgb(0,0,255)\""));
}

#[test]
fn test_pdf_path_to_svg_no_stroke() {
    let mut content = PathContent::line(0.0, 0.0, 100.0, 100.0);
    content.stroke_color = None;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("stroke=\"none\""));
}

#[test]
fn test_pdf_path_to_svg_stroke_without_color() {
    // has_stroke() returns true when stroke_color is Some and width > 0
    // but we test the case where has_stroke is true but stroke_color is... well it
    // can't be None and have has_stroke true. Let's test stroke with default black.
    let mut content = PathContent::line(0.0, 0.0, 100.0, 100.0);
    content.stroke_color = Some(Color::black());
    content.stroke_width = 1.0;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("stroke=\"rgb(0,0,0)\""));
}

#[test]
fn test_pdf_path_to_svg_no_fill() {
    let mut content = PathContent::line(0.0, 0.0, 100.0, 100.0);
    content.fill_color = None;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("fill=\"none\""));
}

#[test]
fn test_pdf_path_to_svg_round_line_cap() {
    let mut content = create_test_path();
    content.line_cap = LineCap::Round;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("stroke-linecap=\"round\""));
}

#[test]
fn test_pdf_path_to_svg_square_line_cap() {
    let mut content = create_test_path();
    content.line_cap = LineCap::Square;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("stroke-linecap=\"square\""));
}

#[test]
fn test_pdf_path_to_svg_round_line_join() {
    let mut content = create_test_path();
    content.line_join = LineJoin::Round;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("stroke-linejoin=\"round\""));
}

#[test]
fn test_pdf_path_to_svg_bevel_line_join() {
    let mut content = create_test_path();
    content.line_join = LineJoin::Bevel;
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("stroke-linejoin=\"bevel\""));
}

#[test]
fn test_pdf_path_to_svg_document() {
    let content = PathContent::rect(10.0, 20.0, 50.0, 30.0);
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let doc = pdf_path.to_svg_document();
    assert!(doc.contains("<?xml version"));
    assert!(doc.contains("<svg"));
    assert!(doc.contains("viewBox="));
    assert!(doc.contains("</svg>"));
    assert!(doc.contains("<path"));
}

// =========================================================================
// PdfTable tests
// =========================================================================

#[test]
fn test_pdf_table_id_and_bbox() {
    let id = ElementId::new();
    let pdf_table = PdfTable {
        id,
        content: create_test_table(),
        path: ElementPath::new(),
    };
    assert_eq!(pdf_table.id(), id);
    let bbox = pdf_table.bbox();
    assert_eq!(bbox.x, 50.0);
}

#[test]
fn test_pdf_table_row_and_column_count() {
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    assert_eq!(pdf_table.row_count(), 3);
    assert_eq!(pdf_table.column_count(), 2);
}

#[test]
fn test_pdf_table_has_header() {
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    assert!(pdf_table.has_header());
}

#[test]
fn test_pdf_table_no_header() {
    let mut table = TableContent::default();
    table.add_row(TableRowContent::new(vec![TableCellContent::new("A")]));
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: table,
        path: ElementPath::new(),
    };
    assert!(!pdf_table.has_header());
}

#[test]
fn test_pdf_table_get_cell() {
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    let cell = pdf_table.get_cell(1, 0).unwrap();
    assert_eq!(cell.text, "Alpha");

    let cell = pdf_table.get_cell(2, 1).unwrap();
    assert_eq!(cell.text, "200");

    assert!(pdf_table.get_cell(10, 0).is_none());
}

#[test]
fn test_pdf_table_caption() {
    let mut table = create_test_table();
    table.caption = Some("Test Table".to_string());
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: table,
        path: ElementPath::new(),
    };
    assert_eq!(pdf_table.caption(), Some("Test Table"));
}

#[test]
fn test_pdf_table_caption_none() {
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    assert!(pdf_table.caption().is_none());
}

#[test]
fn test_pdf_table_set_cell_text() {
    let mut pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    assert!(pdf_table.set_cell_text(1, 0, "Modified"));
    assert_eq!(pdf_table.get_cell(1, 0).unwrap().text, "Modified");
}

#[test]
fn test_pdf_table_set_cell_text_out_of_bounds() {
    let mut pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    assert!(!pdf_table.set_cell_text(99, 0, "Nope"));
    assert!(!pdf_table.set_cell_text(0, 99, "Nope"));
}

#[test]
fn test_pdf_table_set_caption() {
    let mut pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    pdf_table.set_caption("New caption");
    assert_eq!(pdf_table.caption(), Some("New caption"));
}

#[test]
fn test_pdf_table_detection_confidence() {
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    };
    // default detection info has default confidence
    let _conf = pdf_table.detection_confidence();
}

#[test]
fn test_pdf_table_is_from_structure_tree() {
    let mut table = create_test_table();
    table.detection_info = TableDetectionInfo::from_structure_tree();
    let pdf_table = PdfTable {
        id: ElementId::new(),
        content: table,
        path: ElementPath::new(),
    };
    assert!(pdf_table.is_from_structure_tree());
    assert_eq!(pdf_table.detection_confidence(), 1.0);
}

// =========================================================================
// PdfStructure tests
// =========================================================================

#[test]
fn test_pdf_structure() {
    let id = ElementId::new();
    let structure = PdfStructure {
        id,
        content: StructureElement {
            structure_type: "H1".to_string(),
            bbox: Rect::new(10.0, 20.0, 300.0, 40.0),
            children: Vec::new(),
            reading_order: Some(0),
            alt_text: None,
            language: None,
        },
        path: ElementPath::new(),
    };
    assert_eq!(structure.id(), id);
    assert_eq!(structure.structure_type(), "H1");
    assert_eq!(structure.bbox().x, 10.0);
}

// =========================================================================
// PdfElement enum tests
// =========================================================================

#[test]
fn test_pdf_element_as_text() {
    let elem = PdfElement::Text(PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 0.0, 0.0),
        path: ElementPath::new(),
    });
    assert!(elem.as_text().is_some());
    assert!(elem.as_image().is_none());
    assert!(elem.as_path().is_none());
    assert!(elem.as_table().is_none());
    assert!(elem.as_structure().is_none());
}

#[test]
fn test_pdf_element_as_image() {
    let elem = PdfElement::Image(PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 100, 100),
        path: ElementPath::new(),
    });
    assert!(elem.as_image().is_some());
    assert!(elem.as_text().is_none());
}

#[test]
fn test_pdf_element_as_path() {
    let elem = PdfElement::Path(PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    });
    assert!(elem.as_path().is_some());
    assert!(elem.as_text().is_none());
}

#[test]
fn test_pdf_element_as_table() {
    let elem = PdfElement::Table(PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    });
    assert!(elem.as_table().is_some());
    assert!(elem.as_text().is_none());
}

#[test]
fn test_pdf_element_as_structure() {
    let elem = PdfElement::Structure(PdfStructure {
        id: ElementId::new(),
        content: StructureElement::default(),
        path: ElementPath::new(),
    });
    assert!(elem.as_structure().is_some());
    assert!(elem.as_text().is_none());
}

#[test]
fn test_pdf_element_is_type_checks() {
    let text_elem = PdfElement::Text(PdfText {
        id: ElementId::new(),
        content: create_test_text("X", 0.0, 0.0),
        path: ElementPath::new(),
    });
    assert!(text_elem.is_text());
    assert!(!text_elem.is_image());
    assert!(!text_elem.is_path());
    assert!(!text_elem.is_table());
    assert!(!text_elem.is_structure());

    let img_elem = PdfElement::Image(PdfImage {
        id: ElementId::new(),
        content: create_test_image(0.0, 0.0, 10, 10),
        path: ElementPath::new(),
    });
    assert!(img_elem.is_image());
    assert!(!img_elem.is_text());
}

#[test]
fn test_pdf_element_bbox() {
    let text_elem = PdfElement::Text(PdfText {
        id: ElementId::new(),
        content: create_test_text("Hello", 42.0, 99.0),
        path: ElementPath::new(),
    });
    assert_eq!(text_elem.bbox().x, 42.0);

    let img_elem = PdfElement::Image(PdfImage {
        id: ElementId::new(),
        content: create_test_image(10.0, 20.0, 100, 100),
        path: ElementPath::new(),
    });
    assert_eq!(img_elem.bbox().x, 10.0);

    let path_elem = PdfElement::Path(PdfPath {
        id: ElementId::new(),
        content: create_test_path(),
        path: ElementPath::new(),
    });
    assert!(path_elem.bbox().width > 0.0);

    let table_elem = PdfElement::Table(PdfTable {
        id: ElementId::new(),
        content: create_test_table(),
        path: ElementPath::new(),
    });
    assert_eq!(table_elem.bbox().x, 50.0);

    let struct_elem = PdfElement::Structure(PdfStructure {
        id: ElementId::new(),
        content: StructureElement {
            bbox: Rect::new(5.0, 5.0, 100.0, 100.0),
            ..Default::default()
        },
        path: ElementPath::new(),
    });
    assert_eq!(struct_elem.bbox().x, 5.0);
}

#[test]
fn test_pdf_element_id() {
    let id = ElementId::new();
    let elem = PdfElement::Text(PdfText {
        id,
        content: create_test_text("X", 0.0, 0.0),
        path: ElementPath::new(),
    });
    assert_eq!(elem.id(), id);
}

// =========================================================================
// PdfPage creation tests
// =========================================================================

#[test]
fn test_pdf_page_creation() {
    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: Vec::new(),
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    let page = PdfPage::from_structure(0, root, 612.0, 792.0);
    assert_eq!(page.page_index, 0);
    assert_eq!(page.width, 612.0);
    assert_eq!(page.height, 792.0);
}

#[test]
fn test_pdf_page_from_structure_with_annotations() {
    let root = StructureElement::default();
    let annot = AnnotationWrapper::from_read(create_read_annotation());
    let page = PdfPage::from_structure_with_annotations(1, root, 595.0, 842.0, vec![annot]);
    assert_eq!(page.page_index, 1);
    assert_eq!(page.annotation_count(), 1);
}

// =========================================================================
// PdfPage children / root tests
// =========================================================================

#[test]
fn test_children_returns_all_top_level_elements() {
    let page = create_test_page_with_texts();
    let children = page.children();
    assert_eq!(children.len(), 3);
}

#[test]
fn test_root_returns_structure_element() {
    let page = create_test_page_with_texts();
    let root = page.root();
    assert!(root.is_structure());
    if let PdfElement::Structure(s) = root {
        assert_eq!(s.structure_type(), "Document");
    }
}

#[test]
fn test_children_types_in_mixed_page() {
    let page = create_mixed_page();
    let children = page.children();
    assert_eq!(children.len(), 4);
    assert!(children[0].is_text());
    assert!(children[1].is_image());
    assert!(children[2].is_path());
    assert!(children[3].is_table());
}

// =========================================================================
// PdfPage find methods
// =========================================================================

#[test]
fn test_find_text_containing() {
    let page = create_test_page_with_texts();
    let results = page.find_text_containing("Hello");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text(), "Hello");
}

#[test]
fn test_find_text_containing_no_match() {
    let page = create_test_page_with_texts();
    let results = page.find_text_containing("nonexistent");
    assert!(results.is_empty());
}

#[test]
fn test_find_text_with_predicate() {
    let page = create_test_page_with_texts();
    let results = page.find_text(|t| t.text().len() == 3);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text(), "Foo");
}

#[test]
fn test_find_text_recursive_in_nested() {
    let page = create_nested_page();
    let results = page.find_text_containing("Nested text");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].text(), "Nested text");
}

#[test]
fn test_find_images() {
    let page = create_mixed_page();
    let images = page.find_images();
    assert_eq!(images.len(), 1);
}

#[test]
fn test_find_images_recursive() {
    let page = create_nested_page();
    let images = page.find_images();
    assert_eq!(images.len(), 1);
}

#[test]
fn test_find_images_in_region() {
    let page = create_mixed_page();
    // Region that overlaps the image at (10.0, 500.0, 200.0, 150.0)
    let region = Rect::new(0.0, 450.0, 300.0, 200.0);
    let images = page.find_images_in_region(region);
    assert_eq!(images.len(), 1);
}

#[test]
fn test_find_images_in_region_no_match() {
    let page = create_mixed_page();
    // Region far away from any image
    let region = Rect::new(900.0, 900.0, 10.0, 10.0);
    let images = page.find_images_in_region(region);
    assert!(images.is_empty());
}

#[test]
fn test_find_paths() {
    let page = create_mixed_page();
    let paths = page.find_paths();
    assert_eq!(paths.len(), 1);
}

#[test]
fn test_find_paths_empty() {
    let page = create_test_page_with_texts();
    let paths = page.find_paths();
    assert!(paths.is_empty());
}

#[test]
fn test_find_tables() {
    let page = create_mixed_page();
    let tables = page.find_tables();
    assert_eq!(tables.len(), 1);
}

#[test]
fn test_find_tables_empty() {
    let page = create_test_page_with_texts();
    let tables = page.find_tables();
    assert!(tables.is_empty());
}

#[test]
fn test_find_in_region() {
    let page = create_mixed_page();
    // Region that encompasses the text at (10, 700) and the image at (10, 500)
    let region = Rect::new(0.0, 450.0, 300.0, 300.0);
    let results = page.find_in_region(region);
    assert!(results.len() >= 2);
}

#[test]
fn test_find_in_region_empty() {
    let page = create_mixed_page();
    let region = Rect::new(999.0, 999.0, 1.0, 1.0);
    let results = page.find_in_region(region);
    assert!(results.is_empty());
}

// =========================================================================
// PdfPage element navigation
// =========================================================================

#[test]
fn test_get_element_index() {
    let page = create_test_page_with_texts();
    let children = page.children();

    let first_id = children[0].id();
    assert_eq!(page.get_element_index(first_id), Some(0));

    let second_id = children[1].id();
    assert_eq!(page.get_element_index(second_id), Some(1));
}

#[test]
fn test_get_element_index_unknown_id() {
    let page = create_test_page_with_texts();
    let unknown_id = ElementId::new();
    assert!(page.get_element_index(unknown_id).is_none());
}

#[test]
fn test_get_siblings() {
    let page = create_test_page_with_texts();
    let children = page.children();

    let second_id = children[1].id();
    let siblings = page.get_siblings(second_id);
    assert_eq!(siblings.len(), 2);
}

#[test]
fn test_get_siblings_unknown_id() {
    let page = create_test_page_with_texts();
    let siblings = page.get_siblings(ElementId::new());
    assert!(siblings.is_empty());
}

#[test]
fn test_get_next_sibling() {
    let page = create_test_page_with_texts();
    let children = page.children();

    let first_id = children[0].id();
    let next = page.get_next_sibling(first_id);
    assert!(next.is_some());

    let last_id = children[2].id();
    let next = page.get_next_sibling(last_id);
    assert!(next.is_none());
}

#[test]
fn test_get_next_sibling_unknown_id() {
    let page = create_test_page_with_texts();
    assert!(page.get_next_sibling(ElementId::new()).is_none());
}

#[test]
fn test_get_prev_sibling() {
    let page = create_test_page_with_texts();
    let children = page.children();

    let first_id = children[0].id();
    let prev = page.get_prev_sibling(first_id);
    assert!(prev.is_none());

    let last_id = children[2].id();
    let prev = page.get_prev_sibling(last_id);
    assert!(prev.is_some());
}

#[test]
fn test_get_prev_sibling_unknown_id() {
    let page = create_test_page_with_texts();
    assert!(page.get_prev_sibling(ElementId::new()).is_none());
}

#[test]
fn test_get_parent_at_root_level() {
    let page = create_test_page_with_texts();
    let children = page.children();

    let first_id = children[0].id();
    assert!(page.get_parent(first_id).is_none());
}

#[test]
fn test_get_parent_unknown_id() {
    let page = create_test_page_with_texts();
    assert!(page.get_parent(ElementId::new()).is_none());
}

#[test]
fn test_get_element_by_id() {
    let page = create_test_page_with_texts();
    let children = page.children();
    let first_id = children[0].id();
    let elem = page.get_element(first_id);
    assert!(elem.is_some());
    assert!(elem.unwrap().is_text());
}

#[test]
fn test_get_element_unknown_id() {
    let page = create_test_page_with_texts();
    assert!(page.get_element(ElementId::new()).is_none());
}

#[test]
fn test_get_children_of_non_structure() {
    let page = create_test_page_with_texts();
    let children = page.children();
    // Text elements are not structures, so get_children should return empty
    let text_id = children[0].id();
    let child_elems = page.get_children(text_id);
    assert!(child_elems.is_empty());
}

// =========================================================================
// PdfPage add / remove element tests
// =========================================================================

#[test]
fn test_add_text() {
    let mut page = create_test_page_with_texts();
    let initial_count = page.children().len();
    let id = page.add_text(create_test_text("New text", 10.0, 640.0));
    assert_eq!(page.children().len(), initial_count + 1);
    // The element should be retrievable
    let elem = page.get_element(id);
    assert!(elem.is_some());
}

#[test]
fn test_add_image() {
    let mut page = create_test_page_with_texts();
    let id = page.add_image(create_test_image(10.0, 500.0, 640, 480));
    let elem = page.get_element(id);
    assert!(elem.is_some());
    assert!(elem.unwrap().is_image());
}

#[test]
fn test_add_path() {
    let mut page = create_test_page_with_texts();
    let id = page.add_path(create_test_path());
    let elem = page.get_element(id);
    assert!(elem.is_some());
    assert!(elem.unwrap().is_path());
}

#[test]
fn test_add_table() {
    let mut page = create_test_page_with_texts();
    let id = page.add_table(create_test_table());
    let elem = page.get_element(id);
    assert!(elem.is_some());
    assert!(elem.unwrap().is_table());
}

#[test]
fn test_remove_element() {
    let mut page = create_test_page_with_texts();
    let children = page.children();
    assert_eq!(children.len(), 3);
    let first_id = children[0].id();
    let removed = page.remove_element(first_id);
    assert!(removed);
    assert_eq!(page.children().len(), 2);
}

#[test]
fn test_remove_element_unknown_id() {
    let mut page = create_test_page_with_texts();
    let removed = page.remove_element(ElementId::new());
    assert!(!removed);
    assert_eq!(page.children().len(), 3);
}

// =========================================================================
// PdfPage modify element tests
// =========================================================================

#[test]
fn test_modify_text() {
    let mut page = create_test_page_with_texts();
    let children = page.children();
    let first_id = children[0].id();
    page.modify_text(first_id, |t| {
        t.text = "Modified".to_string();
    })
    .unwrap();
    let results = page.find_text_containing("Modified");
    assert_eq!(results.len(), 1);
}

#[test]
fn test_modify_text_unknown_id() {
    let mut page = create_test_page_with_texts();
    // Should not panic, just no-op
    let result = page.modify_text(ElementId::new(), |t| {
        t.text = "Should not appear".to_string();
    });
    assert!(result.is_ok());
}

#[test]
fn test_set_text_by_id() {
    let mut page = create_test_page_with_texts();
    let children = page.children();
    let first_id = children[0].id();
    page.set_text(first_id, "Replaced").unwrap();
    let results = page.find_text_containing("Replaced");
    assert_eq!(results.len(), 1);
}

#[test]
fn test_set_image_alt_text() {
    let mut page = create_mixed_page();
    let images = page.find_images();
    assert_eq!(images.len(), 1);
    let img_id = images[0].id();
    page.set_image_alt_text(img_id, "Description").unwrap();
}

#[test]
fn test_set_image_alt_text_unknown_id() {
    let mut page = create_mixed_page();
    let result = page.set_image_alt_text(ElementId::new(), "Desc");
    assert!(result.is_ok());
}

// =========================================================================
// AnnotationId tests
// =========================================================================

#[test]
fn test_annotation_id_new() {
    let id1 = AnnotationId::new();
    let id2 = AnnotationId::new();
    assert_ne!(id1, id2);
}

#[test]
fn test_annotation_id_default() {
    let id1 = AnnotationId::default();
    let id2 = AnnotationId::default();
    assert_ne!(id1, id2);
}

#[test]
fn test_annotation_id_clone_eq() {
    let id = AnnotationId::new();
    let cloned = id;
    assert_eq!(id, cloned);
}

#[test]
fn test_annotation_id_hash() {
    let id = AnnotationId::new();
    let mut set = HashSet::new();
    set.insert(id);
    assert!(set.contains(&id));
}

// =========================================================================
// AnnotationWrapper tests
// =========================================================================

#[test]
fn test_annotation_wrapper_from_read() {
    let annot = create_read_annotation();
    let wrapper = AnnotationWrapper::from_read(annot);
    assert!(!wrapper.is_new());
    assert!(!wrapper.is_modified());
    assert!(wrapper.original().is_some());
    assert!(wrapper.writer_annotation().is_none());
}

#[test]
fn test_annotation_wrapper_from_write() {
    let link = LinkAnnotation::uri(Rect::new(100.0, 200.0, 50.0, 12.0), "https://example.com");
    let wrapper = AnnotationWrapper::from_write(link);
    assert!(wrapper.is_new());
    assert!(wrapper.is_modified());
    assert!(wrapper.original().is_none());
    assert!(wrapper.writer_annotation().is_some());
}

#[test]
fn test_annotation_wrapper_subtype_from_read() {
    let wrapper = AnnotationWrapper::from_read(create_read_annotation());
    assert_eq!(wrapper.subtype(), AnnotationSubtype::Text);
}

#[test]
fn test_annotation_wrapper_subtype_from_write_link() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 12.0), "https://example.com");
    let wrapper = AnnotationWrapper::from_write(link);
    assert_eq!(wrapper.subtype(), AnnotationSubtype::Link);
}

#[test]
fn test_annotation_wrapper_rect_from_write() {
    let link = LinkAnnotation::uri(Rect::new(100.0, 200.0, 50.0, 12.0), "https://example.com");
    let wrapper = AnnotationWrapper::from_write(link);
    let rect = wrapper.rect();
    assert_eq!(rect.x, 100.0);
    assert_eq!(rect.y, 200.0);
    assert_eq!(rect.width, 50.0);
}

#[test]
fn test_annotation_wrapper_rect_from_read() {
    let wrapper = AnnotationWrapper::from_read(create_read_annotation());
    let rect = wrapper.rect();
    assert_eq!(rect.x, 100.0);
    assert_eq!(rect.y, 200.0);
    // width = x2 - x1 = 300 - 100 = 200
    assert_eq!(rect.width, 200.0);
}

#[test]
fn test_annotation_wrapper_rect_from_read_no_rect() {
    let mut annot = create_read_annotation();
    annot.rect = None;
    let wrapper = AnnotationWrapper::from_read(annot);
    let rect = wrapper.rect();
    assert_eq!(rect.x, 0.0);
    assert_eq!(rect.width, 0.0);
}

#[test]
fn test_annotation_wrapper_rect_empty() {
    // Wrapper with neither original nor writer
    // This is an edge case; subtype returns Unknown, rect returns zero rect
    // We can't easily construct this, but we can verify the "neither" branch
    // by checking the no-writer, no-original case is handled for subtype.
    // Actually from_read or from_write always sets one.
    // Just test that the default rect path works via read with None rect.
    let mut annot = create_read_annotation();
    annot.rect = None;
    let wrapper = AnnotationWrapper::from_read(annot);
    assert_eq!(wrapper.rect().x, 0.0);
}

#[test]
fn test_annotation_wrapper_contents() {
    let wrapper = AnnotationWrapper::from_read(create_read_annotation());
    assert_eq!(wrapper.contents(), Some("A note"));
}

#[test]
fn test_annotation_wrapper_contents_none_from_write() {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 12.0), "https://example.com");
    let wrapper = AnnotationWrapper::from_write(link);
    assert!(wrapper.contents().is_none());
}

#[test]
fn test_annotation_wrapper_color() {
    let wrapper = AnnotationWrapper::from_read(create_read_annotation());
    let (r, g, b) = wrapper.color().unwrap();
    assert_eq!(r, 1.0);
    assert_eq!(g, 0.0);
    assert_eq!(b, 0.0);
}

#[test]
fn test_annotation_wrapper_color_none() {
    let mut annot = create_read_annotation();
    annot.color = None;
    let wrapper = AnnotationWrapper::from_read(annot);
    assert!(wrapper.color().is_none());
}

#[test]
fn test_annotation_wrapper_color_short_array() {
    let mut annot = create_read_annotation();
    annot.color = Some(vec![0.5]);
    let wrapper = AnnotationWrapper::from_read(annot);
    assert!(wrapper.color().is_none());
}

#[test]
fn test_annotation_wrapper_set_contents() {
    let mut wrapper = AnnotationWrapper::from_read(create_read_annotation());
    wrapper.set_contents("Updated note");
    assert!(wrapper.is_modified());
    assert_eq!(wrapper.contents(), Some("Updated note"));
}

#[test]
fn test_annotation_wrapper_set_rect() {
    let mut wrapper = AnnotationWrapper::from_read(create_read_annotation());
    wrapper.set_rect(Rect::new(10.0, 20.0, 30.0, 40.0));
    assert!(wrapper.is_modified());
    let rect = wrapper.rect();
    assert_eq!(rect.x, 10.0);
    assert_eq!(rect.y, 20.0);
}

#[test]
fn test_annotation_wrapper_set_color() {
    let mut wrapper = AnnotationWrapper::from_read(create_read_annotation());
    wrapper.set_color(0.0, 1.0, 0.0);
    assert!(wrapper.is_modified());
    let (r, g, b) = wrapper.color().unwrap();
    assert_eq!(r, 0.0);
    assert_eq!(g, 1.0);
    assert_eq!(b, 0.0);
}

#[test]
fn test_annotation_wrapper_raw_dict_none() {
    let wrapper = AnnotationWrapper::from_read(create_read_annotation());
    assert!(wrapper.raw_dict().is_none());
}

#[test]
fn test_annotation_wrapper_raw_dict_some() {
    let mut annot = create_read_annotation();
    let mut dict = std::collections::HashMap::new();
    dict.insert("Custom".to_string(), crate::object::Object::Name("value".to_string()));
    annot.raw_dict = Some(dict);
    let wrapper = AnnotationWrapper::from_read(annot);
    assert!(wrapper.raw_dict().is_some());
    assert!(wrapper.raw_dict().unwrap().contains_key("Custom"));
}

#[test]
fn test_annotation_wrapper_id() {
    let wrapper = AnnotationWrapper::from_read(create_read_annotation());
    let id = wrapper.id();
    // IDs are unique UUIDs
    let wrapper2 = AnnotationWrapper::from_read(create_read_annotation());
    assert_ne!(id, wrapper2.id());
}

// =========================================================================
// PdfPage annotation methods
// =========================================================================

#[test]
fn test_page_annotations_empty() {
    let page = create_test_page_with_texts();
    assert_eq!(page.annotations().len(), 0);
    assert_eq!(page.annotation_count(), 0);
    assert!(!page.has_annotations_modified());
}

#[test]
fn test_page_add_annotation() {
    let mut page = create_test_page_with_texts();
    let link = LinkAnnotation::uri(Rect::new(100.0, 200.0, 50.0, 12.0), "https://example.com");
    let id = page.add_annotation(link);
    assert_eq!(page.annotation_count(), 1);
    assert!(page.has_annotations_modified());
    let found = page.find_annotation(id);
    assert!(found.is_some());
}

#[test]
fn test_page_annotation_by_index() {
    let mut page = create_test_page_with_texts();
    let link = LinkAnnotation::uri(Rect::new(100.0, 200.0, 50.0, 12.0), "https://example.com");
    page.add_annotation(link);
    assert!(page.annotation(0).is_some());
    assert!(page.annotation(1).is_none());
}

#[test]
fn test_page_annotation_mut() {
    let mut page = create_test_page_with_texts();
    let annot = AnnotationWrapper::from_read(create_read_annotation());
    let root = page.root.clone();
    let mut page = PdfPage::from_structure_with_annotations(0, root, 612.0, 792.0, vec![annot]);
    let annot_mut = page.annotation_mut(0);
    assert!(annot_mut.is_some());
    assert!(page.has_annotations_modified());
}

#[test]
fn test_page_annotations_mut() {
    let annot = AnnotationWrapper::from_read(create_read_annotation());
    let root = StructureElement::default();
    let mut page = PdfPage::from_structure_with_annotations(0, root, 612.0, 792.0, vec![annot]);
    let annots = page.annotations_mut();
    assert_eq!(annots.len(), 1);
    assert!(page.has_annotations_modified());
}

#[test]
fn test_page_remove_annotation_by_index() {
    let mut page = create_test_page_with_texts();
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 12.0), "https://example.com");
    page.add_annotation(link);
    assert_eq!(page.annotation_count(), 1);
    let removed = page.remove_annotation(0);
    assert!(removed.is_some());
    assert_eq!(page.annotation_count(), 0);
}

#[test]
fn test_page_remove_annotation_out_of_bounds() {
    let mut page = create_test_page_with_texts();
    let removed = page.remove_annotation(99);
    assert!(removed.is_none());
}

#[test]
fn test_page_remove_annotation_by_id() {
    let mut page = create_test_page_with_texts();
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 12.0), "https://example.com");
    let id = page.add_annotation(link);
    let annot_id = page.find_annotation(id).unwrap().id();
    // The id returned from add_annotation is an AnnotationId
    let removed = page.remove_annotation_by_id(id);
    assert!(removed.is_some());
    assert_eq!(page.annotation_count(), 0);
}

#[test]
fn test_page_remove_annotation_by_id_not_found() {
    let mut page = create_test_page_with_texts();
    let removed = page.remove_annotation_by_id(AnnotationId::new());
    assert!(removed.is_none());
}

#[test]
fn test_page_find_annotation_mut() {
    let mut page = create_test_page_with_texts();
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 12.0), "https://example.com");
    let id = page.add_annotation(link);
    let found = page.find_annotation_mut(id);
    assert!(found.is_some());
}

#[test]
fn test_page_find_annotation_mut_not_found() {
    let mut page = create_test_page_with_texts();
    let found = page.find_annotation_mut(AnnotationId::new());
    assert!(found.is_none());
}

#[test]
fn test_page_find_annotations_in_region() {
    let annot = AnnotationWrapper::from_read(create_read_annotation());
    let root = StructureElement::default();
    let page = PdfPage::from_structure_with_annotations(0, root, 612.0, 792.0, vec![annot]);
    // Annotation rect is at (100, 200, 200, 200)
    let region = Rect::new(50.0, 150.0, 200.0, 200.0);
    let found = page.find_annotations_in_region(region);
    assert_eq!(found.len(), 1);
}

#[test]
fn test_page_find_annotations_in_region_no_overlap() {
    let annot = AnnotationWrapper::from_read(create_read_annotation());
    let root = StructureElement::default();
    let page = PdfPage::from_structure_with_annotations(0, root, 612.0, 792.0, vec![annot]);
    let region = Rect::new(900.0, 900.0, 10.0, 10.0);
    let found = page.find_annotations_in_region(region);
    assert!(found.is_empty());
}

#[test]
fn test_page_find_annotations_by_type() {
    let annot = AnnotationWrapper::from_read(create_read_annotation());
    let root = StructureElement::default();
    let page = PdfPage::from_structure_with_annotations(0, root, 612.0, 792.0, vec![annot]);
    let found = page.find_annotations_by_type(AnnotationSubtype::Text);
    assert_eq!(found.len(), 1);
    let not_found = page.find_annotations_by_type(AnnotationSubtype::Link);
    assert!(not_found.is_empty());
}

// =========================================================================
// PageEditor tests
// =========================================================================

#[test]
fn test_page_editor_find_text_containing() {
    let page = create_test_page_with_texts();
    let editor = PageEditor { page };
    let collection = editor.find_text_containing("Hello").unwrap();
    assert_eq!(collection.element_ids.len(), 1);
}

#[test]
fn test_page_editor_find_text_with_predicate() {
    let page = create_test_page_with_texts();
    let editor = PageEditor { page };
    let collection = editor.find_text(|t| t.text() == "World").unwrap();
    assert_eq!(collection.element_ids.len(), 1);
}

#[test]
fn test_page_editor_find_images() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let collection = editor.find_images().unwrap();
    assert_eq!(collection.element_ids.len(), 1);
}

#[test]
fn test_page_editor_find_paths() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let collection = editor.find_paths().unwrap();
    assert_eq!(collection.element_ids.len(), 1);
}

#[test]
fn test_page_editor_find_tables() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let collection = editor.find_tables().unwrap();
    assert_eq!(collection.element_ids.len(), 1);
}

#[test]
fn test_page_editor_done() {
    let page = create_test_page_with_texts();
    let editor = PageEditor { page };
    let returned_page = editor.done().unwrap();
    assert_eq!(returned_page.children().len(), 3);
}

// =========================================================================
// TextElementCollectionEditor tests
// =========================================================================

#[test]
fn test_text_collection_editor_for_each() {
    let page = create_test_page_with_texts();
    let editor = PageEditor { page };
    let result_page = editor
        .find_text_containing("Hello")
        .unwrap()
        .for_each(|text| {
            text.set_text("Greetings");
            Ok(())
        })
        .unwrap()
        .done()
        .unwrap();
    let results = result_page.find_text_containing("Greetings");
    assert_eq!(results.len(), 1);
}

#[test]
fn test_text_collection_editor_for_each_no_match() {
    let page = create_test_page_with_texts();
    let editor = PageEditor { page };
    let result_page = editor
        .find_text_containing("nonexistent")
        .unwrap()
        .for_each(|text| {
            text.set_text("Should not be called");
            Ok(())
        })
        .unwrap()
        .done()
        .unwrap();
    let results = result_page.find_text_containing("Should not be called");
    assert!(results.is_empty());
}

#[test]
fn test_text_collection_editor_done() {
    let page = create_test_page_with_texts();
    let editor = PageEditor { page };
    let collection = editor.find_text_containing("Hello").unwrap();
    let page = collection.done().unwrap();
    assert_eq!(page.children().len(), 3);
}

// =========================================================================
// ImageElementCollectionEditor tests
// =========================================================================

#[test]
fn test_image_collection_editor_for_each() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let result_page = editor
        .find_images()
        .unwrap()
        .for_each(|image| {
            image.set_alt_text("Edited alt text");
            Ok(())
        })
        .unwrap()
        .done()
        .unwrap();
    let images = result_page.find_images();
    assert_eq!(images.len(), 1);
}

#[test]
fn test_image_collection_editor_done() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let collection = editor.find_images().unwrap();
    let page = collection.done().unwrap();
    assert_eq!(page.children().len(), 4);
}

// =========================================================================
// PathElementCollectionEditor tests
// =========================================================================

#[test]
fn test_path_collection_editor_for_each() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let result_page = editor
        .find_paths()
        .unwrap()
        .for_each(|path| {
            path.set_stroke_width(10.0);
            Ok(())
        })
        .unwrap()
        .done()
        .unwrap();
    let paths = result_page.find_paths();
    assert_eq!(paths.len(), 1);
}

#[test]
fn test_path_collection_editor_done() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let collection = editor.find_paths().unwrap();
    let page = collection.done().unwrap();
    assert_eq!(page.children().len(), 4);
}

// =========================================================================
// TableElementCollectionEditor tests
// =========================================================================

#[test]
fn test_table_collection_editor_for_each() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let result_page = editor
        .find_tables()
        .unwrap()
        .for_each(|table| {
            table.set_caption("Edited caption");
            Ok(())
        })
        .unwrap()
        .done()
        .unwrap();
    let tables = result_page.find_tables();
    assert_eq!(tables.len(), 1);
}

#[test]
fn test_table_collection_editor_done() {
    let page = create_mixed_page();
    let editor = PageEditor { page };
    let collection = editor.find_tables().unwrap();
    let page = collection.done().unwrap();
    assert_eq!(page.children().len(), 4);
}

// =========================================================================
// PdfPage clone test
// =========================================================================

#[test]
fn test_pdf_page_clone() {
    let page = create_mixed_page();
    let cloned = page.clone();
    assert_eq!(cloned.page_index, page.page_index);
    assert_eq!(cloned.width, page.width);
    assert_eq!(cloned.height, page.height);
    assert_eq!(cloned.children().len(), page.children().len());
}

// =========================================================================
// Edge case / regression tests
// =========================================================================

#[test]
fn test_empty_page_find_methods() {
    let root = StructureElement::default();
    let page = PdfPage::from_structure(0, root, 612.0, 792.0);
    assert!(page.find_text_containing("anything").is_empty());
    assert!(page.find_images().is_empty());
    assert!(page.find_paths().is_empty());
    assert!(page.find_tables().is_empty());
    assert!(page.children().is_empty());
}

#[test]
fn test_add_and_remove_roundtrip() {
    let mut page = create_test_page_with_texts();
    let initial_len = page.children().len();
    let id = page.add_text(create_test_text("Temp", 0.0, 0.0));
    assert_eq!(page.children().len(), initial_len + 1);
    let removed = page.remove_element(id);
    assert!(removed);
    assert_eq!(page.children().len(), initial_len);
}

#[test]
fn test_multiple_find_text_matches() {
    let text1 = create_test_text("Hello World", 10.0, 700.0);
    let text2 = create_test_text("Hello Again", 10.0, 680.0);
    let text3 = create_test_text("Goodbye", 10.0, 660.0);

    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![
            ContentElement::Text(text1),
            ContentElement::Text(text2),
            ContentElement::Text(text3),
        ],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    let page = PdfPage::from_structure(0, root, 612.0, 792.0);
    let results = page.find_text_containing("Hello");
    assert_eq!(results.len(), 2);
}

#[test]
fn test_nested_page_find_all_texts() {
    let page = create_nested_page();
    let all_texts = page.find_text(|_| true);
    assert_eq!(all_texts.len(), 2); // "Top level" + "Nested text"
}

#[test]
fn test_pdf_path_to_svg_empty_operations() {
    let content = PathContent::new(Rect::new(0.0, 0.0, 0.0, 0.0));
    let pdf_path = PdfPath {
        id: ElementId::new(),
        content,
        path: ElementPath::new(),
    };
    let svg = pdf_path.to_svg();
    assert!(svg.contains("<path"));
    assert!(svg.contains("d=\"\""));
}

#[test]
fn test_set_element_at_path_replaces() {
    let mut page = create_test_page_with_texts();
    // Replace the first element with an image
    let path = ElementPath::new().with_child(0);
    let image = ContentElement::Image(create_test_image(0.0, 0.0, 100, 100));
    page.set_element_at_path(&path, image).unwrap();
    let children = page.children();
    assert!(children[0].is_image());
}

#[test]
fn test_find_paths_recursive() {
    // Path nested inside a structure
    let path_content = create_test_path();
    let inner = StructureElement {
        structure_type: "Figure".to_string(),
        bbox: Rect::new(0.0, 0.0, 200.0, 200.0),
        children: vec![ContentElement::Path(path_content)],
        reading_order: None,
        alt_text: None,
        language: None,
    };

    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![ContentElement::Structure(inner)],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    let page = PdfPage::from_structure(0, root, 612.0, 792.0);
    let paths = page.find_paths();
    assert_eq!(paths.len(), 1);
}

#[test]
fn test_find_tables_recursive() {
    // Table nested inside a structure
    let table = create_test_table();
    let inner = StructureElement {
        structure_type: "Div".to_string(),
        bbox: Rect::new(0.0, 0.0, 500.0, 300.0),
        children: vec![ContentElement::Table(table)],
        reading_order: None,
        alt_text: None,
        language: None,
    };

    let root = StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![ContentElement::Structure(inner)],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    };

    let page = PdfPage::from_structure(0, root, 612.0, 792.0);
    let tables = page.find_tables();
    assert_eq!(tables.len(), 1);
}

#[test]
fn test_find_in_region_recursive() {
    let page = create_nested_page();
    // Region encompassing the nested text at (20, 600, 100, 12)
    let region = Rect::new(0.0, 590.0, 200.0, 30.0);
    let results = page.find_in_region(region);
    assert!(results.iter().any(|e| e.is_text()));
}

/// A link this session adds, not read from the document.
fn added_link() -> AnnotationWrapper {
    let link = LinkAnnotation::uri(Rect::new(0.0, 0.0, 50.0, 12.0), "https://example.com");
    AnnotationWrapper::from_write(link)
}

#[test]
fn test_a_link_added_takes_no_contents() {
    let mut wrapper = added_link();
    wrapper.set_contents("test");
    assert!(wrapper.contents().is_none());
}

#[test]
fn test_an_added_annotation_takes_a_new_rectangle() {
    let mut wrapper = added_link();
    wrapper.set_rect(Rect::new(10.0, 20.0, 30.0, 40.0));
    assert_eq!(wrapper.rect(), Rect::new(10.0, 20.0, 30.0, 40.0));
}

#[test]
fn test_an_added_annotation_takes_a_new_colour() {
    let mut wrapper = added_link();
    wrapper.set_color(0.5, 0.5, 0.5);
    assert_eq!(wrapper.color(), Some((0.5, 0.5, 0.5)));
}

/// What a later edit read on the line of an earlier one, over its words: all of the
/// earlier one goes, or none, or the edit is refused.
#[test]
fn test_an_earlier_edit_is_taken_away_whole_or_not_at_all() {
    // `AAA BBB` in 12-point Helvetica: words of 24.012 at 0 and at 27.348.
    let staged = StagedElement {
        id: None,
        element: ContentElement::Text(create_test_text("AAA BBB", 20.0, 700.0)),
        matrix: None,
        copied_from: Vec::new(),
        regions_before: 0,
    };
    let read = |text: &str, x0: f32, x1: f32, y: f32| Erased {
        id: ElementId::new(),
        is_unsure: false,
        regions: vec![crate::redaction::RedactionRegion::from_rect(
            x0,
            y,
            x1,
            y + 12.0,
            None,
        )],
        text: text.to_string(),
    };
    let fonts = crate::writer::FontManager::new();
    for (erased, expected) in [
        (vec![read("AAA BBB", 20.0, 71.36, 700.0)], Taken::Whole),
        (
            vec![
                read("AAA", 20.0, 44.0, 700.0),
                read("BBBCCC", 47.35, 97.4, 700.0),
            ],
            Taken::Whole,
        ),
        (vec![read("BBBCCC", 47.35, 97.4, 700.0)], Taken::Part),
        (vec![read("AAA", 20.0, 44.0, 700.0)], Taken::Part),
        (vec![read("CCC", 71.36, 97.4, 700.0)], Taken::Nothing),
        (vec![read("AAA BBB", 20.0, 71.36, 686.0)], Taken::Nothing),
        (vec![read("AAA BBB", 20.0, 71.36, 714.0)], Taken::Nothing),
    ] {
        assert_eq!(staged.taken_by(&erased, &fonts), expected, "{erased:?}");
    }
}

/// An ID is the element's for as long as the page has it: an application that has found
/// several and removes one after the other removes each of them.
#[test]
fn test_an_element_keeps_its_id_when_others_are_removed() {
    let mut page = create_test_page_with_texts();
    let text = |text: &str| create_test_text(text, 0.0, 0.0);
    let ids: Vec<ElementId> = ["a", "b", "c", "d"]
        .iter()
        .map(|name| page.add_text(text(name)))
        .collect();
    let names = |page: &PdfPage| -> Vec<(ElementId, String)> {
        let found = page.find_text(|found| ["a", "b", "c", "d"].contains(&found.text()));
        found
            .iter()
            .map(|found| (found.id(), found.text().to_string()))
            .collect()
    };
    let expected = |left: &[usize]| -> Vec<(ElementId, String)> {
        left.iter()
            .map(|&i| (ids[i], ["a", "b", "c", "d"][i].to_string()))
            .collect()
    };
    assert_eq!(names(&page), expected(&[0, 1, 2, 3]));
    assert!(page.remove_element(ids[1]));
    assert_eq!(names(&page), expected(&[0, 2, 3]));
    assert!(!page.remove_element(ids[1]));
    assert!(page.remove_element(ids[3]));
    assert!(page.remove_element(ids[0]));
    assert_eq!(names(&page), expected(&[2]));
}

/// The ID of an element is looked up, not searched for among all of them.
#[test]
fn test_text_is_found_in_linear_time() {
    const ELEMENTS: usize = 60_000;
    let mut page = create_test_page_with_texts();
    for _ in 0..ELEMENTS {
        page.add_text(create_test_text("text", 0.0, 0.0));
    }
    let start = crate::test_clock::thread_cpu();
    let found = page.find_text(|_| true).len();
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    assert!(found >= ELEMENTS);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
