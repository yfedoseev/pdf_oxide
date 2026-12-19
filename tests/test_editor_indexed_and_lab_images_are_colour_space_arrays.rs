//! Indexed and Lab are colour space families that only exist as arrays; the
//! editor must write them as such, and refuse an image that lacks the data
//! to build the array instead of writing a bare family name.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{
    ColorSpace, ColourSpaceData, ContentElement, ImageContent, ImageFormat, IndexedPalette,
    LabParams, StructureElement,
};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

fn one_page_pdf() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    writer
        .add_page(200.0, 200.0)
        .add_text("x", 10.0, 10.0, "Helvetica", 12.0);
    writer.finish().expect("finish")
}

fn page_content(images: Vec<ImageContent>) -> StructureElement {
    StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 200.0, 200.0),
        children: images.into_iter().map(ContentElement::Image).collect(),
        reading_order: None,
        alt_text: None,
        language: None,
    }
}

fn image(color_space: ColorSpace, data: Vec<u8>) -> ImageContent {
    let mut image =
        ImageContent::new(Rect::new(10.0, 10.0, 40.0, 40.0), ImageFormat::Raw, data, 2, 2);
    image.color_space = color_space;
    image
}

fn indexed_image() -> ImageContent {
    let mut img = image(ColorSpace::Indexed, vec![0, 1, 2, 3]);
    img.colour_data = Some(ColourSpaceData::Indexed(IndexedPalette {
        base: ColorSpace::RGB,
        hival: 3,
        lookup: vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
    }));
    img
}

fn lab_image() -> ImageContent {
    let mut img = image(ColorSpace::Lab, vec![10u8; 12]);
    img.colour_data = Some(ColourSpaceData::Lab(LabParams {
        white_point: [0.9505, 1.0, 1.089],
        black_point: None,
        range: None,
    }));
    img
}

/// The `/ColorSpace` of every image XObject in the saved file.
fn image_colour_spaces(bytes: Vec<u8>) -> Vec<Object> {
    let doc = PdfDocument::from_bytes(bytes).expect("reload");
    let size = doc.trailer().as_dict().unwrap()["Size"]
        .as_integer()
        .unwrap() as u32;
    let mut out = Vec::new();
    for id in 1..size {
        let Ok(Object::Stream { dict, .. }) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        if matches!(dict.get("Subtype"), Some(Object::Name(n)) if n == "Image") {
            out.push(dict["ColorSpace"].clone());
        }
    }
    out
}

fn save(images: Vec<ImageContent>) -> pdf_oxide::Result<Vec<u8>> {
    let mut editor = DocumentEditor::from_bytes(one_page_pdf()).expect("open");
    editor
        .set_page_content(0, page_content(images))
        .expect("set content");
    editor.save_to_bytes()
}

#[test]
fn test_indexed_image_is_written_with_base_hival_and_lookup() {
    let spaces = image_colour_spaces(save(vec![indexed_image()]).expect("save"));
    assert_eq!(spaces.len(), 1);
    let Object::Array(items) = &spaces[0] else {
        panic!("a bare name is not a colour space: {:?}", spaces[0]);
    };
    assert!(matches!(&items[0], Object::Name(n) if n == "Indexed"));
    assert!(matches!(&items[1], Object::Name(n) if n == "DeviceRGB"));
    assert_eq!(items[2].as_integer(), Some(3));
    assert_eq!(items[3].as_string().expect("lookup string").len(), 12);
}

#[test]
fn test_lab_image_is_written_with_its_white_point() {
    let spaces = image_colour_spaces(save(vec![lab_image()]).expect("save"));
    let Object::Array(items) = &spaces[0] else {
        panic!("a bare name is not a colour space: {:?}", spaces[0]);
    };
    assert!(matches!(&items[0], Object::Name(n) if n == "Lab"));
    let dict = items[1].as_dict().expect("Lab parameter dictionary");
    let Object::Array(white) = &dict["WhitePoint"] else {
        panic!("WhitePoint")
    };
    assert_eq!(white.len(), 3);
}

#[test]
fn test_indexed_or_lab_image_without_its_data_fails_the_save() {
    assert!(save(vec![image(ColorSpace::Indexed, vec![0, 1, 2, 3])]).is_err());
    assert!(save(vec![image(ColorSpace::Lab, vec![0; 12])]).is_err());
    // A palette with fewer entries than hival + 1 is also unusable.
    let mut short = indexed_image();
    if let Some(ColourSpaceData::Indexed(p)) = short.colour_data.as_mut() {
        p.lookup.truncate(6);
    }
    assert!(save(vec![short]).is_err());
}

#[test]
fn test_device_colour_spaces_stay_names() {
    let spaces = image_colour_spaces(
        save(vec![
            image(ColorSpace::Gray, vec![0; 4]),
            image(ColorSpace::RGB, vec![0; 12]),
            image(ColorSpace::CMYK, vec![0; 16]),
        ])
        .expect("save"),
    );
    let names: Vec<String> = spaces
        .iter()
        .map(|c| match c {
            Object::Name(n) => n.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(names.len(), 3);
    for expected in ["DeviceGray", "DeviceRGB", "DeviceCMYK"] {
        assert!(names.iter().any(|n| n == expected), "{names:?}");
    }
}

fn lab_image_with_range(range: [f32; 4]) -> ImageContent {
    let mut img = lab_image();
    if let Some(ColourSpaceData::Lab(p)) = img.colour_data.as_mut() {
        p.range = Some(range);
    }
    img
}

#[test]
fn test_lab_image_with_an_inverted_or_non_finite_range_fails_the_save() {
    for range in [
        [127.0, -128.0, -128.0, 127.0],
        [-128.0, 127.0, 127.0, -128.0],
        [-128.0, f32::NAN, -128.0, 127.0],
        [-128.0, 127.0, f32::NEG_INFINITY, 127.0],
    ] {
        assert!(save(vec![lab_image_with_range(range)]).is_err(), "{range:?}");
    }
}

#[test]
fn test_lab_image_with_a_valid_range_is_written_with_it() {
    let spaces = image_colour_spaces(
        save(vec![lab_image_with_range([-100.0, 100.0, -50.0, 50.0])]).expect("save"),
    );
    let Object::Array(items) = &spaces[0] else {
        panic!("{:?}", spaces[0]);
    };
    let range = items[1].as_dict().unwrap()["Range"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(range, 4);
}
