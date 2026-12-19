//! `PdfWriter` writes Indexed and Lab images as colour space arrays built from
//! the data the image carries, and refuses an image that lacks it instead of
//! painting it in DeviceRGB.

use pdf_oxide::elements::{
    ColorSpace, ColourSpaceData, ContentElement, ImageContent, ImageFormat, IndexedPalette,
    LabParams,
};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

fn image(
    color_space: ColorSpace,
    data: Vec<u8>,
    colour_data: Option<ColourSpaceData>,
) -> ImageContent {
    let mut image =
        ImageContent::new(Rect::new(10.0, 10.0, 40.0, 40.0), ImageFormat::Raw, data, 2, 2);
    image.color_space = color_space;
    image.colour_data = colour_data;
    image
}

fn indexed() -> ImageContent {
    image(
        ColorSpace::Indexed,
        vec![0, 1, 2, 3],
        Some(ColourSpaceData::Indexed(IndexedPalette {
            base: ColorSpace::RGB,
            hival: 3,
            lookup: vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255],
        })),
    )
}

fn lab() -> ImageContent {
    image(
        ColorSpace::Lab,
        vec![10; 12],
        Some(ColourSpaceData::Lab(LabParams {
            white_point: [0.9505, 1.0, 1.089],
            black_point: None,
            range: None,
        })),
    )
}

fn write(images: Vec<ImageContent>) -> pdf_oxide::Result<Vec<u8>> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(200.0, 200.0);
        for image in images {
            page.add_element(&ContentElement::Image(image));
        }
    }
    writer.finish()
}

fn colour_spaces(bytes: Vec<u8>) -> Vec<Object> {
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

#[test]
fn test_indexed_image_is_written_with_base_hival_and_lookup() {
    let spaces = colour_spaces(write(vec![indexed()]).expect("write"));
    assert_eq!(spaces.len(), 1);
    let Object::Array(items) = &spaces[0] else {
        panic!("a bare name is not a colour space: {:?}", spaces[0]);
    };
    assert!(matches!(&items[0], Object::Name(n) if n == "Indexed"));
    assert!(matches!(&items[1], Object::Name(n) if n == "DeviceRGB"));
    assert_eq!(items[2].as_integer(), Some(3));
    assert_eq!(items[3].as_string().expect("lookup").len(), 12);
}

#[test]
fn test_lab_image_is_written_with_its_white_point() {
    let spaces = colour_spaces(write(vec![lab()]).expect("write"));
    let Object::Array(items) = &spaces[0] else {
        panic!("a bare name is not a colour space: {:?}", spaces[0]);
    };
    assert!(matches!(&items[0], Object::Name(n) if n == "Lab"));
    assert!(items[1]
        .as_dict()
        .expect("parameters")
        .contains_key("WhitePoint"));
}

#[test]
fn test_indexed_and_lab_images_without_their_data_fail_the_write() {
    assert!(write(vec![image(ColorSpace::Indexed, vec![0; 4], None)]).is_err());
    assert!(write(vec![image(ColorSpace::Lab, vec![0; 12], None)]).is_err());
}

#[test]
fn test_indexed_images_with_different_palettes_are_not_shared() {
    let mut other = indexed();
    if let Some(ColourSpaceData::Indexed(p)) = other.colour_data.as_mut() {
        p.lookup[0] = 200;
    }
    let spaces = colour_spaces(write(vec![indexed(), other]).expect("write"));
    assert_eq!(spaces.len(), 2, "same samples, different palette: two images");
}

fn image_dictionaries(bytes: Vec<u8>) -> Vec<std::collections::HashMap<String, Object>> {
    let doc = PdfDocument::from_bytes(bytes).expect("reload");
    let size = doc.trailer().as_dict().unwrap()["Size"]
        .as_integer()
        .unwrap() as u32;
    (1..size)
        .filter_map(|id| match doc.load_object(ObjectRef::new(id, 0)) {
            Ok(Object::Stream { dict, .. })
                if matches!(dict.get("Subtype"), Some(Object::Name(n)) if n == "Image") =>
            {
                Some(dict)
            },
            _ => None,
        })
        .collect()
}

/// Flate data with a PNG "none" filter byte before every row.
fn predictor_rows(rows: &[&[u8]]) -> Vec<u8> {
    use flate2::{write::ZlibEncoder, Compression};
    use std::io::Write;
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    for row in rows {
        encoder.write_all(&[0]).unwrap();
        encoder.write_all(row).unwrap();
    }
    encoder.finish().unwrap()
}

#[test]
fn test_indexed_flate_image_predictor_uses_one_colour_per_pixel() {
    let mut img = indexed();
    img.format = ImageFormat::Png;
    img.data = predictor_rows(&[&[0, 1], &[2, 3]]);
    let dicts = image_dictionaries(write(vec![img]).expect("write"));
    let parms = dicts[0]["DecodeParms"].as_dict().expect("parms");
    assert_eq!(parms["Colors"].as_integer(), Some(1), "an Indexed sample is one component");
    assert_eq!(parms["Columns"].as_integer(), Some(2));
}

#[test]
fn test_lab_flate_image_predictor_uses_three_colours_per_pixel() {
    let mut img = lab();
    img.format = ImageFormat::Png;
    img.data = predictor_rows(&[&[10; 6], &[10; 6]]);
    let dicts = image_dictionaries(write(vec![img]).expect("write"));
    let parms = dicts[0]["DecodeParms"].as_dict().expect("parms");
    assert_eq!(parms["Colors"].as_integer(), Some(3));
}

#[test]
fn test_indexed_and_lab_images_in_a_png_or_jpeg_container_are_refused() {
    let pixels = image::RgbImage::from_pixel(2, 2, image::Rgb([10, 20, 30]));
    let encode = |format| {
        let mut out = std::io::Cursor::new(Vec::new());
        pixels.write_to(&mut out, format).expect("encode");
        out.into_inner()
    };
    let png = encode(image::ImageFormat::Png);
    let jpeg = encode(image::ImageFormat::Jpeg);
    for (container, format) in [(png, ImageFormat::Png), (jpeg, ImageFormat::Jpeg)] {
        for mut img in [indexed(), lab()] {
            img.data = container.clone();
            img.format = format;
            assert!(write(vec![img]).is_err(), "decoded pixels are not palette indices");
        }
    }
}

#[test]
fn test_raw_indexed_and_lab_samples_may_begin_with_the_jpeg_marker_bytes() {
    // Indices 255 and 216 are ordinary samples, not a JPEG file.
    let mut img = image(
        ColorSpace::Indexed,
        vec![255, 216, 0, 1],
        Some(ColourSpaceData::Indexed(IndexedPalette {
            base: ColorSpace::RGB,
            hival: 255,
            lookup: vec![7; 256 * 3],
        })),
    );
    img.format = ImageFormat::Raw;
    let spaces = colour_spaces(write(vec![img]).expect("raw samples are not a container"));
    let Object::Array(items) = &spaces[0] else {
        panic!("not a colour space array: {:?}", spaces[0]);
    };
    assert!(matches!(&items[0], Object::Name(n) if n == "Indexed"));

    let mut lab_img = lab();
    lab_img.data = vec![255, 216, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let spaces = colour_spaces(write(vec![lab_img]).expect("raw Lab samples"));
    assert!(matches!(&spaces[0], Object::Array(items)
        if matches!(&items[0], Object::Name(n) if n == "Lab")));
}

#[test]
fn test_device_images_stay_named_device_spaces() {
    let spaces = colour_spaces(
        write(vec![
            image(ColorSpace::Gray, vec![0; 4], None),
            image(ColorSpace::RGB, vec![0; 12], None),
        ])
        .expect("write"),
    );
    assert!(spaces.contains(&Object::Name("DeviceGray".to_string())));
    assert!(spaces.contains(&Object::Name("DeviceRGB".to_string())));
}
