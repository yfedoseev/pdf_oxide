//! The writer shares one image XObject between placements only when the
//! dictionary entries that give the sample bytes their meaning (size, colour
//! space, bit depth, soft mask) agree as well as the bytes themselves.

use pdf_oxide::elements::{ColorSpace, ContentElement, ImageContent, ImageFormat};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

fn grey(width: u32, height: u32, bytes: &[u8]) -> ContentElement {
    let mut image = ImageContent::new(
        Rect::new(10.0, 10.0, 40.0, 40.0),
        ImageFormat::Raw,
        bytes.to_vec(),
        width,
        height,
    );
    image.color_space = ColorSpace::Gray;
    ContentElement::Image(image)
}

fn rgb_with_alpha(alpha: Vec<u8>) -> ContentElement {
    let mut image = ImageContent::new(
        Rect::new(10.0, 10.0, 40.0, 40.0),
        ImageFormat::Raw,
        vec![9u8; 4 * 3],
        2,
        2,
    );
    image.soft_mask = Some(alpha);
    ContentElement::Image(image)
}

/// `(width, height, soft mask reference)` of every image XObject in the file.
fn images(elements: Vec<ContentElement>) -> Vec<(i64, i64, Option<ObjectRef>)> {
    let mut writer = PdfWriter::new();
    for element in &elements {
        writer.add_page(200.0, 200.0).add_element(element);
    }
    let doc = PdfDocument::from_bytes(writer.finish().expect("finish")).expect("parse");
    let size = doc.trailer().as_dict().unwrap()["Size"]
        .as_integer()
        .unwrap() as u32;
    let mut all = Vec::new();
    for id in 1..size {
        let Ok(Object::Stream { dict, .. }) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        if matches!(dict.get("Subtype"), Some(Object::Name(n)) if n == "Image") {
            all.push((
                id,
                dict["Width"].as_integer().unwrap(),
                dict["Height"].as_integer().unwrap(),
                dict.get("SMask").and_then(|o| o.as_reference()),
            ));
        }
    }
    // A soft mask is itself an image object; leave those out.
    let masks: Vec<u32> = all.iter().filter_map(|i| i.3.map(|r| r.id)).collect();
    let out: Vec<_> = all
        .into_iter()
        .filter(|i| !masks.contains(&i.0))
        .map(|i| (i.1, i.2, i.3))
        .collect();
    out
}

#[test]
fn test_same_bytes_at_different_sizes_stay_separate_images() {
    let found = images(vec![
        grey(4, 2, &[0, 1, 2, 3, 4, 5, 6, 7]),
        grey(2, 4, &[0, 1, 2, 3, 4, 5, 6, 7]),
    ]);
    let mut sizes: Vec<(i64, i64)> = found.iter().map(|i| (i.0, i.1)).collect();
    sizes.sort();
    assert_eq!(sizes, vec![(2, 4), (4, 2)]);
}

#[test]
fn test_same_colour_bytes_with_different_alpha_get_separate_masks() {
    let found = images(vec![
        rgb_with_alpha(vec![255, 255, 255, 255]),
        rgb_with_alpha(vec![0, 255, 0, 255]),
    ]);
    let masks: Vec<_> = found.iter().filter_map(|i| i.2).collect();
    assert_eq!(masks.len(), 2, "{found:?}");
    assert_ne!(masks[0], masks[1]);
}

#[test]
fn test_identical_images_still_share_one_object() {
    let found = images(vec![
        grey(4, 2, &[0, 1, 2, 3, 4, 5, 6, 7]),
        grey(4, 2, &[0, 1, 2, 3, 4, 5, 6, 7]),
    ]);
    assert_eq!(found.len(), 1, "{found:?}");
}
