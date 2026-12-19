//! An image whose `/ColorSpace` is a one-element array naming a device
//! family, `[/DeviceRGB]`, is an image in that family.
//!
//! ISO 32000-1:2008 §8.6.3 lets a colour space be given by name or by an
//! array whose first element names the family; a family with no parameters
//! may be written either way, as `[/Pattern]` routinely is. The image reader
//! knew the array form only for the parameterised families, so an image
//! written `[/DeviceRGB]` was refused as an unsupported colour space: it was
//! missing from `extract_images` and the page rendered blank, with no error.
//!
//! The fixture is an 8 x 8 image in four quadrants (red, green / blue, black)
//! painted over the whole 100 x 100 page, once per family and per form.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const SIZE: usize = 8;

/// Quadrant colours in RGB, top row first: red, green / blue, black.
const QUADRANTS: [(u8, u8, u8); 4] = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)];

/// The samples of the image in `components` per pixel (1 grey, 3 RGB, 4 CMYK).
fn samples(components: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (r, g, b) = QUADRANTS[usize::from(y >= SIZE / 2) * 2 + usize::from(x >= SIZE / 2)];
            match components {
                1 => out.push(((u16::from(r) + u16::from(g) + u16::from(b)) / 3) as u8),
                3 => out.extend([r, g, b]),
                _ => out.extend([255 - r, 255 - g, 255 - b, 0]),
            }
        }
    }
    out
}

/// A one-page PDF painting the image with `/ColorSpace colour_space`.
fn page(colour_space: &str, components: usize) -> Vec<u8> {
    let pixels = samples(components);
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut object = |pdf: &mut Vec<u8>, head: String, data: Option<&[u8]>| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{head}", offsets.len()).as_bytes());
        if let Some(data) = data {
            pdf.extend_from_slice(b"\nstream\n");
            pdf.extend_from_slice(data);
            pdf.extend_from_slice(b"\nendstream");
        }
        pdf.extend_from_slice(b"\nendobj\n");
    };
    object(&mut pdf, "<< /Type /Catalog /Pages 2 0 R >>".into(), None);
    object(&mut pdf, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(), None);
    object(
        &mut pdf,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
            .into(),
        None,
    );
    object(
        &mut pdf,
        format!(
            "<< /Type /XObject /Subtype /Image /Width {SIZE} /Height {SIZE} \
             /BitsPerComponent 8 /ColorSpace {colour_space} /Length {} >>",
            pixels.len()
        ),
        Some(&pixels),
    );
    object(&mut pdf, format!("<< /Length {} >>", content.len()), Some(content));
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The RGB of the rendered page at (x, y), top-left origin, at 72 dpi.
fn rendered(pdf: Vec<u8>) -> impl Fn(usize, usize) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("render");
    let w = img.width as usize;
    move |x, y| {
        let i = (y * w + x) * 4;
        (img.data[i], img.data[i + 1], img.data[i + 2])
    }
}

#[test]
fn test_a_one_element_device_rgb_array_image_renders_like_the_name() {
    let array = rendered(page("[/DeviceRGB]", 3));
    let name = rendered(page("/DeviceRGB", 3));
    // Quadrant centres: red top-left, green top-right, blue bottom-left.
    assert_eq!(name(25, 25), (255, 0, 0), "the name form paints the fixture");
    for (x, y) in [(25, 25), (75, 25), (25, 75), (75, 75)] {
        assert_eq!(array(x, y), name(x, y), "pixel ({x}, {y})");
    }
}

#[test]
fn test_one_element_device_gray_and_cmyk_array_images_render_like_their_names() {
    for (array_form, name_form, components) in [
        ("[/DeviceGray]", "/DeviceGray", 1),
        ("[/DeviceCMYK]", "/DeviceCMYK", 4),
    ] {
        let array = rendered(page(array_form, components));
        let name = rendered(page(name_form, components));
        assert_ne!(name(75, 75), (255, 255, 255), "{name_form} paints the fixture");
        for (x, y) in [(25, 25), (75, 25), (25, 75), (75, 75)] {
            assert_eq!(array(x, y), name(x, y), "{array_form} pixel ({x}, {y})");
        }
    }
}

#[test]
fn test_a_one_element_device_rgb_array_image_is_extracted() {
    let doc = PdfDocument::from_bytes(page("[/DeviceRGB]", 3)).expect("open");
    let images = doc.extract_images(0).expect("extract");
    assert_eq!(images.len(), 1, "the image is on the page");
    assert_eq!(images[0].width(), SIZE as u32);
}
