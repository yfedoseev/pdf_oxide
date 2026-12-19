//! An image in the `/Lab` colour space is painted through the Lab → sRGB
//! conversion, not with its samples read as RGB.
//!
//! ISO 32000-1:2008 §8.6.5.4 defines the Lab space; Table 90 gives an image
//! in it the default `/Decode [0 100 amin amax bmin bmax]`, so a sample byte
//! is L* on 0–100 and a*, b* across the space's `/Range`. A three-component
//! image's bytes were handed to the canvas as R, G, B whatever the colour
//! space, so a Lab photograph in pdfium's corpus rendered green and pink
//! where pdfium and poppler render it blue.
//!
//! The fixtures are built in code: a 3 × 1 raw Lab image of white, mid grey
//! and a saturated a* (magenta-red) sample, scaled to fill the page, and an
//! 8 × 8 Lab JPEG of the last colour.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const LAB: &str = "[/Lab << /WhitePoint [0.9505 1 1.089] /Range [-128 127 -128 127] >>]";

fn page(width: u32, height: u32, filter: &str, data: &[u8]) -> Vec<u8> {
    let content = b"q 300 0 0 100 0 0 cm /Im1 Do Q\n";
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut off = [0usize; 6];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R \
         /Resources << /XObject << /Im1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        &format!(
            "/Type /XObject /Subtype /Image /Width {width} /Height {height} \
             /ColorSpace {LAB} /BitsPerComponent 8 {filter}"
        ),
        Some(data),
    );
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..=5 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn render(pdf: Vec<u8>) -> image::RgbImage {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8()
}

#[test]
fn test_raw_lab_samples_become_the_colours_they_name() {
    // L* 100, a* 0, b* 0 is white; L* 50 neutral is mid grey; L* 50 with a*
    // at the top of the range is a saturated magenta-red.
    let img = render(page(3, 1, "", &[255, 128, 128, 128, 128, 128, 128, 255, 128]));
    let white = img.get_pixel(50, 50);
    assert!(white.0.iter().all(|&c| c > 248), "L* 100 is white: {white:?}");
    let grey = img.get_pixel(150, 50);
    assert!(
        (110..=130).contains(&grey[0])
            && grey[0].abs_diff(grey[1]) < 4
            && grey[1].abs_diff(grey[2]) < 4,
        "L* 50 neutral is mid grey: {grey:?}"
    );
    let red = img.get_pixel(250, 50);
    assert!(red[0] > 180 && red[1] < 60, "a* +127 is a saturated red: {red:?}");
}

#[test]
fn test_lab_jpeg_samples_are_converted_too() {
    let img8 = image::RgbImage::from_pixel(8, 8, image::Rgb([128, 255, 128]));
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100)
        .encode_image(&img8)
        .expect("encode");
    let img = render(page(8, 8, "/Filter /DCTDecode", &jpeg));
    let p = img.get_pixel(150, 50);
    assert!(p[0] > 180 && p[1] < 60, "the Lab JPEG's a* +127 is a saturated red: {p:?}");
}
