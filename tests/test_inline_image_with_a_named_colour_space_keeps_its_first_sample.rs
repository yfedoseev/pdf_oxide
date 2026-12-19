//! An inline image whose colour space is a named resource keeps its first
//! sample byte when that byte is white space.
//!
//! The count-pinned start (`test_inline_image_data_starts_after_one_delimiter`)
//! needs the component count, and for `/CS /CS1` the parser alone cannot know
//! it — which, per an earlier report's govdocs1 measurement, is exactly the shape of the
//! affected pages (`/CS /CS1` 1-bit images, many inside Type 3 glyph
//! procedures). The renderer knows the page's `/Resources`, so it hands the
//! parser the named spaces' component counts for the parse.
//!
//! An 8 x 2 one-bit image under `/CS1 → /DeviceGray`, samples `20 FF`: row 0
//! has one white pixel and seven black, row 1 is white. With the first byte
//! eaten the decoder sees `FF`, pads, and the rows come out inverted — row 0
//! white, row 1 black.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    let mut content = b"q 160 0 0 40 20 20 cm BI /W 8 /H 2 /BPC 1 /CS /CS1 ID ".to_vec();
    content.extend_from_slice(&[0x20, 0xFF]);
    content.extend_from_slice(b" EI Q\n");
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 80] /Contents 4 0 R \
           /Resources << /ColorSpace << /CS1 /DeviceGray >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            content.as_slice(),
            b"\nendstream",
        ]
        .concat(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

/// Mean luminance of the image's rows: `(top row, bottom row)`, sampled at
/// the vertical centres of the two sample rows, across the image's width.
fn row_means(png: &[u8]) -> (f64, f64) {
    let img = image::load_from_memory(png).expect("png").to_luma8();
    let scale = img.width() as f32 / 200.0;
    // The image occupies PDF x 20..180, y 20..60; row 0 is the TOP row of the
    // image, PDF y 40..60, row 1 the bottom, PDF y 20..40.
    let sample = |pdf_y: f32| {
        let py = ((80.0 - pdf_y) * scale) as u32;
        let (mut sum, mut n) = (0f64, 0usize);
        for x in ((25.0 * scale) as u32)..((175.0 * scale) as u32) {
            sum += f64::from(img.get_pixel(x, py).0[0]);
            n += 1;
        }
        sum / n.max(1) as f64
    };
    (sample(50.0), sample(30.0))
}

#[test]
fn test_the_first_sample_of_a_named_colour_space_image_survives() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let (top, bottom) = row_means(&png);
    assert!(
        bottom > 200.0,
        "row 1 is 0xFF — all white — when the data starts at its first byte; got mean {bottom:.0}"
    );
    assert!(
        top < 100.0,
        "row 0 is 0x20 — one white pixel in eight — when the data starts at its first byte; \
         got mean {top:.0} (a white top row means the first byte was eaten and the rows shifted)"
    );
}
