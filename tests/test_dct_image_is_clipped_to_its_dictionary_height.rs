//! A `/DCTDecode` image is painted on the sample grid its dictionary
//! declares, whatever the JPEG header claims.
//!
//! ISO 32000-1:2008 §8.9.5: `/Width` and `/Height` give "the width [and
//! height] of the image, in samples", and the sample data is "a sequence
//! of rows" of that width, starting at the top of the image. A codestream
//! whose frame header disagrees with the dictionary does not change that
//! grid: rows beyond `/Height` are not part of the image, and rows the
//! codestream never delivers are not painted. A pdfium fixture carries a
//! 612 × 65535 progressive JPEG under `/Height 792`; the whole codestream
//! was squeezed into the image's unit square, and a page that pdfium and
//! poppler paint 2% grey came out 94% grey.
//!
//! The fixtures are built in code: a JPEG encoded here, in a one-image page
//! whose dictionary disagrees with the JPEG's frame header.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// An 8-wide greyscale JPEG of `rows` rows; the first `white_rows` are white,
/// the rest black.
fn jpeg(rows: u32, white_rows: u32) -> Vec<u8> {
    let img = image::GrayImage::from_fn(8, rows, |_, y| {
        image::Luma([if y < white_rows { 255 } else { 0 }])
    });
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 100)
        .encode_image(&img)
        .expect("encode");
    out
}

/// A 100 × 100 page painting one DCT image over its whole area, with the
/// dictionary claiming `height` rows.
fn page(jpeg: &[u8], height: u32) -> Vec<u8> {
    let content = b"q 100 0 0 100 0 0 cm /Im1 Do Q\n";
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
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /XObject << /Im1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        &format!(
            "/Type /XObject /Subtype /Image /Width 8 /Height {height} \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode"
        ),
        Some(jpeg),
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

/// Fraction of dark pixels in the top and bottom halves of the page.
fn ink_by_half(pdf: Vec<u8>) -> (f64, f64) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let png = render_page(&doc, 0, &RenderOptions::default())
        .expect("render")
        .data;
    let img = image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_luma8();
    let (w, h) = (img.width(), img.height());
    let dark = |y0: u32, y1: u32| {
        let n = (y1 - y0) * w;
        let d = (y0..y1)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| img.get_pixel(x, y)[0] < 128)
            .count();
        d as f64 / n as f64
    };
    (dark(0, h / 2), dark(h / 2, h))
}

#[test]
fn test_rows_beyond_the_dictionary_height_are_not_part_of_the_image() {
    // The JPEG has 8 rows, white then black; the dictionary says 4. Only
    // the four white rows are the image, so the page stays white.
    let (top, bottom) = ink_by_half(page(&jpeg(8, 4), 4));
    assert!(top < 0.02, "the image's four rows are white; top half got {top:.3}");
    assert!(
        bottom < 0.02,
        "the JPEG's extra rows are not painted; bottom half got {bottom:.3}"
    );
}

#[test]
fn test_rows_the_codestream_does_not_deliver_are_not_painted() {
    // The JPEG has 4 black rows; the dictionary says 8. The four delivered
    // rows fill the top half of the image's area; the rest is left alone.
    let (top, bottom) = ink_by_half(page(&jpeg(4, 0), 8));
    assert!(top > 0.9, "the four delivered rows are black; top half got {top:.3}");
    assert!(
        bottom < 0.02,
        "undelivered rows leave the page as it was; bottom half got {bottom:.3}"
    );
}
