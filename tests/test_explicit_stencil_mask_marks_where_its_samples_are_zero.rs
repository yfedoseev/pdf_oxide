//! An explicit `/Mask` stencil paints where its samples are 0, and `/Decode`
//! reverses that.
//!
//! ISO 32000-1:2008 §8.9.6.2 (`docs/spec/pdf.md`:14899):
//!
//! > The **Decode** entry determines how the source samples shall be
//! > interpreted. If the **Decode** array is [0 1] (the default for an image
//! > mask), a sample value of 0 shall mark the page with the current colour,
//! > and a 1 shall leave the previous contents unchanged. If the **Decode**
//! > array is [1 0], these meanings shall be reversed.
//!
//! and §8.9.6.3, which is what makes that apply to a base image's `/Mask`:
//!
//! > The image mask indicates which places on the page shall be painted and
//! > which shall be masked out (left unchanged). Unmasked areas shall be
//! > painted with the corresponding portions of the base image; masked areas
//! > shall not be.
//!
//! This file pins the polarity on its own, with a uniform stencil, so that it
//! cannot be confused with the separate question of how a stencil finer than
//! the composite grid is sampled (item 3). A uniform mask has the same
//! value everywhere, so no sampling rule can change what it means.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 52x52 page drawing a solid black 8x8 image into a 32x32 pt box.
///
/// `mask` is `None` for no `/Mask` at all, or `Some((fill_byte, decode))` for a
/// uniform 8x8 stencil.
fn masked_image(mask: Option<(u8, &str)>) -> Vec<u8> {
    let content = b"q 32 0 0 32 10 10 cm /img Do Q\n".to_vec();
    let base: Vec<u8> = vec![0u8; 8 * 8]; // 8x8 DeviceGray, all black
    let has_mask = mask.is_some();
    let (fill, decode) = mask.unwrap_or((0, ""));
    let mask_data: Vec<u8> = vec![fill; 8]; // 8 rows x 1 byte, 1 bpc, 8 wide

    let mut pdf: Vec<u8> = Vec::new();
    let last = 6usize;
    let mut off = vec![0usize; last + 1];
    let obj = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    let stream = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, dict: &str, data: &[u8]| {
        off[id] = pdf.len();
        pdf.extend_from_slice(
            format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", data.len()).as_bytes(),
        );
        pdf.extend_from_slice(data);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
    };

    pdf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut pdf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 52 52] /Contents 4 0 R \
         /Resources << /XObject << /img 5 0 R >> >> >>",
    );
    stream(&mut pdf, &mut off, 4, "", &content);
    let mask_entry = if has_mask { "/Mask 6 0 R " } else { "" };
    stream(
        &mut pdf,
        &mut off,
        5,
        &format!(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 8 \
             /ColorSpace /DeviceGray {mask_entry}"
        ),
        &base,
    );
    stream(
        &mut pdf,
        &mut off,
        6,
        &format!(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /BitsPerComponent 1 \
             /ImageMask true {decode}"
        ),
        &mask_data,
    );

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \r\n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

/// Mean grey inside the drawn box, inset so the blit's edge filtering does not
/// colour the statistic. 0 is solid black, 255 is untouched paper.
fn box_mean(mask: Option<(u8, &str)>) -> f64 {
    let doc = PdfDocument::from_bytes(masked_image(mask)).expect("synthetic parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgb8();
    // The image covers PDF x,y 10..42 of a 52 pt page, i.e. the middle
    // 10/52..42/52 of the raster. Derived from the RENDERED size because
    // `RenderOptions::default()` is 150 dpi, not 72 — reading point
    // coordinates as pixels samples the white margin and averages it in.
    let (w, h) = (px.width() as f64, px.height() as f64);
    let (x0, x1) = ((w * 13.0 / 52.0) as u32, (w * 39.0 / 52.0) as u32);
    let (y0, y1) = ((h * 13.0 / 52.0) as u32, (h * 39.0 / 52.0) as u32);
    let (mut sum, mut n) = (0f64, 0f64);
    for y in y0..y1 {
        for x in x0..x1 {
            sum += f64::from(px.get_pixel(x, y)[0]);
            n += 1.0;
        }
    }
    sum / n
}

// ---------------------------------------------------------------------------
// The premise. Everything below compares against this, so if the base image
// does not paint on its own the rest is measuring the wrong thing.
// ---------------------------------------------------------------------------

#[test]
fn test_base_image_paints_solid_with_no_mask_at_all() {
    let mean = box_mean(None);
    assert!(
        mean < 20.0,
        "a solid black image with no /Mask must paint solid; mean {mean:.1}"
    );
}

// ---------------------------------------------------------------------------
// The polarity, both directions.
// ---------------------------------------------------------------------------

#[test]
fn test_zero_stencil_marks_the_page() {
    // §8.9.6.2: with the default /Decode, "a sample value of 0 shall mark the
    // page with the current colour".
    let mean = box_mean(Some((0x00, "")));
    assert!(
        mean < 20.0,
        "an all-zero stencil marks the whole area, so the black image paints \
         solid; mean {mean:.1}"
    );
}

#[test]
fn test_one_stencil_leaves_the_page_unchanged() {
    // The same sentence's other half: "a 1 shall leave the previous contents
    // unchanged".
    let mean = box_mean(Some((0xFF, "")));
    assert!(
        mean > 235.0,
        "an all-one stencil masks everything out, so the paper shows through; \
         mean {mean:.1}"
    );
}

// ---------------------------------------------------------------------------
// The negative case: /Decode reverses both meanings, so each direction has to
// be asserted against its own opposite.
// ---------------------------------------------------------------------------

#[test]
fn test_decode_one_zero_reverses_a_one_stencil_into_a_mark() {
    let mean = box_mean(Some((0xFF, "/Decode [1 0] ")));
    assert!(
        mean < 20.0,
        "/Decode [1 0] reverses the meanings, so an all-one stencil now marks \
         the page; mean {mean:.1}"
    );
}

#[test]
fn test_decode_one_zero_reverses_a_zero_stencil_into_a_mask() {
    let mean = box_mean(Some((0x00, "/Decode [1 0] ")));
    assert!(
        mean > 235.0,
        "and an all-zero stencil under /Decode [1 0] masks everything out; \
         mean {mean:.1}"
    );
}
