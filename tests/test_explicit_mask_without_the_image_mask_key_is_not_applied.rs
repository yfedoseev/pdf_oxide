//! An explicit `/Mask` stream that omits `/ImageMask true` is not an image
//! mask, and is not applied.
//!
//! ISO 32000-1:2008 Table 89 (`docs/spec/pdf.md`:14510) types an image's
//! `/Mask` stream as "an image XObject defining an image mask", and §8.9.6.2
//! makes `/ImageMask true` part of what an image mask is. A 1-bit
//! `/DeviceGray` image in that slot is malformed, and the two conforming
//! readers this crate measures against resolve it in opposite directions:
//! pdf.js drops the entry ("Ignoring /Mask in image without /ImageMask"),
//! poppler reads a `/Subtype /Image` stream there as a soft mask. The files
//! in the wild are split the same way — one producer writes the stencil
//! polarity (a 0 where the picture shows, an earlier report), another the grey polarity
//! (a 1 where it shows: a court seal whose mask is white inside the circle),
//! and either fixed reading blanks the other producer's picture. Not applying
//! the entry paints both, which is also what pdf.js does, so that is the rule.
//!
//! The half-and-half stencil below is the discriminator: a stencil reading
//! hides the half with the ones, a soft-mask reading hides the half with the
//! zeros, and only the rule above paints the whole picture.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// How the 1-bit stencil stream describes itself.
#[derive(Clone, Copy)]
enum Declared {
    /// `/ImageMask true`, as Table 89 asks.
    ImageMask,
    /// `/ColorSpace /DeviceGray /BitsPerComponent 1`, no `/ImageMask`.
    GreyImage,
}

/// How the 1-bit stream is filled.
#[derive(Clone, Copy)]
enum Fill {
    /// Every sample the given value: 0x00 paints everywhere as a stencil,
    /// 0xFF masks everything as one.
    Solid(u8),
    /// Ones in the top half, zeros in the bottom half.
    TopHalfOnes,
}

/// A 100x100 page drawing a 64x64 RGB gradient into an 80x80 box, masked by
/// a 64x64 1-bit stream. `None` draws the image with no `/Mask` at all.
fn masked_picture(mask: Option<(Declared, Fill)>) -> Vec<u8> {
    let (w, h) = (64usize, 64usize);
    let mut base = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            base.extend_from_slice(&[(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8]);
        }
    }
    let stencil: Vec<u8> = match mask.map(|(_, f)| f) {
        None => vec![0; (w / 8) * h],
        Some(Fill::Solid(v)) => vec![v; (w / 8) * h],
        Some(Fill::TopHalfOnes) => {
            let mut v = vec![0xFF; (w / 8) * (h / 2)];
            v.resize((w / 8) * h, 0x00);
            v
        },
    };

    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let last = 6usize;
    let mut off = vec![0usize; last + 1];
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
         /Resources << /XObject << /img 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(b"q 80 0 0 80 10 10 cm /img Do Q\n"));
    let mask_entry = if mask.is_some() { "/Mask 6 0 R " } else { "" };
    obj(
        &mut pdf,
        5,
        &format!(
            "/Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 8 \
             /ColorSpace /DeviceRGB {mask_entry}"
        ),
        Some(&base),
    );
    let declared = match mask {
        Some((Declared::ImageMask, _)) | None => "/ImageMask true",
        Some((Declared::GreyImage, _)) => "/ColorSpace /DeviceGray",
    };
    obj(
        &mut pdf,
        6,
        &format!(
            "/Type /XObject /Subtype /Image /Width {w} /Height {h} /BitsPerComponent 1 {declared}"
        ),
        Some(&stencil),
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

/// Fraction of pure-white pixels inside the drawn box, inset from its edges.
fn white_fraction(mask: Option<(Declared, Fill)>) -> f64 {
    let doc = PdfDocument::from_bytes(masked_picture(mask)).expect("synthetic parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgb8();
    let (w, h) = (px.width() as f64, px.height() as f64);
    let (x0, x1) = ((w * 0.15) as u32, (w * 0.85) as u32);
    let (y0, y1) = ((h * 0.15) as u32, (h * 0.85) as u32);
    let (mut white, mut n) = (0usize, 0usize);
    for y in y0..y1 {
        for x in x0..x1 {
            let p = px.get_pixel(x, y);
            n += 1;
            if p[0] == 255 && p[1] == 255 && p[2] == 255 {
                white += 1;
            }
        }
    }
    white as f64 / n as f64
}

#[test]
fn test_premise_the_picture_paints_with_no_mask() {
    let white = white_fraction(None);
    assert!(white < 0.01, "the gradient covers its box; white fraction {white:.3}");
}

#[test]
fn test_an_all_zero_grey_stream_leaves_the_picture_painted() {
    // An earlier report's file: a producer who meant the stencil polarity.
    let white = white_fraction(Some((Declared::GreyImage, Fill::Solid(0x00))));
    assert!(white < 0.01, "the picture paints; white fraction {white:.3}");
}

#[test]
fn test_an_all_one_grey_stream_leaves_the_picture_painted() {
    // The seal's file: a producer who meant the grey polarity. A stencil
    // reading of this stream blanked the page.
    let white = white_fraction(Some((Declared::GreyImage, Fill::Solid(0xFF))));
    assert!(white < 0.01, "the picture paints; white fraction {white:.3}");
}

#[test]
fn test_a_half_and_half_grey_stream_hides_neither_half() {
    // Neither polarity is chosen: the whole picture paints.
    let white = white_fraction(Some((Declared::GreyImage, Fill::TopHalfOnes)));
    assert!(white < 0.01, "no half of the picture is hidden; white fraction {white:.3}");
}

#[test]
fn test_a_conforming_image_mask_is_still_applied_as_a_stencil() {
    // The control: what Table 89 asks for keeps §8.9.6.2's meaning.
    let paint = white_fraction(Some((Declared::ImageMask, Fill::Solid(0x00))));
    let hide = white_fraction(Some((Declared::ImageMask, Fill::Solid(0xFF))));
    assert!(paint < 0.01, "conforming stencil of zeros paints; {paint:.3}");
    assert!(hide > 0.99, "conforming stencil of ones masks; {hide:.3}");
    let half = white_fraction(Some((Declared::ImageMask, Fill::TopHalfOnes)));
    assert!(
        (0.40..0.60).contains(&half),
        "conforming half-and-half stencil hides one half; {half:.3}"
    );
}
