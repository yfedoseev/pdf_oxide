//! A tiling pattern set as the current colour tiles the area a stencil mask
//! paints, for `Do` of an image mask and for an inline image mask.
//!
//! ISO 32000-1:2008 §8.7.3.2 and §8.9.6.2: the nonstroking painting
//! operators, `Do` with an image mask among them, paint with the current
//! colour, which may be a pattern. The stencil was painted in a flat colour.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn build(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut v = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\nendstream");
    v
}

/// A 100 x 100 page. The stencil is 8 x 8 and paints its left four columns
/// (sample 0); it covers x 10..90, so it paints x 10..50. The pattern cell is
/// 4 x 4: left half red, right half blue.
fn page(content: &str, with_xobject: bool) -> Vec<u8> {
    let xobj = if with_xobject {
        "/XObject << /Im1 5 0 R >>"
    } else {
        ""
    };
    let cell = b"1 0 0 rg 0 0 2 4 re f 0 0 1 rg 2 0 2 4 re f";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << {xobj} /Pattern << /P1 6 0 R >> >> >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
        stream(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ImageMask true \
             /BitsPerComponent 1",
            &[0x0F; 8],
        ),
        stream(
            "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 4 4] \
             /XStep 4 /YStep 4 /Resources << >>",
            cell,
        ),
    ])
}

/// (red-ish, blue-ish, white-ish) pixel counts in the pixel box.
fn count(pdf: Vec<u8>, x0: usize, x1: usize, y0: usize, y1: usize) -> (usize, usize, usize) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let w = img.width as usize;
    let (mut r, mut b, mut wh) = (0, 0, 0);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            let p = (img.data[i], img.data[i + 1], img.data[i + 2]);
            if p.0 > 200 && p.1 < 60 && p.2 < 60 {
                r += 1;
            } else if p.2 > 200 && p.0 < 60 && p.1 < 60 {
                b += 1;
            } else if p.0 > 240 && p.1 > 240 && p.2 > 240 {
                wh += 1;
            }
        }
    }
    (r, b, wh)
}

#[test]
fn test_a_tiling_pattern_tiles_the_area_of_an_image_mask() {
    let pdf = page("/Pattern cs /P1 scn q 80 0 0 80 10 10 cm /Im1 Do Q", true);
    // Painted half: both cell colours, nothing flat.
    let (r, b, _) = count(pdf.clone(), 12, 48, 12, 88);
    assert!(r > 300 && b > 300, "expected red and blue tiles, got red {r} blue {b}");
    // Unpainted half of the stencil: the page.
    let (r, b, wh) = count(pdf, 55, 88, 12, 88);
    assert!(r == 0 && b == 0 && wh > 2000, "expected blank page, got {r} {b} {wh}");
}

#[test]
fn test_a_tiling_pattern_tiles_the_area_of_an_inline_image_mask() {
    let content = "/Pattern cs /P1 scn q 80 0 0 80 10 10 cm \
                   BI /W 8 /H 8 /IM true /BPC 1 ID \u{f}\u{f}\u{f}\u{f}\u{f}\u{f}\u{f}\u{f}\nEI Q";
    let pdf = page(content, false);
    let (r, b, _) = count(pdf.clone(), 12, 48, 12, 88);
    assert!(r > 300 && b > 300, "expected red and blue tiles, got red {r} blue {b}");
    let (r, b, _) = count(pdf, 55, 88, 12, 88);
    assert!(r == 0 && b == 0, "unpainted half must stay blank, got {r} {b}");
}
