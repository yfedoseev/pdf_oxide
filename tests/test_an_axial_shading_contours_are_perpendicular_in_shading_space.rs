//! An axial shading's colour depends on the point's projection onto the axis in
//! the shading's own space, and `/Extend` ends the field in that space too.
//!
//! ISO 32000-1:2008 §8.7.4.5.3: t' is computed from (x, y) in the shading's
//! target coordinate space. A matrix with an uneven scale or a shear only maps
//! that field to the page; it must not change which points share a colour.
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

/// A 200 x 100 page, red to blue along `coords`, extension off, painted by
/// `content`. `pattern_matrix` makes a type 2 pattern; otherwise `sh` is used.
fn page(content: &str, coords: &str, pattern_matrix: Option<&str>) -> Vec<u8> {
    let shading = format!(
        "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords {coords} /Extend [false false] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >>"
    );
    let pattern = match pattern_matrix {
        Some(m) => format!("<< /PatternType 2 /Shading 5 0 R /Matrix {m} >>"),
        None => "<< >>".to_string(),
    };
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
          /Resources << /Shading << /Sh0 5 0 R >> /Pattern << /P1 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        shading.into_bytes(),
        pattern.into_bytes(),
    ])
}

/// Pixel at PDF coordinates (x, y), bottom-left origin.
fn at(pdf: &[u8], x: usize, y: usize) -> (i32, i32, i32) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    (img.data[i] as i32, img.data[i + 1] as i32, img.data[i + 2] as i32)
}

fn near(a: (i32, i32, i32), b: (i32, i32, i32)) -> bool {
    (a.0 - b.0).abs() <= 14 && (a.1 - b.1).abs() <= 14 && (a.2 - b.2).abs() <= 14
}

#[test]
fn test_a_pattern_matrix_with_an_uneven_scale_keeps_contours_in_pattern_space() {
    let pdf = page("/Pattern cs /P1 scn 0 0 200 100 re f", "[0 0 1 1]", Some("[200 0 0 40 0 0]"));
    // Pattern (0.25, 0.75) and (0.75, 0.25) both have t' = 0.5.
    let a = at(&pdf, 50, 30);
    let b = at(&pdf, 150, 10);
    assert!(near(a, (128, 0, 128)), "t' 0.5 at the first point, got {a:?}");
    assert!(near(b, (128, 0, 128)), "t' 0.5 at the second point, got {b:?}");
}

#[test]
fn test_a_pattern_matrix_with_an_uneven_scale_ends_the_field_in_pattern_space() {
    let pdf = page("/Pattern cs /P1 scn 0 0 200 100 re f", "[0 0 1 1]", Some("[200 0 0 40 0 0]"));
    // Pattern (0.9, 1.5) has t' = 1.2: past the unextended end, so the page.
    let p = at(&pdf, 180, 60);
    assert!(near(p, (255, 255, 255)), "past the end must be unpainted, got {p:?}");
    // Pattern (0.9, 0.9) has t' = 0.9: painted.
    let q = at(&pdf, 180, 36);
    assert!(q.2 > 200 && q.0 < 60, "t' 0.9 must be almost blue, got {q:?}");
}

#[test]
fn test_sh_under_an_uneven_scale_keeps_contours_in_user_space() {
    let pdf = page("3 0 0 1 0 0 cm /Sh0 sh", "[0 0 60 60]", None);
    // User (30, 30) and (45, 15) both have t' = 0.5; they land at x 90 and 135.
    let a = at(&pdf, 90, 30);
    let b = at(&pdf, 135, 15);
    assert!(near(a, (128, 0, 128)), "first point, got {a:?}");
    assert!(near(b, (128, 0, 128)), "second point, got {b:?}");
    // User (55, 75) has t' = 130/120: past the end.
    let c = at(&pdf, 165, 75);
    assert!(near(c, (255, 255, 255)), "past the end must be unpainted, got {c:?}");
}

#[test]
fn test_a_pattern_matrix_too_small_to_invert_paints_nothing() {
    // A scale of 1e-30 has no usable inverse: the slab that ends the unextended
    // field cannot be built, so nothing is painted rather than the whole page.
    let tiny = "[0.000000000000000000000000000001 0 0 0.000000000000000000000000000001 0 0]";
    let pdf = page("/Pattern cs /P1 scn 0 0 200 100 re f", "[0 0 1 1]", Some(tiny));
    for (x, y) in [(10, 10), (100, 50), (190, 90)] {
        let p = at(&pdf, x, y);
        assert!(near(p, (255, 255, 255)), "({x}, {y}) must stay unpainted, got {p:?}");
    }
}
