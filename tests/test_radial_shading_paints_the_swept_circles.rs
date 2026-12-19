//! An unextended radial shading paints every circle between its two end
//! circles.
//!
//! ISO 32000-1:2008 §8.7.4.5.4: a type 3 shading paints the circles
//! interpolated for s in [0, 1] (and beyond with `/Extend`); without
//! `/Extend`, the painted area is the union of those circles. The renderer
//! clipped to the end circle minus the start disk, which is right only when
//! the start circle is inside the end circle: a shading whose circles shrink
//! painted nothing, and two equal circles side by side painted only one of
//! them.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(coords: &str) -> Vec<u8> {
    let content = "/Sh0 sh";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Shading << /Sh0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /ShadingType 3 /ColorSpace /DeviceGray /Coords [{coords}] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0.4] /N 1 >> >>"
        ),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// Whether each point (PDF coordinates, y up) is painted (darker than the
/// white page).
fn painted(coords: &str, points: &[(usize, usize)]) -> Vec<bool> {
    let doc = PdfDocument::from_bytes(page(coords)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    points
        .iter()
        .map(|&(x, y)| img.data[((h - 1 - y) * w + x) * 4] < 200)
        .collect()
}

#[test]
fn test_shrinking_circles_paint_the_start_disk() {
    // r0 = 40 shrinking to r1 = 0 at the same centre: a disk of radius 40.
    let p = painted("50 50 40 50 50 0", &[(50, 50), (80, 50), (50, 20), (95, 50)]);
    assert_eq!(p, vec![true, true, true, false], "{p:?}");
}

#[test]
fn test_equal_circles_side_by_side_paint_the_capsule() {
    // Radius 10 from x = 10 to x = 90 at y = 50: a capsule from 0 to 100.
    let p = painted("10 50 10 90 50 10", &[(10, 50), (50, 50), (90, 50), (50, 65)]);
    assert_eq!(p, vec![true, true, true, false], "{p:?}");
}

#[test]
fn test_growing_nested_circles_paint_the_ring_and_disk() {
    // The control: r0 = 0 growing to r1 = 40 at one centre is the disk too.
    let p = painted("50 50 0 50 50 40", &[(50, 50), (80, 50), (95, 50)]);
    assert_eq!(p, vec![true, true, false], "{p:?}");
}

/// The grey level at one point (PDF coordinates, y up).
fn grey_at(coords: &str, x: usize, y: usize) -> u8 {
    let doc = PdfDocument::from_bytes(page(coords)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    img.data[((h - 1 - y) * w + x) * 4]
}

#[test]
fn test_a_point_takes_the_largest_blend_circle_the_shading_paints() {
    // A start point at x = 5 outside an end circle of radius 30 at x = 60.
    // Two blend circles pass through the end circle's centre: s = 55/85 and
    // s = 2.2. Unextended, only the first is painted, so the centre is the
    // ramp at 0.647 of the way from black to 0.4 grey (66), not the end
    // colour the second root would pad to (102).
    let g = grey_at("5 50 0 60 50 30", 60, 50);
    assert!((58..=74).contains(&g), "expected grey 66, got {g}");
}
