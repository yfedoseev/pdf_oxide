//! Text and shadings painted under a non-separable blend mode blend as
//! Table 137 sets out.
//!
//! ISO 32000-1:2008 §11.3.5.3, Table 137: Hue is
//! `SetLum(SetSat(Cs, Sat(Cb)), Lum(Cb))`. Over a red backdrop a blue source
//! keeps its full saturation and takes red's luminosity, 0.30, which clips to
//! about (0.21, 0.21, 1). §11.6.3: a recognised /BM name shall be used. Text
//! and shadings fell back to Normal and painted plain blue.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A tiling pattern cell filled blue edge to edge.
const CELL: &str = "0 0 1 rg 0 0 10 10 re f";

/// A 300 pt page: a red backdrop, then `paint` under `/BM /Hue`.
fn page(paint: &str) -> Vec<u8> {
    let content = format!("1 0 0 rg 0 0 300 300 re f /GS0 gs {paint}");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 << /BM /Hue >> >> \
         /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
         /Shading << /Sh0 << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 300 0] \
         /Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> \
         /Extend [true true] >> >> \
         /Pattern << /P0 5 0 R /P1 << /PatternType 2 /Shading << /ShadingType 2 \
         /ColorSpace /DeviceRGB /Coords [0 0 300 0] /Function << /FunctionType 2 \
         /Domain [0 1] /C0 [0 0 1] /C1 [0 0 1] /N 1 >> /Extend [true true] >> >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] \
             /XStep 10 /YStep 10 /Resources << >> /Length {} >>\nstream\n{CELL}\nendstream",
            CELL.len()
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

/// The colour at PDF point (x, y), y up, at 72 dpi.
fn at(pdf: Vec<u8>, x: usize, y: usize) -> (u8, u8, u8) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let i = ((h - 1 - y) * w + x) * 4;
    (img.data[i], img.data[i + 1], img.data[i + 2])
}

fn is_hue_of_blue_over_red((r, g, b): (u8, u8, u8)) -> bool {
    (35..=75).contains(&r) && (35..=75).contains(&g) && b >= 230
}

#[test]
fn test_hue_text_over_red_takes_reds_luminosity() {
    // Helvetica's I at 300 pt: its stem runs from about 28 to 55 pt right of
    // the origin and up to 215 pt; the sample sits in the middle of it.
    let p = at(page("0 0 1 rg BT /F1 300 Tf 9 40 Td (I) Tj ET"), 50, 140);
    assert!(is_hue_of_blue_over_red(p), "expected about (54, 54, 255), got {p:?}");
}

#[test]
fn test_hue_shading_over_red_takes_reds_luminosity() {
    let p = at(page("/Sh0 sh"), 150, 150);
    assert!(is_hue_of_blue_over_red(p), "expected about (54, 54, 255), got {p:?}");
}

#[test]
fn test_hue_tiling_pattern_over_red_takes_reds_luminosity() {
    let p = at(page("/Pattern cs /P0 scn 0 0 300 300 re f"), 152, 152);
    assert!(is_hue_of_blue_over_red(p), "expected about (54, 54, 255), got {p:?}");
}

#[test]
fn test_hue_shading_pattern_over_red_takes_reds_luminosity() {
    let p = at(page("/Pattern cs /P1 scn 0 0 300 300 re f"), 150, 150);
    assert!(is_hue_of_blue_over_red(p), "expected about (54, 54, 255), got {p:?}");
}
