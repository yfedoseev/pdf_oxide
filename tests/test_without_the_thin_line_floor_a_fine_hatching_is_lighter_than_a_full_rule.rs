//! A drawing's fine hatching, set as strokes of a fraction of a pixel (here a
//! width of 1 under a 0.12 scale, as drawing exports set them). By default
//! every hatch is drawn as a full pixel (ISO 32000-1 §10.6.4), as dark as a
//! one-point rule beside it; with `RenderOptions::thin_lines_at_least_one_pixel`
//! unset each is drawn at its width, lighter than the rule.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut content = String::from("q .12 0 0 .12 0 0 cm 0 0 0 RG 1 w\n");
    for k in 0..20 {
        let y = 100 + k * 30;
        content.push_str(&format!("100 {y} m 700 {y} l S\n"));
    }
    content.push_str("Q\nq 0 0 0 RG 1 w 10 80.5 m 90 80.5 l S Q\n");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

/// The darkest grey in the rows `y0..y1` (from the top) of a 72 dpi render.
fn darkest(rgba: &[u8], width: usize, y0: usize, y1: usize) -> u8 {
    (y0..y1)
        .flat_map(|y| (0..width).map(move |x| (y * width + x) * 4))
        .map(|i| rgba[i].min(rgba[i + 1]).min(rgba[i + 2]))
        .min()
        .unwrap_or(255)
}

#[test]
fn test_a_fine_hatching_is_lighter_than_a_full_rule_only_without_the_floor() {
    let doc = PdfDocument::from_bytes(page()).expect("the fixture must parse");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let floored = render_page(&doc, 0, &opts).expect("render page 0");
    opts.thin_lines_at_least_one_pixel = false;
    let image = render_page(&doc, 0, &opts).expect("render page 0");
    let width = image.width as usize;
    let hatch_floored = darkest(&floored.data, width, 30, 80);
    assert!(
        hatch_floored < 90,
        "by default a hatch is a full pixel, dark: got {hatch_floored}"
    );
    // The hatches stand every 3.6 pt from 12 to 80.4 pt up the page; the
    // rule at 80.5 pt fills row 19 from the top, one pixel exactly. Rows
    // 30..80 (70 to 20 pt up) hold hatches only.
    let hatch = darkest(&image.data, width, 30, 80);
    let rule = darkest(&image.data, width, 19, 20);
    assert!(rule < 60, "the full rule is near black, got {rule}");
    assert!(
        hatch > 100,
        "a hatch an eighth of a pixel wide is drawn light, not as black as the rule: got {hatch}"
    );
}
