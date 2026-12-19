//! Stroked text takes the graphics state's dash pattern, as a stroked path
//! does.
//!
//! ISO 32000-1:2008 §9.3.6: text rendering modes 1, 2, 5 and 6 stroke the
//! glyph outlines with the current line parameters (§8.4.3): width, cap,
//! join, miter limit and dash. Glyph outlines were stroked with the width
//! alone, so dashed text painted a solid outline.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page stroking a 300 pt `l` (`1 Tr`) with line width 2 and `dash`.
fn page(dash: &str) -> Vec<u8> {
    let content = format!("0 0 0 RG 2 w {dash} BT /F1 300 Tf 1 Tr 50 20 Td (l) Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 260] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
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

/// The most separate runs of ink down any one column of the page.
fn most_ink_runs(dash: &str) -> usize {
    let doc = PdfDocument::from_bytes(page(dash)).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    (0..w)
        .map(|x| {
            let mut runs = 0;
            let mut inked = false;
            for y in 0..h {
                let dark = img.data[(y * w + x) * 4] < 128;
                if dark && !inked {
                    runs += 1;
                }
                inked = dark;
            }
            runs
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn test_dashed_stroked_text_is_dashed() {
    let solid = most_ink_runs("");
    let dashed = most_ink_runs("[10 10] 0 d");
    assert!(solid > 0 && solid <= 3, "a solid outline: {solid} runs");
    assert!(dashed >= 5, "a dashed outline breaks into runs: {dashed}");
}
