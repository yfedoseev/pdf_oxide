//! Cutting runs at links does not change a page's body size.
//!
//! The heading levels compare each line's size with the page's body size,
//! the most common size among its runs. A link anchors the glyphs its region
//! covers (ISO 32000-1 Table 173), and the run is cut there for the
//! converters; each piece was counted as a run, so a size whose lines carry
//! many citation links outvoted the body, and the title's level fell.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A 15 pt title, four 10 pt lines, and three 11 pt lines each with two
/// links to page 2 over its second and fourth words.
fn pdf() -> Vec<u8> {
    let mut content = String::from("BT /F1 15 Tf 72 740 Td (Title) Tj ET\n");
    for i in 0..4 {
        content += &format!("BT /F1 10 Tf 72 {} Td (plain body line) Tj ET\n", 700 - 14 * i);
    }
    let mut annots = Vec::new();
    for i in 0..3 {
        let y = 620 - 16 * i;
        content += &format!("BT /F1 11 Tf 72 {y} Td (aaa bbb ccc ddd eee) Tj ET\n");
        // Helvetica at 11 pt: `aaa ` is 21.41 pt and each word 18.35 pt.
        for x0 in [93.41f32, 135.17] {
            annots.push(format!(
                "<< /Type /Annot /Subtype /Link /Rect [{x0} {} {} {}] /Border [0 0 0] \
                 /Dest [4 0 R /Fit] >>",
                y - 2,
                x0 + 18.35,
                y + 9
            ));
        }
    }
    let first_annot = 7;
    let refs: Vec<String> = (0..annots.len())
        .map(|i| format!("{} 0 R", first_annot + i))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 5 0 R \
             /Resources << /Font << /F1 6 0 R >> >> /Annots [{}] >>",
            refs.join(" ")
        ),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    objects.extend(annots);
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

#[test]
fn test_title_level_is_measured_against_the_uncut_runs() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("href=\"#page-2\""), "the links are cut: {html}");
    // 15 / 10 = 1.5: a second-level heading.
    assert!(html.contains("<h2>Title</h2>"), "{html}");
}
