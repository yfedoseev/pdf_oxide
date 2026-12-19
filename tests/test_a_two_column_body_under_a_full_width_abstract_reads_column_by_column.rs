//! A journal first page: a full-width abstract above a two-column body whose
//! left column opens with a three-line drop cap. The abstract reads first,
//! then the left column whole, then the right (ISO 32000-1:2008 §14.8.2.3.1:
//! page content order proceeds from column to column).

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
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

fn run(font: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    format!("BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn journal_page() -> Vec<u8> {
    let mut c = run("F2", 16.0, 72.0, 740.0, "A Study of Stent Placement Outcomes");
    for k in 0..5 {
        c += &run(
            "F1",
            10.0,
            72.0,
            712.0 - 12.0 * k as f32,
            &format!("Abstract line {k} sets the background and methods across the full width of the page here."),
        );
    }
    // The drop cap: one letter three lines tall, its baseline the third line's.
    let top = 640.0;
    c += &run("F1", 36.0, 72.0, top - 24.0, "C");
    for k in 0..25 {
        let y = top - 12.0 * k as f32;
        let x = if k < 3 { 100.0 } else { 72.0 };
        c += &run("F1", 10.0, x, y, &format!("left body line {k:02} of the first column text"));
        c += &run("F1", 10.0, 318.0, y, &format!("right body line {k:02} of the second column"));
    }
    page(&c)
}

fn assert_column_by_column(surface: &str, out: &str) {
    let at = |s: &str| {
        out.find(s)
            .unwrap_or_else(|| panic!("{surface}: {s:?} missing:\n{out}"))
    };
    assert!(
        at("Abstract line 4") < at("left body line 00"),
        "{surface}: abstract first:\n{out}"
    );
    assert!(
        at("left body line 24") < at("right body line 00"),
        "{surface}: the left column reads whole before the right:\n{out}"
    );
}

#[test]
fn test_a_two_column_body_under_a_full_width_abstract_reads_column_by_column() {
    let doc = PdfDocument::from_bytes(journal_page()).unwrap();
    assert_column_by_column("text", &doc.extract_text(0).unwrap());
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_column_by_column("markdown", &md);
}
