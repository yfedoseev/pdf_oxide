//! Three columns set at different line pitches, so some baselines of
//! neighbouring columns coincide: each column reads whole, and a line-end
//! hyphen is closed only against the next line of its own column.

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

fn three_columns() -> Vec<u8> {
    let mut c = String::new();
    let cols = [(50.0, 11.0), (225.0, 12.0), (400.0, 11.5)];
    for (ci, (x, pitch)) in cols.iter().enumerate() {
        for k in 0..40 {
            let y = 740.0 - pitch * k as f32;
            let text = match (ci, k) {
                (0, 5) => "rules for the regional orga-".to_string(),
                (0, 6) => "nization of the boards follow".to_string(),
                (1, 5) => "the Alabama committee meets".to_string(),
                (1, 6) => "every month in the hall of".to_string(),
                _ => format!("column {ci} line {k:02} of the text"),
            };
            c += &run("F1", 9.0, *x, y, &text);
        }
    }
    page(&c)
}

#[test]
fn test_three_columns_at_different_pitches_read_column_by_column() {
    let doc = PdfDocument::from_bytes(three_columns()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let at = |s: &str| {
        text.find(s)
            .unwrap_or_else(|| panic!("{s:?} missing:\n{text}"))
    };
    assert!(
        at("column 0 line 39") < at("column 1 line 00"),
        "the first column reads whole before the second:\n{text}"
    );
    assert!(
        at("column 1 line 39") < at("column 2 line 00"),
        "the second column reads whole before the third:\n{text}"
    );
    assert!(
        text.contains("organization") || text.contains("orga-\nnization"),
        "the hyphen closes against its own column's next line:\n{text}"
    );
    assert!(!text.contains("orgaAlabama") && !text.contains("orgathe"), "{text}");
}
