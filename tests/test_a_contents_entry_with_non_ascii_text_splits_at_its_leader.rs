//! A contents entry whose title holds characters outside ASCII is split at
//! its dot leader into the right title and page number.
//!
//! The detector found the leader by character position and cut the line by
//! byte position, so every multi-byte character before the leader moved the
//! cut — and a cut inside a character panicked.

use pdf_oxide::pipeline::converters::TocDetector;
use pdf_oxide::PdfDocument;

/// A contents page of three entries with accented titles (WinAnsi `\351` is
/// `é`, `\350` is `è`).
fn document() -> Vec<u8> {
    let content = "BT /F1 11 Tf 72 700 Td (Pr\\351sentation g\\351n\\351rale..........5) Tj ET \
                   BT /F1 11 Tf 72 680 Td (Mod\\350le de donn\\351es..........12) Tj ET \
                   BT /F1 11 Tf 72 660 Td (R\\351sultats et analyse..........27) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_accented_contents_entries_keep_their_titles_and_pages() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let entries = TocDetector::new()
        .detect_toc(&spans)
        .expect("a contents page");
    let got: Vec<(String, Option<u32>)> = entries
        .iter()
        .map(|e| (e.text.clone(), e.page_number))
        .collect();
    assert_eq!(
        got,
        [
            ("Présentation générale".to_string(), Some(5)),
            ("Modèle de données".to_string(), Some(12)),
            ("Résultats et analyse".to_string(), Some(27)),
        ]
    );
}
