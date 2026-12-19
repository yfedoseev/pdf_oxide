//! A cross-reference subsection that runs past the last object number is
//! rejected, not wrapped round.
//!
//! §7.5.4: a subsection header gives the first object number and the count of
//! entries. Each entry was filed under `first + i` with no range check, so a
//! subsection starting at 4294967295 wrapped round and filed its second entry
//! as object 0 — the head of the free list — or, where overflow is checked,
//! panicked. The table is now refused and the document read by rebuilding it,
//! which is reported.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn with_overflowing_subsection() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (MARK) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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
    // Two entries from the largest object number: the second is past it.
    pdf.extend_from_slice(
        format!("4294967295 2\n{:010} 00000 n \n{:010} 00000 n \n", offsets[0], offsets[0])
            .as_bytes(),
    );
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_subsection_past_the_last_object_number_is_refused_and_reported() {
    let doc = PdfDocument::from_bytes(with_overflowing_subsection()).expect("open");
    assert!(doc.extract_text(0).expect("extract").contains("MARK"));
    let reported = doc
        .structured_warnings()
        .into_iter()
        .any(|w| w.category == WarningCategory::XrefRecovery);
    assert!(reported, "the refused table went unreported");
}
