//! Destructive redaction refuses a page whose content nests graphics-state
//! saves past the interpreter's bound, rather than risk missing text.
//!
//! Past the bound, saves are counted instead of stored, so the state a `Q`
//! restores may differ from a conforming reader's, and with it where the
//! text after it is drawn. Redaction must locate every glyph it removes;
//! where it cannot, it refuses (the same rule as for fonts whose glyphs it
//! cannot measure).

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::{PdfDocument, RedactionOptions};

fn page(saves: usize) -> Vec<u8> {
    let mut content = "q ".repeat(saves);
    content.push_str("BT /F1 12 Tf 100 700 Td (Account number) Tj ET\n");
    content.push_str(&"Q ".repeat(saves));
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

fn redact(pdf: Vec<u8>) -> pdf_oxide::Result<()> {
    let mut ed = DocumentEditor::from_bytes(pdf).expect("open editor");
    ed.add_redaction(0, [90.0, 690.0, 260.0, 720.0], None)
        .expect("queue redaction");
    ed.apply_redactions_destructive(RedactionOptions::default())
        .map(|_| ())
}

#[test]
fn test_a_page_nesting_saves_past_the_bound_is_refused() {
    let err = redact(page(1100)).expect_err("redaction must refuse");
    assert!(err.to_string().contains("graphics-state saves"), "{err}");
}

#[test]
fn test_a_page_nesting_saves_within_the_bound_is_redacted() {
    redact(page(50)).expect("redaction within the bound succeeds");
    assert!(PdfDocument::from_bytes(page(50)).is_ok());
}
