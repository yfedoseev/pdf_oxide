//! A redaction rectangle with a coordinate that is no finite number compares as
//! outside of everything. It would remove nothing and report one region as done:
//! it is refused (ISO 32000-1 §12.5.6.23).

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::writer::DocumentBuilder;

#[test]
fn test_a_redaction_without_finite_bounds_is_refused() {
    let mut document = DocumentBuilder::new();
    document
        .a4_page()
        .font("Helvetica", 12.0)
        .at(72.0, 720.0)
        .text("hidden")
        .done();
    let mut editor = DocumentEditor::from_bytes(document.build().expect("builds")).expect("opens");
    let (inf, nan, max) = (f32::INFINITY, f32::NAN, f32::MAX);
    for rect in [
        [0.0, 0.0, inf, inf],
        [-inf, -inf, inf, inf],
        [-max, -max, max, max],
        [nan, 0.0, 600.0, 800.0],
        [0.0, 0.0, 600.0, nan],
    ] {
        let refused = editor.add_redaction(0, rect, None);
        assert!(refused.is_err(), "{rect:?}");
    }
    assert_eq!(editor.redaction_count(0).expect("counted"), 0);
    editor
        .add_redaction(0, [600.0, 800.0, 0.0, 0.0], None)
        .expect("a finite rectangle in any order");
    assert_eq!(editor.redaction_count(0).expect("counted"), 1);
}

/// The file's own `/Redact` annotations are held to the same rule when they
/// are applied.
#[test]
fn test_an_annotation_without_finite_bounds_is_refused_when_applied() {
    for (rect, applies) in [("0 0 300 300", true), ("0 0 1e39 1e39", false)] {
        let annotation = format!("<< /Type /Annot /Subtype /Redact /Rect [{}] >>", decimal(rect));
        let mut editor = DocumentEditor::from_bytes(page_with(&annotation)).expect("opens");
        let applied = editor.apply_redactions_destructive(RedactionOptions::default());
        assert_eq!(applied.is_ok(), applies, "{rect}: {applied:?}");
    }
}

/// PDF numbers have no exponent (§7.3.3): `1e39` written out.
fn decimal(rect: &str) -> String {
    rect.replace("1e39", &format!("1{}.0", "0".repeat(39)))
}

fn page_with(annotation: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 20 100 Td (hidden) Tj ET";
    let bodies = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R] /Contents 5 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        annotation.to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut table = String::from("xref\n0 6\n0000000000 65535 f \n");
    for (i, body) in bodies.iter().enumerate() {
        table.push_str(&format!("{:010} 00000 n \n", pdf.len()));
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let trailer = format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
    pdf.extend_from_slice(table.as_bytes());
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}
