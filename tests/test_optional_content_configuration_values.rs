//! The default optional-content configuration is read as written.
//!
//! ISO 32000-1:2008 §8.11.2.3: a group is used only when one of its intents
//! is in the configuration's `/Intent`; an empty array uses no group, so all
//! content shows. Table 101 defaults a missing `/Intent` to `View`, which an
//! empty array was replaced by. Table 101: `/BaseState /OFF` turns every
//! group off before `/ON` applies; an indirect value (§7.3.10) was taken as
//! the default `/ON`.

use pdf_oxide::PdfDocument;

/// A page with `Shown` in group A (object 6) and `Hidden` in group B
/// (object 7), under the default configuration `config`; `extra` objects
/// follow as 8, 9, ….
fn page(config: &str, extra: &[&str]) -> Vec<u8> {
    let content = "/OC /A BDC BT /F1 12 Tf 72 700 Td (Shown) Tj ET EMC\n\
                   /OC /B BDC BT /F1 12 Tf 72 680 Td (Hidden) Tj ET EMC";
    let mut objects = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R 7 0 R] /D {config} >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /Properties << /A 6 0 R /B 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /OCG /Name (A) >>".to_string(),
        "<< /Type /OCG /Name (B) >>".to_string(),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_empty_intent_array_uses_no_group() {
    let t = text(page("<< /BaseState /ON /OFF [7 0 R] /Intent [] >>", &[]));
    assert!(t.contains("Shown") && t.contains("Hidden"), "{t:?}");
}

#[test]
fn test_absent_intent_defaults_to_view() {
    let t = text(page("<< /BaseState /ON /OFF [7 0 R] >>", &[]));
    assert!(t.contains("Shown") && !t.contains("Hidden"), "{t:?}");
}

#[test]
fn test_indirect_base_state_off_is_applied() {
    let t = text(page("<< /BaseState 8 0 R /ON [6 0 R] >>", &["/OFF"]));
    assert!(t.contains("Shown") && !t.contains("Hidden"), "{t:?}");
}
