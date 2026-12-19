//! An xref stream entry of an unknown type reads as the null object.
//!
//! ISO 32000-1:2008 §7.5.8.3, Table 18: an entry whose type field is not 0, 1
//! or 2 "shall be interpreted as a reference to the null object", so a reader
//! ignores it. The parser rejected the whole stream instead, and the file was
//! reconstructed by scanning.

use pdf_oxide::PdfDocument;

/// A file whose only cross-reference is an unfiltered xref stream that also
/// carries an entry of type `kind` for object 6, which the catalog names.
fn with_entry_of_type(kind: u8) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Entry types) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Extra 6 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref_offset = pdf.len();
    // /W [1 4 2]: type, field 2, field 3, for objects 0–6 (5 is the stream).
    let mut rows = vec![0u8, 0, 0, 0, 0, 0xFF, 0xFF];
    for off in offsets.iter().copied().chain([xref_offset]) {
        rows.push(1);
        rows.extend_from_slice(&(off as u32).to_be_bytes());
        rows.extend_from_slice(&[0, 0]);
    }
    rows.extend_from_slice(&[kind, 0, 0, 0, 7, 0, 0]);
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XRef /Size 7 /W [1 4 2] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&rows);
    pdf.extend_from_slice(
        format!("\nendstream\nendobj\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn reconstructed(doc: &PdfDocument) -> bool {
    doc.structured_warnings()
        .into_iter()
        .any(|w| format!("{:?}", w.category).contains("XrefRecovery"))
}

#[test]
fn test_xref_stream_entry_of_type_3_is_ignored() {
    let doc = PdfDocument::from_bytes(with_entry_of_type(3)).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Entry types"));
    assert!(!reconstructed(&doc), "the xref stream was rejected and the file rebuilt");
}

#[test]
fn test_xref_stream_entry_of_type_255_is_ignored() {
    let doc = PdfDocument::from_bytes(with_entry_of_type(255)).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Entry types"));
    assert!(!reconstructed(&doc), "the xref stream was rejected and the file rebuilt");
}

#[test]
fn test_xref_stream_with_only_known_entry_types_is_read_directly() {
    // The control: a free entry (type 0) in the same place.
    let doc = PdfDocument::from_bytes(with_entry_of_type(0)).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Entry types"));
    assert!(!reconstructed(&doc));
}
