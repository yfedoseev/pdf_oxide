//! A stream kept in an external file is read through a caller's resolver.
//!
//! ISO 32000-1 Table 5: a stream with `/F` keeps its data in that file, the
//! bytes between `stream` and `endstream` are ignored, and `/FFilter` and
//! `/FDecodeParms` are the file's filters. Such streams are refused unless
//! the caller supplies the file; there was no way to supply it.

use pdf_oxide::file_spec::FileSpecification;
use pdf_oxide::PdfDocument;
use std::sync::{Arc, Mutex};

const CONTENT: &str = "BT /F1 24 Tf 72 700 Td (External text) Tj ET";

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        // The in-file bytes are a decoy Table 5 says to ignore.
        "<< /Length 21 /F (content.hex) /FFilter /ASCIIHexDecode >>\nstream\n\
         BT (Decoy text) Tj ET\nendstream"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_a_resolver_supplies_the_external_file() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&asked);
    doc.set_external_stream_resolver(move |spec: &FileSpecification| {
        seen.lock().unwrap().push(spec.name().to_string());
        let hex: String = CONTENT.bytes().map(|b| format!("{b:02X}")).collect();
        Some(format!("{hex}>").into_bytes())
    });
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("External text"), "{text:?}");
    assert!(!text.contains("Decoy"), "the in-file bytes were read: {text:?}");
    assert_eq!(asked.lock().unwrap().first().map(String::as_str), Some("content.hex"));
}

#[test]
fn test_without_a_resolver_the_in_file_bytes_are_not_read() {
    // **The control.** No resolver: the stream is refused, never decoded
    // from the bytes Table 5 says to ignore.
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(!text.contains("Decoy"), "{text:?}");
    assert!(!text.contains("External text"), "{text:?}");
}
