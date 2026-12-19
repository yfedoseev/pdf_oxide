//! A stream whose data is in an external file fails PDF/A.
//!
//! ISO 19005-1 §6.1.7 and ISO 19005-2 §6.1.7.1: a stream dictionary shall not
//! contain the F, FFilter or FDecodeParms keys. The error code existed, but no
//! check reported it.

use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::PdfDocument;

/// Objects numbered from 1: catalog, page tree, page, then `extra`.
fn pdf(pages_extra: &str, page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [3 0 R] /Count 1 {pages_extra} >>"),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
    ];
    objects.extend_from_slice(extra);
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

fn stream(dict: &str, data: &str) -> String {
    format!("<< {dict} /Length {} >>\nstream\n{data}\nendstream", data.len())
}

fn raises(bytes: Vec<u8>, level: PdfALevel, code: ErrorCode) -> bool {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    validate_pdf_a(&doc, level)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == code)
}

#[test]
fn test_an_external_file_stream_is_not_pdfa() {
    let with_image = |extra: &str| {
        pdf(
            "",
            "/Resources << /XObject << /Im1 4 0 R >> >>",
            &[stream(
                &format!("/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 {extra}"),
                "x",
            )],
        )
    };
    for key in [
        "/F (image.raw)",
        "/FFilter /FlateDecode",
        "/FDecodeParms << >>",
    ] {
        for level in [PdfALevel::A1b, PdfALevel::A2b, PdfALevel::A3b] {
            assert!(
                raises(with_image(key), level, ErrorCode::ExternalContentNotAllowed),
                "{key} not reported at {level:?}"
            );
        }
    }
    assert!(!raises(with_image(""), PdfALevel::A2b, ErrorCode::ExternalContentNotAllowed));
}
