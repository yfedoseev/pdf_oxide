//! A stream whose content is lost — an object that is a bare dictionary
//! where a stream is expected, or a `/FlateDecode` stream no strategy can
//! decode — is reported in `structured_warnings`, not only logged. A logger
//! reaches nobody unless the host installed one; the structured warning
//! reaches the document the operation ran on.
//!
//! ISO 32000-1:2008 §7.3.8: a form XObject is a stream (§8.10.1); §7.4.4: a
//! `/FlateDecode` stream holds zlib data.

use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

/// A page that draws a form XObject. `form` is the XObject's object body,
/// `contents` the page's content stream object body.
fn page(form: &str, contents: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    push(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
          /XObject << /Fm1 5 0 R >> >> >>",
    );
    push(&mut pdf, contents);
    push(&mut pdf, form.as_bytes());
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn plain(content: &str) -> Vec<u8> {
    let mut body = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    body.extend_from_slice(content.as_bytes());
    body.extend_from_slice(b"\nendstream");
    body
}

#[test]
fn test_a_form_xobject_that_is_a_bare_dictionary_is_reported() {
    let contents = plain("BT /F1 12 Tf 72 700 Td (Body text stays) Tj ET /Fm1 Do");
    let pdf = page("<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] >>", &contents);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Body text stays"), "{text}");
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == WarningCategory::SpecViolation
                && w.message.contains("dictionary where a stream is expected")),
        "not reported: {warnings:?}"
    );
}

#[test]
fn test_a_flate_stream_that_cannot_be_decoded_is_reported() {
    let junk: Vec<u8> = (0u32..200).map(|i| (i * 37 % 251) as u8 | 0x80).collect();
    let mut contents =
        format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", junk.len()).into_bytes();
    contents.extend_from_slice(&junk);
    contents.extend_from_slice(b"\nendstream");
    let form = "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length 0 >>\nstream\n\nendstream";
    let doc = PdfDocument::from_bytes(page(form, &contents)).unwrap();
    let _ = doc.extract_text(0);
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.category == WarningCategory::ContentSkipped
                && w.message.contains("FlateDecode")),
        "not reported: {warnings:?}"
    );
}
