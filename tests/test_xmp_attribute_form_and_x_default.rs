//! XMP properties are read in attribute form, and language alternatives
//! prefer `x-default`.
//!
//! A simple property may be serialized as an attribute of `rdf:Description`
//! — `<rdf:Description pdfaid:part="2" pdfaid:conformance="B"/>` — which ISO
//! 16684-1 makes equivalent to the element form. The parser read only element
//! text and ignored attributes and empty elements, so a PDF/A file whose
//! identification was written that way was judged to have none. A language
//! alternative (`rdf:Alt` of `rdf:li xml:lang=…`) took its first item, though
//! the `x-default` item may come in any position.

use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::PdfDocument;

const ATTRIBUTE_FORM: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/"
  xmlns:pdf="http://ns.adobe.com/pdf/1.3/" pdfaid:part="2" pdfaid:conformance="B"
  pdf:Producer="Fixture &amp; Co"/>
<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">
  <dc:title><rdf:Alt>
    <rdf:li xml:lang="de-DE">Titel</rdf:li>
    <rdf:li xml:lang="x-default">Title</rdf:li>
  </rdf:Alt></dc:title>
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>"#;

#[test]
fn test_attribute_form_properties_are_read() {
    let xmp = XmpExtractor::parse_xmp(ATTRIBUTE_FORM)
        .unwrap()
        .expect("a packet");
    assert_eq!(xmp.custom.get("pdfaid:part").map(String::as_str), Some("2"));
    assert_eq!(xmp.custom.get("pdfaid:conformance").map(String::as_str), Some("B"));
    assert_eq!(xmp.pdf_producer.as_deref(), Some("Fixture & Co"));
}

#[test]
fn test_a_language_alternative_prefers_x_default() {
    let xmp = XmpExtractor::parse_xmp(ATTRIBUTE_FORM)
        .unwrap()
        .expect("a packet");
    assert_eq!(xmp.dc_title.as_deref(), Some("Title"));
}

/// The PDF/A identification written as attributes is found by validation.
#[test]
fn test_attribute_form_identification_is_not_missing() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{ATTRIBUTE_FORM}\nendstream",
            ATTRIBUTE_FORM.len()
        ),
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
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let result = validate_pdf_a(&doc, PdfALevel::A2b).unwrap();
    assert!(
        !result
            .errors
            .iter()
            .any(|e| e.code == ErrorCode::MissingPdfaIdentification),
        "{:?}",
        result.errors
    );
}
