//! The PDF/A identification must name the level validated against, and
//! conversion rewrites it.
//!
//! A file whose XMP says `pdfaid:part` 1 is not a PDF/A-2 file whatever else
//! it satisfies (ISO 19005-2 §6.6.4: "the value of pdfaid:part shall be the
//! part number of ISO 19005 to which the file conforms"). Validation reported
//! a part mismatch as a warning under the wrong code and never compared the
//! conformance level; conversion to A-2b of a PDF/A-1b file then found nothing
//! to fix and left the file declaring part 1.

use pdf_oxide::compliance::{convert_to_pdf_a, validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::PdfDocument;

fn declaring(part: &str, conformance: &str) -> Vec<u8> {
    let xmp = format!(
        r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/">
<pdfaid:part>{part}</pdfaid:part><pdfaid:conformance>{conformance}</pdfaid:conformance>
</rdf:Description></rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>"#
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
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
    pdf
}

fn invalid_identification(part: &str, conformance: &str, level: PdfALevel) -> bool {
    let doc = PdfDocument::from_bytes(declaring(part, conformance)).unwrap();
    validate_pdf_a(&doc, level)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == ErrorCode::InvalidPdfaIdentification)
}

#[test]
fn test_a_part_or_conformance_mismatch_is_an_error() {
    assert!(invalid_identification("1", "B", PdfALevel::A2b), "part 1 validated as A-2b");
    assert!(
        invalid_identification("2", "U", PdfALevel::A2b),
        "conformance U validated as A-2b"
    );
    assert!(!invalid_identification("2", "B", PdfALevel::A2b), "the matching claim");
}

#[test]
fn test_conversion_rewrites_the_identification_once() {
    let mut doc = PdfDocument::from_bytes(declaring("1", "B")).unwrap();
    convert_to_pdf_a(&mut doc, PdfALevel::A2b).unwrap();
    let xmp = XmpExtractor::extract(&doc).unwrap().expect("XMP");
    assert_eq!(xmp.custom.get("pdfaid:part").map(String::as_str), Some("2"));
    assert_eq!(xmp.custom.get("pdfaid:conformance").map(String::as_str), Some("B"));
    let raw = xmp.raw_xml.unwrap_or_default();
    assert_eq!(raw.matches("pdfaid:part").count(), 2, "one element, opened and closed: {raw}");
}
