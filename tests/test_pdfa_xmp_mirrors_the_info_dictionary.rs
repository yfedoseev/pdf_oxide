//! A PDF/A-1 file's XMP mirrors its document information dictionary.
//!
//! ISO 19005-1 §6.7.3: an Info entry "shall have" an equivalent XMP property
//! with the same value — Title as dc:title, Author as dc:creator, Subject as
//! dc:description, Keywords as pdf:Keywords, Creator as xmp:CreatorTool,
//! Producer as pdf:Producer, and the dates as xmp:CreateDate and
//! xmp:ModifyDate. The converter carried the Info dictionary through but wrote
//! XMP with only the identification and dc:format, and no check compared the
//! two, so a document with a title converted "successfully" and failed any
//! PDF/A-1 validator on the mismatch.

use pdf_oxide::compliance::{convert_to_pdf_a, validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::PdfDocument;

/// A one-page document with `info` as its Info dictionary and, when given,
/// `dc_title` in an XMP packet identifying PDF/A-1b.
fn document(info: &str, dc_title: Option<&str>) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_string(),
        format!("<< {info} >>"),
    ];
    if let Some(title) = dc_title {
        let xmp = format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:pdfaid="http://www.aiim.org/pdfa/ns/id/" xmlns:dc="http://purl.org/dc/elements/1.1/">
<pdfaid:part>1</pdfaid:part><pdfaid:conformance>B</pdfaid:conformance>
<dc:title><rdf:Alt><rdf:li xml:lang="x-default">{title}</rdf:li></rdf:Alt></dc:title>
</rdf:Description></rdf:RDF></x:xmpmeta>"#
        );
        objects[0] = "<< /Type /Catalog /Pages 2 0 R /Metadata 5 0 R >>".to_string();
        objects.push(format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        ));
    }
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn mismatch(doc: &mut PdfDocument) -> bool {
    validate_pdf_a(doc, PdfALevel::A1b)
        .unwrap()
        .errors
        .iter()
        .any(|e| e.code == ErrorCode::XmpMetadataMismatch)
}

#[test]
fn test_an_info_title_the_xmp_contradicts_is_a_mismatch() {
    let mut differ = PdfDocument::from_bytes(document("/Title (Report)", Some("Draft"))).unwrap();
    assert!(mismatch(&mut differ));
    let mut agree = PdfDocument::from_bytes(document("/Title (Report)", Some("Report"))).unwrap();
    assert!(!mismatch(&mut agree));
}

#[test]
fn test_conversion_mirrors_the_info_dictionary_into_xmp() {
    let info = "/Title (Report) /Author (Ada Lovelace) /Subject (Engines) /Keywords (a, b) \
                /Creator (Writer) /Producer (Press) /CreationDate (D:20240102030405+01'00') \
                /ModDate (D:20240203040506Z)";
    let mut doc = PdfDocument::from_bytes(document(info, Some("Draft"))).unwrap();
    convert_to_pdf_a(&mut doc, PdfALevel::A1b).unwrap();
    let xmp = XmpExtractor::extract(&doc).unwrap().expect("XMP");
    assert_eq!(xmp.dc_title.as_deref(), Some("Report"));
    assert_eq!(xmp.dc_creator, ["Ada Lovelace"]);
    assert_eq!(xmp.dc_description.as_deref(), Some("Engines"));
    assert_eq!(xmp.pdf_keywords.as_deref(), Some("a, b"));
    assert_eq!(xmp.xmp_creator_tool.as_deref(), Some("Writer"));
    assert_eq!(xmp.pdf_producer.as_deref(), Some("Press"));
    assert_eq!(xmp.xmp_create_date.as_deref(), Some("2024-01-02T03:04:05+01:00"));
    assert_eq!(xmp.xmp_modify_date.as_deref(), Some("2024-02-03T04:05:06Z"));
    assert!(!mismatch(&mut doc), "the converted file still disagrees with itself");
}
