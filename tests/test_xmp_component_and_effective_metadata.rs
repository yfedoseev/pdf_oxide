//! XMP is read from any component, and the document's effective metadata
//! follows §14.3.2's precedence.
//!
//! §14.3.2 and Table 316: any component (a page, an image, a font, a form)
//! may carry a /Metadata stream, but only the catalog's was read. And "the
//! metadata stream is authoritative unless the Info /ModDate is later than
//! its date stamp", in which case the Info dictionary is; Info and XMP were
//! only ever returned separately.

use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::PdfDocument;

fn xmp(title: &str, metadata_date: &str) -> String {
    format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:pdf="http://ns.adobe.com/pdf/1.3/"><dc:title><rdf:Alt><rdf:li xml:lang="x-default">{title}</rdf:li></rdf:Alt></dc:title><dc:creator><rdf:Seq><rdf:li>XMP Author</rdf:li></rdf:Seq></dc:creator><xmp:MetadataDate>{metadata_date}</xmp:MetadataDate><pdf:Producer>XMP Producer</pdf:Producer></rdf:Description></rdf:RDF></x:xmpmeta>"#
    )
}

/// Info: title "Info Title", ModDate `info_mod`. Catalog XMP: title
/// "XMP Title", MetadataDate `xmp_date`. Page 1 has its own XMP.
fn pdf(info_mod: &str, xmp_date: &str) -> Vec<u8> {
    let doc_xmp = xmp("XMP Title", xmp_date);
    let page_xmp = xmp("Page Title", "2020-01-01T00:00:00Z");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Metadata 5 0 R >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{doc_xmp}\nendstream",
            doc_xmp.len() + 1
        ),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{page_xmp}\nendstream",
            page_xmp.len() + 1
        ),
        format!(
            "<< /Title (Info Title) /Author (Info Author) /Keywords (k) /ModDate ({info_mod}) >>"
        ),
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

#[test]
fn test_a_pages_own_xmp_is_read() {
    let doc = PdfDocument::from_bytes(pdf("D:20200101000000Z", "2020-01-01T00:00:00Z")).unwrap();
    let page = doc.page_xmp_metadata(0).unwrap().expect("page XMP");
    assert_eq!(page.dc_title.as_deref(), Some("Page Title"));
    let catalog = doc.catalog().unwrap();
    let doc_xmp = XmpExtractor::extract_from(&doc, &catalog)
        .unwrap()
        .expect("catalog XMP");
    assert_eq!(doc_xmp.dc_title.as_deref(), Some("XMP Title"));
}

#[test]
fn test_xmp_wins_unless_info_is_later() {
    // XMP stamped after Info: XMP is authoritative, field by field; Info
    // fills what XMP does not state.
    let doc = PdfDocument::from_bytes(pdf("D:20200101000000Z", "2021-06-01T00:00:00Z")).unwrap();
    let m = doc.effective_metadata().unwrap();
    assert_eq!(m.title.as_deref(), Some("XMP Title"));
    assert_eq!(m.author.as_deref(), Some("XMP Author"));
    assert_eq!(m.producer.as_deref(), Some("XMP Producer"));
    assert_eq!(m.keywords.as_deref(), Some("k"), "Info fills a field XMP lacks");

    // Info's /ModDate later than the stamp: Info is authoritative.
    let doc = PdfDocument::from_bytes(pdf("D:20220101000000Z", "2021-06-01T00:00:00Z")).unwrap();
    let m = doc.effective_metadata().unwrap();
    assert_eq!(m.title.as_deref(), Some("Info Title"));
    assert_eq!(m.author.as_deref(), Some("Info Author"));
    assert_eq!(m.producer, None);
}
