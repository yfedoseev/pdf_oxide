//! XML whose closing tag comes before its opening tag is read without a
//! panic.
//!
//! The XMP packet and the XFA template were cut out of their streams from the
//! first opening tag to a closing tag looked for in the whole text. In a
//! damaged stream the closing tag found can lie before the opening one, and
//! the range then ran backwards.

mod common;

use pdf_oxide::extractors::xmp::XmpExtractor;
use pdf_oxide::xfa::XfaParser;
use pdf_oxide::PdfDocument;

const TITLED: &str = r#"<rdf:RDF><rdf:Description rdf:about=""><dc:title><rdf:Alt><rdf:li xml:lang="x-default">Kept</rdf:li></rdf:Alt></dc:title></rdf:Description></rdf:RDF>"#;

#[test]
fn test_an_xmp_packet_closed_only_before_it_opens_is_no_packet() {
    for xml in [
        "</x:xmpmeta> <x:xmpmeta>",
        "</rdf:RDF> <rdf:RDF>",
        "</x:xmpmeta> <rdf:RDF>",
    ] {
        assert!(XmpExtractor::parse_xmp(xml).unwrap().is_none(), "{xml}");
    }
}

/// A stray closing tag before the packet, or none of the outer element after
/// it, does not cost the properties the packet holds.
#[test]
fn test_an_xmp_packet_after_a_stray_closing_tag_is_read() {
    for xml in [
        format!("</x:xmpmeta><x:xmpmeta>{TITLED}</x:xmpmeta>"),
        format!("</x:xmpmeta>{TITLED}"),
        format!("</x:xmpmeta><x:xmpmeta>{TITLED}"),
    ] {
        let xmp = XmpExtractor::parse_xmp(&xml).unwrap().expect("a packet");
        assert_eq!(xmp.dc_title.as_deref(), Some("Kept"), "{xml}");
    }
}

/// The same through a document's own metadata stream.
#[test]
fn test_a_document_with_such_a_packet_opens_and_has_no_xmp() {
    let xml = b"</x:xmpmeta> <x:xmpmeta>";
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec()),
        (4, 0, common::stream_body("/Type /Metadata /Subtype /XML", xml)),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    assert!(XmpExtractor::extract(&doc).unwrap().is_none());
}

#[test]
fn test_an_xfa_template_closed_before_it_opens_is_skipped() {
    let form = XfaParser::new()
        .parse(b"<xdp:xdp></template> <template></xdp:xdp>")
        .unwrap();
    assert!(form.pages.is_empty());
}

/// A template after a stray closing tag keeps its field.
#[test]
fn test_an_xfa_template_after_a_stray_closing_tag_is_read() {
    let template =
        r#"<template><subform name="Page1"><field name="City"></field></subform></template>"#;
    let read = |xml: String| {
        let form = XfaParser::new().parse(xml.as_bytes()).unwrap();
        format!("{:?}", form.pages)
    };
    let plain = read(format!("<xdp:xdp>{template}</xdp:xdp>"));
    assert!(plain.contains("City"), "{plain}");
    assert_eq!(read(format!("<xdp:xdp></template>{template}</xdp:xdp>")), plain);
}
