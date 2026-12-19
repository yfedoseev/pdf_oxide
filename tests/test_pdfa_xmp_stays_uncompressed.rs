//! A metadata stream the PDF/A converter patches is saved uncompressed.
//!
//! PDF/A forbids a filter on the XMP metadata stream (ISO 19005-1 §6.7.3,
//! 19005-2 §6.6.2.1), and the converter removes one before adding the PDF/A
//! identification. The save then compressed every changed stream with no
//! filter, so an existing uncompressed XMP packet came back `/FlateDecode`.
//! The validator could not see it, because it reads the XMP decoded.

use pdf_oxide::compliance::{convert_to_pdf_a, PdfALevel};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

fn with_plain_xmp() -> Vec<u8> {
    let xmp = "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
               <x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
               xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
               <rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\
               <dc:format>application/pdf</dc:format></rdf:Description></rdf:RDF>\
               </x:xmpmeta><?xpacket end=\"w\"?>";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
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

#[test]
fn test_the_patched_xmp_stream_has_no_filter() {
    let mut doc = PdfDocument::from_bytes(with_plain_xmp()).expect("open");
    convert_to_pdf_a(&mut doc, PdfALevel::A2b).expect("convert");
    let catalog = doc.catalog().expect("catalog");
    let metadata = catalog
        .as_dict()
        .and_then(|c| c.get("Metadata"))
        .and_then(|m| m.as_reference())
        .expect("a /Metadata reference");
    let Object::Stream { dict, data } = doc.load_object(metadata).expect("metadata") else {
        panic!("/Metadata is not a stream");
    };
    assert!(!dict.contains_key("Filter"), "the XMP was saved filtered: {dict:?}");
    assert!(
        String::from_utf8_lossy(&data).contains("pdfaid:part"),
        "the PDF/A identification is not in the plain XMP"
    );
}
