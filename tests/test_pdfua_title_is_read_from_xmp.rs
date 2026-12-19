//! PDF/UA's title requirement is read from the XMP metadata.
//!
//! ISO 14289-1 §7.1: "The Metadata stream in the document catalog shall
//! include a dc:title entry." The validator read only the Info dictionary's
//! `/Title`, so a document titled there alone passed, and one titled in its
//! XMP alone failed.

use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel, UaErrorCode};
use pdf_oxide::PdfDocument;

/// A one-page document; `info_title` goes in the Info dictionary and
/// `xmp_title` in a catalog `/Metadata` stream.
fn document(info_title: Option<&str>, xmp_title: Option<&str>) -> Vec<u8> {
    let metadata = xmp_title.map(|t| {
        format!(
            "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
             <x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
             xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
             <rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\
             <dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">{t}</rdf:li></rdf:Alt></dc:title>\
             </rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
        )
    });
    let mut objects = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /Lang (en) \
             /ViewerPreferences << /DisplayDocTitle true >> {} >>",
            if metadata.is_some() {
                "/Metadata 5 0 R"
            } else {
                ""
            }
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
        format!("<< /Title ({}) >>", info_title.unwrap_or("")),
    ];
    if let Some(m) = &metadata {
        objects.push(format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{m}\nendstream",
            m.len()
        ));
    }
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
    let info = if info_title.is_some() {
        "/Info 4 0 R"
    } else {
        ""
    };
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R {info} >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn missing_title(pdf: Vec<u8>) -> bool {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    validate_pdf_ua(&doc, PdfUaLevel::Ua1)
        .expect("validate")
        .errors
        .iter()
        .any(|e| e.code == UaErrorCode::MissingTitle)
}

#[test]
fn test_a_title_in_the_xmp_alone_satisfies_the_requirement() {
    assert!(!missing_title(document(None, Some("Annual Report"))));
}

#[test]
fn test_a_title_in_the_info_dictionary_alone_does_not() {
    assert!(missing_title(document(Some("Annual Report"), None)));
}
