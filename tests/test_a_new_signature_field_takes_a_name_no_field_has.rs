//! A new signature field takes the first of `Signature1`, `Signature2`, … that
//! no field of the form has (ISO 32000-1:2008 §12.7.3.2: two fields of one
//! name are one field). A field of another name, or whose name is no more than
//! like one of them, takes none away.

#![cfg(feature = "signatures")]

mod common;

use common::raw_pdf::{raw_pdf, stream_body, HELVETICA};
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::signatures::{sign_pdf_bytes, SignOptions, SigningCredentials};
use pdf_oxide::PdfDocument;

/// The names of the fields of a form of `names`, signed `times`.
fn names_after_signing(names: &[&str], times: usize) -> Vec<String> {
    let strings: Vec<String> = names.iter().map(|name| format!("({name})")).collect();
    signed(&strings, &[], times)
}

/// The names of the fields of a form whose `/T` entries are `names`, signed
/// `times`; `more` are the objects after the fields.
fn signed(names: &[String], more: &[&str], times: usize) -> Vec<String> {
    let first = 6;
    let refs: String = (0..names.len())
        .map(|n| format!("{} 0 R ", first + n))
        .collect();
    let mut bodies = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{refs}] >> >>").into_bytes(),
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [{refs}] >>"
        )
        .into_bytes(),
        stream_body("", b"BT /F1 12 Tf 72 700 Td (Hi) Tj ET"),
        HELVETICA.as_bytes().to_vec(),
    ];
    bodies.extend(names.iter().map(|name| {
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T {name} /F 4 /P 3 0 R \
             /Rect [72 600 300 620] >>"
        )
        .into_bytes()
    }));
    bodies.extend(more.iter().map(|body| body.as_bytes().to_vec()));
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("credentials");
    let mut pdf = raw_pdf(&bodies, 0);
    for _ in 0..times {
        pdf = sign_pdf_bytes(&pdf, &credentials, SignOptions::default()).expect("sign");
    }
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    FormExtractor::extract_fields(&doc)
        .expect("fields")
        .into_iter()
        .map(|field| field.full_name)
        .collect()
}

#[test]
fn test_each_signature_takes_the_first_free_name() {
    assert_eq!(names_after_signing(&["name"], 2), ["name", "Signature1", "Signature2"]);
    assert_eq!(
        names_after_signing(&["Signature1", "Signature3"], 2),
        ["Signature1", "Signature3", "Signature2", "Signature4"]
    );
    assert_eq!(
        names_after_signing(&["Signature", "Signature10"], 1),
        ["Signature", "Signature10", "Signature1"]
    );
}

/// A name is the text of its string, in whatever encoding and wherever the
/// string stands (§7.9.2.2).
#[test]
fn test_a_name_in_another_encoding_or_object_is_taken_too() {
    let utf16: String = "Signature1".bytes().map(|b| format!("00{b:02X}")).collect();
    let names = [format!("<FEFF{utf16}>"), "8 0 R".to_string()];
    assert_eq!(signed(&names, &["(Signature2)"], 1), ["Signature1", "Signature2", "Signature3"]);
}
