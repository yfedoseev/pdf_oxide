//! A signature appended as an incremental update keeps the document's trailer,
//! and finds the previous cross-reference section wherever the file ends.
//!
//! ISO 32000-1:2008 §7.5.6: "The added trailer shall contain all the entries
//! except the Prev entry (if present) from the previous trailer, whether
//! modified or not. In addition, the added trailer dictionary shall contain a
//! Prev entry giving the location of the previous cross-reference section."
//! The byte signer wrote `/Size /Prev /Root` only, so a signed document lost
//! its `/Info` and `/ID` from the trailer a reader uses. It also looked for
//! `startxref` and `/Size` in the last 4 KB alone; a file padded after `%%EOF`
//! — valid, and opened by every reader — could not be signed at all.

#![cfg(feature = "signatures")]

mod common;

use common::{obj, stream};
use pdf_oxide::object::Object;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, SignOptions, SigningCredentials,
};
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

const ID: &str = "0123456789ABCDEF0123456789ABCDEF";

/// One page, a trailer carrying `/Info` and `/ID`, then `padding` bytes of
/// NUL after `%%EOF`.
fn document(padding: usize) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(&mut buf, &mut off, 5, "<< /Title (Signed) /Producer (Press) >>");
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size 6 /Root 1 0 R /Info 5 0 R /ID [<{ID}> <{ID}>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    buf.resize(buf.len() + padding, 0);
    buf
}

fn signed(padding: usize) -> Vec<u8> {
    sign_pdf_bytes(&document(padding), &credentials(), SignOptions::default()).expect("sign")
}

#[test]
fn test_the_signed_documents_trailer_keeps_info_and_id() {
    let doc = PdfDocument::from_bytes(signed(0)).expect("reopen");
    let trailer = doc.trailer().as_dict().expect("trailer").clone();
    assert!(
        matches!(trailer.get("Info"), Some(Object::Reference(_))),
        "/Info dropped from the update's trailer: {trailer:?}"
    );
    let id = trailer
        .get("ID")
        .and_then(|i| i.as_array().cloned())
        .expect("/ID");
    assert_eq!(id.len(), 2, "{id:?}");
    assert_eq!(doc.document_info().expect("info").title.as_deref(), Some("Signed"));
}

#[test]
fn test_a_file_padded_after_its_end_can_be_signed() {
    let bytes = signed(6000);
    let doc = PdfDocument::from_bytes(bytes).expect("reopen");
    assert_eq!(enumerate_signatures(&doc).expect("signatures").len(), 1);
}
