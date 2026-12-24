//! A PDF signed from its bytes carries the signature where a reader looks for
//! it: in a signature field of the document's interactive form.
//!
//! ISO 32000-1:2008 §12.7.4.5: "A signature field (PDF 1.3) is a form field
//! that contains a digital signature ... The field type (FT) shall be Sig, and
//! the field value (V), if present, shall be a signature dictionary containing
//! the signature". A form's fields are reached from the catalog's
//! `/AcroForm /Fields` (§12.7.2). `sign_pdf_bytes` and `sign_pdf_bytes_pades`
//! appended only a bare `/Type /Sig` object that nothing referred to, so no
//! reader — this library's own `enumerate_signatures`, `pdfsig`, Acrobat — saw
//! a signature at all, from any binding.
//!
//! PAdES additionally names its CMS container: the PAdES baseline profile
//! (ETSI EN 319 142-1) signs with a CAdES signature under
//! `/SubFilter /ETSI.CAdES.detached`, and the PAdES path wrote the PKCS#7 one.

#![cfg(feature = "signatures")]

mod common;

use common::{obj, one_page, stream, write_xref};
use pdf_oxide::object::Object;
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes, sign_pdf_bytes_pades, verify_signer_detached,
    ByteRangeCalculator, PadesLevel, RevocationMaterial, SignOptions, SignatureSubFilter,
    SignerVerify, SigningCredentials,
};
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

fn options() -> SignOptions {
    SignOptions {
        reason: Some("Approved".into()),
        location: Some("HQ".into()),
        ..Default::default()
    }
}

/// The signature a reader finds, checked against the bytes it covers.
fn the_one_signature(signed: &[u8]) -> pdf_oxide::signatures::SignatureInfo {
    let doc = PdfDocument::from_bytes(signed.to_vec()).expect("reopen");
    let mut found = enumerate_signatures(&doc).expect("enumerate");
    assert_eq!(found.len(), 1, "a reader must find exactly the one signature");
    let info = found.remove(0);
    assert_eq!(info.reason.as_deref(), Some("Approved"));
    assert!(info.covers_whole_document, "{:?}", info.byte_range);
    let range: [i64; 4] = info
        .byte_range
        .as_slice()
        .try_into()
        .expect("four integers");
    let covered = ByteRangeCalculator::extract_signed_bytes(signed, &range).expect("byte range");
    let contents = info.contents.clone().expect("contents");
    assert!(
        matches!(
            verify_signer_detached(&contents, &covered).expect("verify"),
            SignerVerify::Valid
        ),
        "the signature does not verify over the bytes its /ByteRange names"
    );
    info
}

fn catalog_of(signed: &[u8]) -> (PdfDocument, std::collections::HashMap<String, Object>) {
    let doc = PdfDocument::from_bytes(signed.to_vec()).expect("reopen");
    let catalog = doc
        .catalog()
        .expect("catalog")
        .as_dict()
        .expect("dict")
        .clone();
    (doc, catalog)
}

fn resolved(doc: &PdfDocument, o: &Object) -> Object {
    match o {
        Object::Reference(r) => doc.load_object(*r).expect("resolve"),
        other => other.clone(),
    }
}

#[test]
fn test_signed_bytes_are_found_by_a_reader() {
    let signed =
        sign_pdf_bytes(&one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"), &credentials(), options())
            .expect("sign");
    the_one_signature(&signed);

    // §12.7.2 Table 219: SigFlags bit 1 (SignaturesExist) and bit 2 (AppendOnly).
    let (doc, catalog) = catalog_of(&signed);
    let acroform = resolved(&doc, catalog.get("AcroForm").expect("/AcroForm"));
    let acroform = acroform.as_dict().expect("dict");
    assert_eq!(acroform.get("SigFlags"), Some(&Object::Integer(3)));

    // The field's widget is on the page it annotates (§12.5.2, /P).
    let page = doc.get_page(0).expect("page");
    let annots = resolved(&doc, page.as_dict().unwrap().get("Annots").expect("/Annots"));
    assert_eq!(annots.as_array().expect("array").len(), 1);
}

#[test]
fn test_pades_signature_is_found_and_names_its_cades_container() {
    let signed = sign_pdf_bytes_pades(
        &one_page("BT /F1 12 Tf 72 700 Td (Hi) Tj ET"),
        &credentials(),
        options(),
        PadesLevel::BB,
        None,
        &RevocationMaterial::default(),
    )
    .expect("sign");
    let info = the_one_signature(&signed);
    assert_eq!(info.sub_filter, Some(SignatureSubFilter::CadesDetached));
}

/// A document that already has a form keeps its fields, and gains the
/// signature field beside them.
#[test]
fn test_signing_keeps_the_existing_form_fields() {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Annots [5 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Ada) \
         /Rect [72 700 272 720] /P 3 0 R >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Fields [5 0 R] >>");
    write_xref(&mut buf, &off);

    let signed = sign_pdf_bytes(&buf, &credentials(), options()).expect("sign");
    the_one_signature(&signed);

    let (doc, catalog) = catalog_of(&signed);
    let acroform = resolved(&doc, catalog.get("AcroForm").expect("/AcroForm"));
    let fields = resolved(&doc, acroform.as_dict().unwrap().get("Fields").expect("/Fields"));
    let fields = fields.as_array().expect("array");
    assert_eq!(fields.len(), 2, "{fields:?}");
    assert!(fields.contains(&Object::Reference(pdf_oxide::object::ObjectRef::new(5, 0))));

    let page = doc.get_page(0).expect("page");
    let annots = resolved(&doc, page.as_dict().unwrap().get("Annots").expect("/Annots"));
    assert_eq!(annots.as_array().expect("array").len(), 2);
}

/// The range has to skip the signature and nothing more: bytes left out
/// beside it are content nobody signed.
#[test]
fn test_a_range_that_skips_more_than_the_signature_does_not_cover_the_document() {
    for beside in ["", "/Note (unsigned) "] {
        let body = |range: &str| {
            format!(
                "%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>\nendobj\n\
                 2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
                 3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] >>\nendobj\n\
                 4 0 obj\n<< /FT /Sig /T (S) /V << /Type /Sig /Filter /Adobe.PPKLite \
                 /SubFilter /adbe.pkcs7.detached /ByteRange [{range}] /Contents <30030201>{beside} >> >>\nendobj\n\
                 trailer\n<< /Size 5 /Root 1 0 R >>\n%%EOF\n"
            )
        };
        let sized = body(&" ".repeat(40));
        let start = sized.find("<30030201>").expect("contents");
        let end = start + "<30030201>".len() + beside.len();
        let range = format!("0 {start} {end} {}", sized.len() - end);
        let pdf = body(&format!("{range:<40}"));
        let doc = pdf_oxide::PdfDocument::from_bytes(pdf.into_bytes()).expect("opens");
        let found = pdf_oxide::signatures::enumerate_signatures(&doc).expect("signatures");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].covers_whole_document, beside.is_empty(), "{beside:?}");
    }
}
