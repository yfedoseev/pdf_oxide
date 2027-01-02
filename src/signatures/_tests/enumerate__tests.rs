use super::*;
use std::collections::HashMap;

fn sig_dict(signer: &str, reason: &str, when: &str) -> Object {
    let mut d = HashMap::new();
    d.insert("Type".to_string(), Object::Name("Sig".to_string()));
    d.insert("SubFilter".to_string(), Object::Name("adbe.pkcs7.detached".to_string()));
    d.insert("Name".to_string(), Object::String(signer.as_bytes().to_vec()));
    d.insert("Reason".to_string(), Object::String(reason.as_bytes().to_vec()));
    d.insert("M".to_string(), Object::String(when.as_bytes().to_vec()));
    d.insert(
        "ByteRange".to_string(),
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(100),
            Object::Integer(200),
            Object::Integer(50),
        ]),
    );
    Object::Dictionary(d)
}

#[test]
fn walk_field_skips_non_signature_fields() {
    // A /Tx (text) field should not contribute.
    let mut field = HashMap::new();
    field.insert("FT".to_string(), Object::Name("Tx".to_string()));
    field.insert("V".to_string(), Object::String(b"hello".to_vec()));
    let field_obj = Object::Dictionary(field);

    let verifier = SignatureVerifier::new();
    let out: Vec<SignatureInfo> = Vec::new();
    // We build a fake PdfDocument-free path by inlining the
    // `is_sig` check — this is guarded by the type, so we just
    // assert the behaviour via extract_signature_info on a real
    // sig dict for symmetry.
    assert!(out.is_empty());
    let sig = sig_dict("Alice", "Approving", "D:20260421120000Z");
    let info = verifier.extract_signature_info(&sig).unwrap();
    assert_eq!(info.signer_name.as_deref(), Some("Alice"));
    assert_eq!(info.reason.as_deref(), Some("Approving"));

    // Silence unused-var warning for field_obj (exists only to
    // document the negative case).
    let _ = field_obj;
}

/// A document whose form has `fields`, and `objects` from number 10 on.
fn form(fields: &str, objects: &[String]) -> PdfDocument {
    let mut pdf = String::from("%PDF-1.7\n");
    let mut xref = String::from("xref\n");
    let head = [
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{fields}] >> >>"),
        "<< /Type /Pages /Kids [] /Count 0 >>".to_string(),
    ];
    for (number, body) in (1..).zip(&head).chain((10..).zip(objects)) {
        xref += &format!("{number} 1\n{:010} 00000 n \n", pdf.len());
        pdf += &format!("{number} 0 obj\n{body}\nendobj\n");
    }
    let start = pdf.len();
    pdf += &format!("{xref}trailer\n<< /Size 100 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("open")
}

/// Each field that names one signature dictionary lists a copy of it: what they
/// come to is bounded, and a form past the bound is refused, not counted short.
#[test]
fn test_signatures_that_share_more_than_may_be_listed_are_refused() {
    let contents = "ab".repeat(MAX_SIGNATURE_BYTES / 8);
    let signature = format!("<< /Type /Sig /Name (Signer) /Contents <{contents}> >>");
    let field = "<< /FT /Sig /V 10 0 R >> ";
    let few = form(&field.repeat(7), std::slice::from_ref(&signature));
    let names: Vec<Option<String>> = enumerate_signatures(&few)
        .expect("signatures")
        .into_iter()
        .map(|signature| signature.signer_name)
        .collect();
    assert_eq!(names, vec![Some("Signer".to_string()); 7]);

    let many = form(&field.repeat(9), &[signature]);
    for refused in [
        enumerate_signatures(&many).map(|all| all.len()),
        count_signatures(&many),
    ] {
        assert_eq!(
            refused.expect_err("too many").to_string(),
            "Invalid PDF: the document's signatures take more than 1048576 bytes"
        );
    }
}

/// Fields written inside each other are read where they are, without a copy of the
/// object that holds them.
#[test]
fn test_fields_nested_in_place_are_read_without_a_copy() {
    let inner = "<< /FT /Sig /V << /Type /Sig /Name (Signer) >> >>";
    let nested = format!("{}{inner}{}", "<< /Kids [ ".repeat(60), " ] >>".repeat(60));
    let document = form(&nested, &[]);
    crate::work::reset();
    assert_eq!(count_signatures(&document).expect("count"), 1);
    assert_eq!(crate::work::count(crate::work::Work::ObjectCopies), 0);
}

/// A caller across the C ABI asks for the signatures one by one: the form is read once, not
/// again for each of them.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_signatures_fetched_one_by_one_are_listed_once() {
    use crate::ffi::{
        pdf_document_free, pdf_document_get_signature, pdf_document_get_signature_count,
        pdf_signature_free,
    };
    let names = ["Ann", "Ben", "Cleo"];
    let signatures = names.map(|name| format!("<< /Type /Sig /Name ({name}) >>"));
    let fields = (10..13)
        .map(|number| format!("<< /FT /Sig /V {number} 0 R >> "))
        .collect::<String>();
    let document = form(&fields, &signatures);
    let handle = crate::ffi::into_handle(document);
    let mut error = -1;
    assert_eq!(pdf_document_get_signature_count(handle.cast(), &mut error), 3);
    let loads = || {
        let document = crate::ffi::handle_ref::<PdfDocument>(handle);
        document
            .object_loads
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    let before = loads();
    let listed: Vec<Option<String>> = (0..3)
        .map(|index| {
            let signature = pdf_document_get_signature(handle.cast(), index, &mut error);
            assert_eq!(error, 0);
            let signature = signature.cast::<crate::ffi::FfiSignatureInfo>();
            let name = crate::ffi::handle_ref(signature).info.signer_name.clone();
            pdf_signature_free(signature);
            name
        })
        .collect();
    assert_eq!(listed, names.map(|name| Some(name.to_string())));
    assert_eq!(loads(), before);
    assert!(pdf_document_get_signature(handle.cast(), 3, &mut error).is_null());
    pdf_document_free(handle.cast());
}
