//! A certification signature says what may change after it.
//!
//! ISO 32000-1:2008 §12.8.2.2: the first signature of a document may carry a
//! DocMDP transform whose permission `/P` is 1 (no changes), 2 (form filling
//! and signing) or 3 (those, and annotation). The catalog's `/Perms /DocMDP`
//! names it (§12.8.4). A reader verifies the byte-range digest, and then
//! "that any modifications that have been made to the document are permitted
//! by the transform parameters" (§12.8.2.2.2). The signer wrote no
//! certification and the verifier never looked at one.

#![cfg(feature = "signatures")]

use pdf_oxide::signatures::{
    certification_permission, sign_pdf_bytes, sign_pdf_bytes_targeted, verify_all_signatures,
    DocMdpPermission, DocumentSignatureVerdict, SignOptions, SignTarget, SigningCredentials,
};
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

/// A one-page form with one text field, object 5.
fn form() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [5 0 R] >>".to_string(),
        "<< >>".to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (before) \
         /Rect [10 10 100 30] /P 3 0 R >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn certify(pdf: &[u8], permission: DocMdpPermission) -> Vec<u8> {
    sign_pdf_bytes_targeted(
        pdf,
        &credentials(),
        SignOptions::default(),
        &SignTarget::new().certified(permission),
    )
    .expect("certify")
}

/// Append an incremental update that replaces the given objects.
fn update(file: &[u8], objects: &[(u32, &str)]) -> Vec<u8> {
    let text = String::from_utf8_lossy(file).into_owned();
    let tail = &text[text.rfind("startxref").expect("startxref") + "startxref".len()..];
    let previous: usize = tail
        .split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .expect("previous xref offset");
    let old_size = text.rfind("/Size ").map_or(0, |at| {
        text[at + 6..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0)
    });
    let size = objects
        .iter()
        .map(|(id, _)| *id as usize + 1)
        .max()
        .unwrap_or(0)
        .max(old_size);
    let mut out = file.to_vec();
    let mut entries = Vec::new();
    for (id, body) in objects {
        entries.push((*id, out.len()));
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n");
    for (id, offset) in &entries {
        out.extend_from_slice(format!("{id} 1\n{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {size} /Root 1 0 R /Prev {previous} >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

const FILLED: &str = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (after) \
                      /Rect [10 10 100 30] /P 3 0 R >>";
const ROTATED_PAGE: &str =
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [5 0 R] /Rotate 90 >>";

fn verdict(pdf: &[u8]) -> DocumentSignatureVerdict {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open");
    verify_all_signatures(&doc).expect("verify")
}

#[test]
fn test_a_certification_signature_names_its_permission_and_is_the_documents_perms_entry() {
    for permission in [
        DocMdpPermission::NoChanges,
        DocMdpPermission::FormFill,
        DocMdpPermission::FormFillAndAnnotate,
    ] {
        let signed = certify(&form(), permission);
        let doc = PdfDocument::from_bytes(signed.clone()).expect("open");
        assert_eq!(certification_permission(&doc).expect("read"), Some(permission));
        assert_eq!(verdict(&signed), DocumentSignatureVerdict::Intact);
    }
}

#[test]
fn test_a_plain_signature_certifies_nothing() {
    let signed = sign_pdf_bytes(&form(), &credentials(), SignOptions::default()).expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("open");
    assert_eq!(certification_permission(&doc).expect("read"), None);
}

#[test]
fn test_filling_a_field_after_a_form_fill_certification_is_permitted() {
    let certified = certify(&form(), DocMdpPermission::FormFill);
    let filled = update(&certified, &[(5, FILLED)]);
    assert_eq!(verdict(&filled), DocumentSignatureVerdict::Modified);
}

#[test]
fn test_any_change_after_a_no_changes_certification_breaks_it() {
    let certified = certify(&form(), DocMdpPermission::NoChanges);
    let filled = update(&certified, &[(5, FILLED)]);
    assert_eq!(verdict(&filled), DocumentSignatureVerdict::CertificationBroken);
}

#[test]
fn test_editing_a_page_after_a_form_fill_certification_breaks_it() {
    let certified = certify(&form(), DocMdpPermission::FormFill);
    let edited = update(&certified, &[(3, ROTATED_PAGE)]);
    assert_eq!(verdict(&edited), DocumentSignatureVerdict::CertificationBroken);
}

#[test]
fn test_a_second_certification_is_refused() {
    let certified = certify(&form(), DocMdpPermission::FormFill);
    let again = sign_pdf_bytes_targeted(
        &certified,
        &credentials(),
        SignOptions::default(),
        &SignTarget::new().certified(DocMdpPermission::FormFill),
    );
    assert!(again.is_err(), "a document has one certification signature");
}

#[test]
fn test_a_certification_after_another_signature_is_refused() {
    let signed = sign_pdf_bytes(&form(), &credentials(), SignOptions::default()).expect("sign");
    let late = sign_pdf_bytes_targeted(
        &signed,
        &credentials(),
        SignOptions::default(),
        &SignTarget::new().certified(DocMdpPermission::FormFill),
    );
    assert!(late.is_err(), "a certification signature is the first signature");
}

#[test]
fn test_a_permission_outside_one_to_three_is_an_error_not_a_default() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Perms << /DocMDP 4 0 R >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_string(),
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
         /ByteRange [0 1 2 3] /Contents <00> \
         /Reference [<< /Type /SigRef /TransformMethod /DocMDP \
         /TransformParams << /Type /TransformParams /P 4 /V /1.2 >> >>] >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert!(certification_permission(&doc).is_err());
}
