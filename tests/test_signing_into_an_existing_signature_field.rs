//! A document prepared for signing is signed into its own field, under the
//! constraints the field's author set.
//!
//! ISO 32000-1:2008 §12.7.4.5: a signature field's seed value dictionary
//! `/SV` (Table 234) constrains how it is signed, its `/Ff` bits making
//! entries required, and its lock dictionary `/Lock` (Table 233) names the
//! fields that stay as they are once it is signed; §12.8.2.4 records that in
//! a FieldMDP transform of the signature. The signer always added a second,
//! invisible field and left the prepared one empty, with a signature its seed
//! forbade and nothing locked.

#![cfg(feature = "signatures")]

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::signatures::{
    enumerate_signatures, sign_pdf_bytes_targeted, verify_all_signatures, DocumentSignatureVerdict,
    SignOptions, SignTarget, SignatureSubFilter, SigningCredentials,
};
use pdf_oxide::PdfDocument;

fn credentials() -> SigningCredentials {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
}

/// A page with a text field `Name` (object 6) and a signature field
/// `Approval` (object 5) carrying `extra` entries.
fn prepared(extra: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 7 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [5 0 R 6 0 R] >>".to_string(),
        "<< >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Approval) /Rect [0 0 0 0] \
             /P 3 0 R {extra} >>"
        ),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (x) /Rect [10 10 100 30] \
         /P 3 0 R >>"
            .to_string(),
        "<< /Fields [5 0 R 6 0 R] >>".to_string(),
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

fn sign_into(pdf: &[u8], opts: SignOptions, field: &str) -> pdf_oxide::error::Result<Vec<u8>> {
    sign_pdf_bytes_targeted(pdf, &credentials(), opts, &SignTarget::new().into_field(field))
}

fn cades() -> SignOptions {
    SignOptions {
        sub_filter: SignatureSubFilter::CadesDetached,
        ..Default::default()
    }
}

const SEED_SUBFILTER: &str = "/SV << /Type /SV /SubFilter [/ETSI.CAdES.detached] /Ff 2 >>";

#[test]
fn test_the_signature_goes_into_the_named_field_and_adds_no_second_one() {
    let signed = sign_into(&prepared(""), SignOptions::default(), "Approval").expect("sign");
    let doc = PdfDocument::from_bytes(signed.clone()).expect("open");
    assert_eq!(enumerate_signatures(&doc).expect("enumerate").len(), 1);
    let field = doc.load_object(ObjectRef::new(5, 0)).expect("the field");
    let value = field.as_dict().and_then(|d| d.get("V")).expect("/V");
    assert!(
        matches!(value, Object::Reference(_)),
        "the field holds the signature: {value:?}"
    );
    let form = doc.load_object(ObjectRef::new(7, 0)).expect("the form");
    let fields = form
        .as_dict()
        .and_then(|d| d.get("Fields"))
        .expect("/Fields");
    assert_eq!(fields.as_array().map(Vec::len), Some(2), "no field was added");
    assert_eq!(verify_all_signatures(&doc).expect("verify"), DocumentSignatureVerdict::Intact);
}

#[test]
fn test_a_field_that_does_not_exist_is_an_error() {
    assert!(sign_into(&prepared(""), SignOptions::default(), "Missing").is_err());
}

#[test]
fn test_a_field_that_is_not_a_signature_field_is_an_error() {
    assert!(sign_into(&prepared(""), SignOptions::default(), "Name").is_err());
}

#[test]
fn test_a_field_that_is_signed_cannot_be_signed_again() {
    let signed = sign_into(&prepared(""), SignOptions::default(), "Approval").expect("sign");
    assert!(sign_into(&signed, SignOptions::default(), "Approval").is_err());
}

#[test]
fn test_a_required_sub_filter_the_options_do_not_use_refuses_the_signing() {
    let pdf = prepared(SEED_SUBFILTER);
    let refused = sign_into(&pdf, SignOptions::default(), "Approval");
    assert!(refused.is_err(), "adbe.pkcs7.detached is not in the field's list");
    assert!(sign_into(&pdf, cades(), "Approval").is_ok());
}

#[test]
fn test_an_optional_sub_filter_is_a_recommendation() {
    let pdf = prepared("/SV << /SubFilter [/ETSI.CAdES.detached] /Ff 0 >>");
    assert!(sign_into(&pdf, SignOptions::default(), "Approval").is_ok());
}

#[test]
fn test_a_required_digest_method_the_options_do_not_use_refuses_the_signing() {
    let pdf = prepared("/SV << /DigestMethod [/SHA512] /Ff 64 >>");
    assert!(sign_into(&pdf, SignOptions::default(), "Approval").is_err());
}

#[test]
fn test_a_required_reason_must_be_one_of_the_listed_reasons() {
    let pdf = prepared("/SV << /Reasons [(Approved) (Reviewed)] /Ff 8 >>");
    assert!(sign_into(&pdf, SignOptions::default(), "Approval").is_err());
    let other = SignOptions {
        reason: Some("Because".into()),
        ..Default::default()
    };
    assert!(sign_into(&pdf, other, "Approval").is_err());
    let listed = SignOptions {
        reason: Some("Reviewed".into()),
        ..Default::default()
    };
    assert!(sign_into(&pdf, listed, "Approval").is_ok());
}

#[test]
fn test_a_required_constraint_the_signer_cannot_meet_refuses_the_signing() {
    let pdf = prepared("/SV << /AddRevInfo true /Ff 32 >>");
    assert!(sign_into(&pdf, SignOptions::default(), "Approval").is_err());
}

#[test]
fn test_the_lock_is_recorded_in_a_field_transform_of_the_signature() {
    let pdf = prepared("/Lock << /Type /SigFieldLock /Action /Include /Fields [(Name)] >>");
    let signed = sign_into(&pdf, SignOptions::default(), "Approval").expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("open");
    let field = doc.load_object(ObjectRef::new(5, 0)).expect("the field");
    let value = field
        .as_dict()
        .and_then(|d| d.get("V"))
        .expect("/V")
        .clone();
    let signature = doc.resolve_object(&value).expect("signature");
    let references = signature
        .as_dict()
        .and_then(|d| d.get("Reference"))
        .and_then(Object::as_array)
        .expect("/Reference");
    let transform = references
        .iter()
        .filter_map(Object::as_dict)
        .find(|d| d.get("TransformMethod").and_then(Object::as_name) == Some("FieldMDP"))
        .expect("a FieldMDP transform");
    let params = transform
        .get("TransformParams")
        .and_then(Object::as_dict)
        .expect("transform parameters");
    assert_eq!(params.get("Action").and_then(Object::as_name), Some("Include"));
    let names: Vec<&[u8]> = params
        .get("Fields")
        .and_then(Object::as_array)
        .expect("/Fields")
        .iter()
        .filter_map(Object::as_string)
        .collect();
    assert_eq!(names, [b"Name".as_slice()]);
    assert!(transform.contains_key("Data"), "Table 253 requires /Data for FieldMDP");
}

#[test]
fn test_a_seed_that_certifies_makes_the_signature_a_certification() {
    let pdf = prepared("/SV << /MDP << /P 2 >> >>");
    let signed = sign_into(&pdf, SignOptions::default(), "Approval").expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("open");
    assert_eq!(
        pdf_oxide::signatures::certification_permission(&doc).expect("read"),
        Some(pdf_oxide::signatures::DocMdpPermission::FormFill)
    );
}

/// Append an incremental update that replaces the given objects.
fn append_update(file: &[u8], objects: &[(u32, &str)]) -> Vec<u8> {
    let text = String::from_utf8_lossy(file).into_owned();
    let previous: usize = text[text.rfind("startxref").expect("startxref") + 9..]
        .split_whitespace()
        .next()
        .and_then(|n| n.parse().ok())
        .expect("previous xref offset");
    let size = text.rfind("/Size ").map_or(0, |at| {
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
        .max(size);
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

#[test]
fn test_a_lock_permission_does_not_make_the_signature_a_certification() {
    // The lock's own /P is the permission of the fields it locks, not a
    // DocMDP certification of the document.
    let pdf = prepared("/Lock << /Action /All /P 1 >>");
    let signed = sign_into(&pdf, SignOptions::default(), "Approval").expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("open");
    assert_eq!(pdf_oxide::signatures::certification_permission(&doc).expect("read"), None);
}

#[test]
fn test_a_locked_field_can_be_signed_after_another_signature() {
    let pdf = prepared("/Lock << /Action /All /P 2 >>");
    // A plain signature first, into a new field, then the locked one.
    let first = pdf_oxide::signatures::sign_pdf_bytes(&pdf, &credentials(), SignOptions::default())
        .expect("first signature");
    assert!(sign_into(&first, SignOptions::default(), "Approval").is_ok());
}

/// The text field `Name` (object 6) as an update writes it, with `entries`.
fn name_field(entries: &str) -> String {
    format!(
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) {entries} \
         /Rect [10 10 100 30] /P 3 0 R >>"
    )
}

/// The verdict on `prepared(lock)` signed into its `Approval` field and then
/// updated with `objects`.
fn verdict_after_update(lock: &str, objects: &[(u32, &str)]) -> DocumentSignatureVerdict {
    let signed = sign_into(&prepared(lock), SignOptions::default(), "Approval").expect("sign");
    let doc = PdfDocument::from_bytes(signed.clone()).expect("open");
    assert_eq!(verify_all_signatures(&doc).expect("verify"), DocumentSignatureVerdict::Intact);
    let doc = PdfDocument::from_bytes(append_update(&signed, objects)).expect("open");
    verify_all_signatures(&doc).expect("verify")
}

const LOCK_NAME: &str = "/Lock << /Action /Include /Fields [(Name)] >>";

#[test]
fn test_a_change_to_a_locked_field_after_its_signature_breaks_it() {
    // §12.8.2.4: FieldMDP detects "changes to the values of a list of form
    // fields"; a later value of a locked field is a change it forbids.
    let changed = name_field("/V (changed)");
    assert_eq!(
        verdict_after_update(LOCK_NAME, &[(6, &changed)]),
        DocumentSignatureVerdict::CertificationBroken
    );
}

#[test]
fn test_a_lock_on_all_fields_is_broken_by_a_change_to_any_of_them() {
    let changed = name_field("/V (changed)");
    assert_eq!(
        verdict_after_update("/Lock << /Action /All >>", &[(6, &changed)]),
        DocumentSignatureVerdict::CertificationBroken
    );
}

#[test]
fn test_a_change_to_a_field_the_lock_leaves_free_is_an_update_after_the_signature() {
    let changed = name_field("/V (changed)");
    let lock = "/Lock << /Action /Exclude /Fields [(Name)] >>";
    assert_eq!(verdict_after_update(lock, &[(6, &changed)]), DocumentSignatureVerdict::Modified);
}

#[test]
fn test_rewriting_a_locked_field_as_it_was_is_no_change_to_it() {
    let same = name_field("/V (x)");
    assert_eq!(
        verdict_after_update(LOCK_NAME, &[(6, &same)]),
        DocumentSignatureVerdict::Modified
    );
}

#[test]
fn test_a_new_appearance_on_a_locked_field_breaks_its_lock() {
    // The value is kept and the widget is given a drawing of another one.
    let shown = name_field("/V (x) /AP << /N 9 0 R >>");
    let drawing = "<< /Type /XObject /Subtype /Form /BBox [0 0 90 20] /Length 29 >>\n\
                   stream\nBT /Helv 12 Tf (other) Tj ET\n\nendstream";
    assert_eq!(
        verdict_after_update(LOCK_NAME, &[(6, &shown), (9, drawing)]),
        DocumentSignatureVerdict::CertificationBroken
    );
}

#[test]
fn test_removing_a_locked_field_from_the_form_breaks_its_lock() {
    assert_eq!(
        verdict_after_update(LOCK_NAME, &[(7, "<< /Fields [5 0 R] >>")]),
        DocumentSignatureVerdict::CertificationBroken
    );
}

#[test]
fn test_a_second_signature_after_a_field_lock_leaves_the_file_intact() {
    let signed = sign_into(&prepared(LOCK_NAME), SignOptions::default(), "Approval").expect("sign");
    let second =
        pdf_oxide::signatures::sign_pdf_bytes(&signed, &credentials(), SignOptions::default())
            .expect("second signature");
    let doc = PdfDocument::from_bytes(second).expect("open");
    assert_eq!(verify_all_signatures(&doc).expect("verify"), DocumentSignatureVerdict::Intact);
}
