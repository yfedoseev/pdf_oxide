//! Object streams need PDF 1.5. An incremental update of an older document
//! declares 1.5 in the catalog's /Version (§7.7.2), a change no DocMDP
//! certification permits (§12.8.2.2), so on a certified document of an
//! older version the update is refused rather than written to break the
//! certification.
#![cfg(feature = "signatures")]

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::signatures::{
    sign_pdf_bytes_targeted, DocMdpPermission, SignOptions, SignTarget, SigningCredentials,
};

/// A one-page form of `version`: catalog 1, pages 2, page 3, content 4,
/// text field 5.
fn form(version: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Annots [5 0 R] >>",
        "<< /Length 11 >>\nstream\n0 0 m 1 1 l\nendstream",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (before) /Rect [10 10 100 30] \
         /P 3 0 R >>",
    ];
    let mut pdf = format!("%PDF-{version}\n").into_bytes();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn certified(version: &str) -> Vec<u8> {
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12");
    sign_pdf_bytes_targeted(
        &form(version),
        &credentials,
        SignOptions::default(),
        &SignTarget::new().certified(DocMdpPermission::FormFill),
    )
    .expect("certify")
}

fn fill_and_save(version: &str) -> pdf_oxide::Result<Vec<u8>> {
    let mut editor = DocumentEditor::from_bytes(certified(version)).expect("editor");
    editor
        .set_form_field_value("Name", FormFieldValue::Text("after".into()))
        .expect("a form fill is permitted");
    editor.save_to_bytes_with_options(SaveOptions {
        object_streams: true,
        ..SaveOptions::incremental()
    })
}

#[test]
fn test_a_certified_older_document_refuses_an_object_stream_update() {
    let err = fill_and_save("1.4").expect_err("the catalog would change");
    assert!(matches!(err, pdf_oxide::Error::InvalidOperation(_)), "{err:?}");
}

#[test]
fn test_a_certified_document_of_one_point_five_takes_an_object_stream_update() {
    let bytes = fill_and_save("1.7").expect("no catalog change is needed");
    assert!(bytes.windows(7).any(|w| w == b"/ObjStm"));
}
