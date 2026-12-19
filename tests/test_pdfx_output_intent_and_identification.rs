//! PDF/X validation checks the output intent's profile, `/Trapped`, and the
//! XMP version identification the level requires.
//!
//! - ISO 15930-7 §6.2.3 (X-4) requires the output intent to embed its ICC
//!   profile as `/DestOutputProfile`; X-4p forbids that and names an external
//!   one with `/DestOutputProfileRef`; X-1a and X-3 need the embedded profile
//!   when the output condition is not a registered one (`Custom`). Any intent
//!   with `/S /GTS_PDFX` and an identifier passed.
//! - ISO 15930 §6.7.5: `/Trapped` is `/True` or `/False`; a missing one was a
//!   warning.
//! - ISO 15930-7 §6.7.2: X-4 is identified by `pdfxid:GTS_PDFXVersion` in the
//!   XMP; a missing or wrong one was a warning.

use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel, XErrorCode};
use pdf_oxide::PdfDocument;

/// A one-page document whose output intent carries `intent_extra`, whose
/// Info carries `info_extra`, with an XMP packet carrying `xmp_version` as
/// `pdfxid:GTS_PDFXVersion` when given.
fn document(intent_extra: &str, info_extra: &str, xmp_version: Option<&str>) -> Vec<u8> {
    let version = xmp_version
        .map(|v| format!("<pdfxid:GTS_PDFXVersion>{v}</pdfxid:GTS_PDFXVersion>"))
        .unwrap_or_default();
    let xmp = format!(
        "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\
         <x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF \
         xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\
         <rdf:Description rdf:about=\"\" xmlns:pdfxid=\"http://www.npes.org/pdfx/ns/id/\">\
         {version}</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 6 0 R /OutputIntents [5 0 R] >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /TrimBox [0 0 200 200] >>"
            .to_string(),
        format!("<< /GTS_PDFXVersion (PDF/X-4) /Title (T) {info_extra} >>"),
        format!(
            "<< /Type /OutputIntent /S /GTS_PDFX /OutputConditionIdentifier (Custom) \
             {intent_extra} >>"
        ),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        ),
        "<< /N 4 /Length 0 >>\nstream\n\nendstream".to_string(),
    ];
    let mut pdf = b"%PDF-1.6\n".to_vec();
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
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn errors(pdf: Vec<u8>, level: PdfXLevel) -> Vec<XErrorCode> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    validate_pdf_x(&doc, level)
        .expect("validate")
        .errors
        .into_iter()
        .map(|e| e.code)
        .filter(|c| {
            matches!(
                c,
                XErrorCode::IccProfileMissing
                    | XErrorCode::OutputIntentInvalid
                    | XErrorCode::TrappedKeyMissing
                    | XErrorCode::XmpMetadataInvalid
            )
        })
        .collect()
}

const PROFILE: &str = "/DestOutputProfile 7 0 R";

#[test]
fn test_a_conforming_x4_intent_passes() {
    let pdf = document(PROFILE, "/Trapped /False", Some("PDF/X-4"));
    assert_eq!(errors(pdf, PdfXLevel::X4), []);
}

#[test]
fn test_an_x4_intent_without_its_profile_is_an_error() {
    let pdf = document("", "/Trapped /False", Some("PDF/X-4"));
    assert_eq!(errors(pdf, PdfXLevel::X4), [XErrorCode::IccProfileMissing]);
}

#[test]
fn test_an_x4p_intent_embedding_its_profile_is_an_error() {
    let pdf = document(PROFILE, "/Trapped /False", Some("PDF/X-4p"));
    assert_eq!(errors(pdf, PdfXLevel::X4p), [XErrorCode::OutputIntentInvalid]);
}

#[test]
fn test_a_missing_or_unknown_trapped_is_an_error() {
    let pdf = document(PROFILE, "", Some("PDF/X-4"));
    assert_eq!(errors(pdf, PdfXLevel::X4), [XErrorCode::TrappedKeyMissing]);
    let pdf = document(PROFILE, "/Trapped /Unknown", Some("PDF/X-4"));
    assert_eq!(errors(pdf, PdfXLevel::X4), [XErrorCode::TrappedKeyMissing]);
}

#[test]
fn test_an_x4_without_its_xmp_version_is_an_error() {
    let pdf = document(PROFILE, "/Trapped /False", None);
    assert_eq!(errors(pdf, PdfXLevel::X4), [XErrorCode::XmpMetadataInvalid]);
}
