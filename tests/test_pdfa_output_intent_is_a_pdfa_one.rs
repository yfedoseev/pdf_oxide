//! PDF/A conversion and validation need a PDF/A output intent, not just any.
//!
//! ISO 19005-2 §6.2.3: the output intent a PDF/A file carries has `/S
//! /GTS_PDFA1` and embeds its ICC profile, and where several intents embed a
//! profile they embed the same one. The converter kept any `/OutputIntents`
//! it found — a PDF/X file's `GTS_PDFX` intent — and the validator took the
//! key's presence as enough. A document drawn only in DeviceCMYK, given no
//! intent, was given an sRGB one, which describes its device colours wrongly.

use pdf_oxide::compliance::{convert_to_pdf_a, ErrorCode, PdfALevel, PdfAValidator};
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// A one-page document drawing `content`, whose catalog carries
/// `catalog_extra`; object 5 is a four-channel ICC profile stream.
fn document(catalog_extra: &str, content: &str) -> Vec<u8> {
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /N 4 /Length 0 >>\nstream\n\nendstream".to_string(),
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

const PDFX_INTENT: &str = "/OutputIntents [<< /Type /OutputIntent /S /GTS_PDFX \
     /OutputConditionIdentifier (FOGRA39) /DestOutputProfile 5 0 R >>]";
const CMYK_PAINT: &str = "0 0 0 1 k 0 0 10 10 re f";

/// The `(/S, /DestOutputProfile)` of each output intent in `doc`.
fn intents(doc: &PdfDocument) -> Vec<(String, Option<Object>)> {
    let catalog = doc.catalog().expect("catalog");
    let Some(Object::Array(list)) = catalog
        .as_dict()
        .and_then(|d| d.get("OutputIntents"))
        .cloned()
    else {
        return Vec::new();
    };
    list.iter()
        .filter_map(|i| match i {
            Object::Reference(r) => doc.load_object(*r).ok(),
            other => Some(other.clone()),
        })
        .filter_map(|i| i.as_dict().cloned())
        .map(|d| {
            let s = d
                .get("S")
                .and_then(|s| s.as_name())
                .unwrap_or("")
                .to_string();
            (s, d.get("DestOutputProfile").cloned())
        })
        .collect()
}

#[test]
fn test_validation_needs_a_pdfa_intent() {
    let doc = PdfDocument::from_bytes(document(PDFX_INTENT, CMYK_PAINT)).expect("open");
    let result = PdfAValidator::new()
        .validate(&doc, PdfALevel::A2b)
        .expect("validate");
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.code == ErrorCode::MissingOutputIntent),
        "a GTS_PDFX intent alone was accepted: {:?}",
        result.errors.iter().map(|e| e.code).collect::<Vec<_>>()
    );
}

#[test]
fn test_conversion_adds_a_pdfa_intent_sharing_the_existing_profile() {
    let mut doc = PdfDocument::from_bytes(document(PDFX_INTENT, CMYK_PAINT)).expect("open");
    convert_to_pdf_a(&mut doc, PdfALevel::A2b).expect("convert");
    let found = intents(&doc);
    let pdfx = found
        .iter()
        .find(|(s, _)| s == "GTS_PDFX")
        .expect("PDF/X intent kept");
    let pdfa = found
        .iter()
        .find(|(s, _)| s == "GTS_PDFA1")
        .expect("PDF/A intent added");
    assert!(pdfa.1.is_some() && pdfa.1 == pdfx.1, "profiles differ: {found:?}");
}

#[test]
fn test_a_cmyk_only_document_is_not_given_an_srgb_intent() {
    let mut doc = PdfDocument::from_bytes(document("", CMYK_PAINT)).expect("open");
    let result = convert_to_pdf_a(&mut doc, PdfALevel::A2b).expect("convert");
    assert!(intents(&doc).is_empty(), "an intent was invented: {:?}", intents(&doc));
    assert!(
        result
            .errors
            .iter()
            .any(|e| e.error_code == ErrorCode::MissingOutputIntent),
        "the missing CMYK profile went unreported"
    );
}
