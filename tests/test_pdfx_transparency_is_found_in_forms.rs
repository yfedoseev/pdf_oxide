//! PDF/X validation finds transparency inside form XObjects and behind an
//! indirect page `/Group`.
//!
//! PDF/X-1a and X-3 forbid transparency (ISO 15930-4/-6 §6.3). The validator
//! read the page `/Group` only as a direct dictionary and swept only the page's
//! own ExtGState resources, so a transparency group or soft mask one form
//! XObject deep, or a `/Group` given by reference, passed.

use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel, XErrorCode};
use pdf_oxide::PdfDocument;

/// A page with `page_extra` entries whose resources hold form XObject 5,
/// which holds `form_resources`; object 6 is a spare dictionary.
fn page(page_extra: &str, form_resources: &str, spare: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /TrimBox [0 0 200 200] \
             /Contents 4 0 R /Resources << /XObject << /Fm0 5 0 R >> >> {page_extra} >>"
        ),
        "<< /Length 7 >>\nstream\n/Fm0 Do\nendstream".to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources {form_resources} \
             /Length 0 >>\nstream\n\nendstream"
        ),
        spare.to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

fn transparency_errors(pdf: Vec<u8>) -> Vec<XErrorCode> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    validate_pdf_x(&doc, PdfXLevel::X1a2003)
        .expect("validate")
        .errors
        .into_iter()
        .map(|e| e.code)
        .filter(|c| {
            matches!(
                c,
                XErrorCode::TransparencyNotAllowed
                    | XErrorCode::SMaskNotAllowed
                    | XErrorCode::BlendModeNotAllowed
            )
        })
        .collect()
}

#[test]
fn test_a_soft_mask_inside_a_form_is_found() {
    let errors = transparency_errors(page(
        "",
        "<< /ExtGState << /GS0 << /SMask << /S /Luminosity /G 5 0 R >> >> >> >>",
        "<< >>",
    ));
    assert_eq!(errors, [XErrorCode::SMaskNotAllowed]);
}

#[test]
fn test_an_indirect_page_group_is_found() {
    let errors = transparency_errors(page("/Group 6 0 R", "<< >>", "<< /S /Transparency >>"));
    assert_eq!(errors, [XErrorCode::TransparencyNotAllowed]);
}

#[test]
fn test_an_opaque_page_passes() {
    assert_eq!(transparency_errors(page("", "<< >>", "<< >>")), []);
}
