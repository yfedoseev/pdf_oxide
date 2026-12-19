//! A full-page scan painted through a Form XObject, or as an inline image, is
//! a scanned page.
//!
//! Scanner and OCR tools often paint each page's scan inside a Form XObject
//! (`/Fm0 Do`, whose stream does `/Im0 Do`), or as one inline image. The
//! classifier measured image coverage from the page's direct image XObjects
//! only, so both cases covered nothing and the page classified as Empty — the
//! caller was told there was nothing on it, and it was never OCR'd.

use pdf_oxide::extractors::auto::PageKind;
use pdf_oxide::PdfDocument;

fn pdf(page_extra: &str, content: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {page_extra} >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend_from_slice(extra);
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// A 1-bit fax scan (CCITT, K -1), its data zeros.
fn scan_image() -> String {
    let data = "\0\0\0\0\0\0\0\0";
    format!(
        "<< /Type /XObject /Subtype /Image /Width 1700 /Height 2200 /ColorSpace /DeviceGray \
         /BitsPerComponent 1 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns 1700 /Rows 2200 >> \
         /Length {} >>\nstream\n{data}\nendstream",
        data.len()
    )
}

fn kind(bytes: Vec<u8>) -> PageKind {
    PdfDocument::from_bytes(bytes)
        .unwrap()
        .classify_document()
        .unwrap()
        .pages[0]
}

#[test]
fn test_a_scan_inside_a_form_xobject_is_scanned() {
    let form = "q 612 0 0 792 0 0 cm /Im0 Do Q";
    let bytes = pdf(
        "/Resources << /XObject << /Fm0 5 0 R >> >>",
        "q /Fm0 Do Q",
        &[
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /XObject << /Im0 6 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
                form.len()
            ),
            scan_image(),
        ],
    );
    assert_eq!(kind(bytes), PageKind::Scanned);
}

/// The form's `/Matrix` places its content: a form drawing its image in a
/// 1 x 1 unit square, scaled to the page by its matrix, still covers the page.
#[test]
fn test_a_form_matrix_scales_the_scan_it_holds() {
    let form = "/Im0 Do";
    let bytes = pdf(
        "/Resources << /XObject << /Fm0 5 0 R >> >>",
        "/Fm0 Do",
        &[
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Matrix [612 0 0 792 0 0] \
                 /Resources << /XObject << /Im0 6 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
                form.len()
            ),
            scan_image(),
        ],
    );
    assert_eq!(kind(bytes), PageKind::Scanned);
}

#[test]
fn test_a_full_page_inline_image_is_scanned() {
    let content = "q 612 0 0 792 0 0 cm BI /W 8 /H 8 /CS /G /BPC 8 ID \
                   AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA EI Q";
    assert_eq!(kind(pdf("", content, &[])), PageKind::Scanned);
}

/// **The control.** A page with nothing drawn is empty.
#[test]
fn test_a_blank_page_is_empty() {
    assert_eq!(kind(pdf("", "", &[])), PageKind::Empty);
}
