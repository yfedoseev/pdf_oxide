//! A page whose resources name no font and no form XObject is written off as
//! image-only when its content shows no text. Text-showing operators outside
//! a `BT … ET` text object are malformed (ISO 32000-1 §9.4.1), but the
//! content parser still reads their strings; so such a page is read, and its
//! saved copy reads the same, whatever an XObject it names resolves to.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A one-page document drawing a 1×1 image, with `content` as its stream and
/// `/Im1` naming `extra` (an object body) as a second XObject.
fn document(content: &str, extra: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /Resources << /XObject << /Im0 4 0 R /Im1 6 0 R >> >> /Contents 5 0 R >>"
            .to_string(),
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length 1 >>\nstream\n\u{0}\nendstream"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        extra.to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn text_of(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("the document opens")
        .extract_text(0)
        .expect("the page reads")
}

fn saved(pdf: Vec<u8>) -> Vec<u8> {
    DocumentEditor::from_bytes(pdf)
        .expect("the editor opens it")
        .save_to_bytes()
        .expect("it saves")
}

const SHOWN_OUTSIDE: &str = "q 10 0 0 10 50 50 cm /Im0 Do Q 72 200 Td (Lantern guild) Tj";
const IMAGE_ONLY: &str = "q 10 0 0 10 50 50 cm /Im0 Do Q";

#[test]
fn test_text_shown_outside_a_text_object_on_an_image_page_is_read() {
    let image = "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8 /Length 1 >>\nstream\n\u{0}\nendstream";
    let text = text_of(document(SHOWN_OUTSIDE, image));
    assert!(text.contains("Lantern guild"), "the shown string is read: {text:?}");
}

#[test]
fn test_a_saved_copy_reads_as_the_original_when_an_xobject_is_null() {
    // A second XObject that resolves to null is not a form XObject; the
    // original and its saved copy read the page the same way.
    let pdf = document(SHOWN_OUTSIDE, "null");
    let before = text_of(pdf.clone());
    let after = text_of(saved(pdf));
    assert!(before.contains("Lantern guild"), "the original reads the string: {before:?}");
    assert_eq!(before, after, "the saved copy reads as the original does");
}

#[test]
fn test_an_image_only_page_still_reads_no_text() {
    let text = text_of(document(IMAGE_ONLY, "null"));
    assert!(text.trim().is_empty(), "an image-only page has no text: {text:?}");
}
