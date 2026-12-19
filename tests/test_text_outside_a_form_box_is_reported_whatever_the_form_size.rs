//! Text a form draws outside its `/BBox` is text a viewer clips (ISO 32000-1
//! Table 95, §8.10.1); the text, Markdown and HTML leave it out and say so,
//! for a form of any size, and the characters keep it, flagged as clipped.

mod common;

use common::{obj, stream};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn page(bbox: &str) -> PdfDocument {
    let form = b"BT /F1 12 Tf 50 100 Td (Inside) Tj ET BT /F1 12 Tf 400 700 Td (Outside) Tj ET";
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /XObject << /Fm1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"/Fm1 Do");
    off[5] = buf.len();
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XObject /Subtype /Form /BBox {bbox} \
             /Resources << /Font << /F1 6 0 R >> >> /Length {} >>\nstream\n",
            form.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(form);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", off.len()).as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", off.len())
            .as_bytes(),
    );
    PdfDocument::from_bytes(buf).unwrap()
}

fn reported(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::Layout && w.message.contains("/BBox"))
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_text_outside_a_small_form_box_is_left_out_and_reported() {
    let doc = page("[0 0 300 300]");
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Inside") && !text.contains("Outside"), "{text}");
    let said = reported(&doc);
    assert!(
        said.iter()
            .any(|m| m.contains("7 characters") && m.contains("left out")),
        "{said:?}"
    );
}

#[test]
fn test_text_outside_a_page_sized_form_box_is_left_out_and_reported() {
    let doc = page("[0 0 580 600]");
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Inside") && !text.contains("Outside"), "{text}");
    let said = reported(&doc);
    assert!(
        said.iter()
            .any(|m| m.contains("7 characters") && m.contains("left out")),
        "{said:?}"
    );
}

/// Writes a form XObject object with the given dictionary extras and stream.
fn form_object(buf: &mut Vec<u8>, off: &mut [usize], id: usize, extras: &str, content: &[u8]) {
    off[id] = buf.len();
    buf.extend_from_slice(
        format!(
            "{id} 0 obj\n<< /Type /XObject /Subtype /Form {extras} /Length {} >>\nstream\n",
            content.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
}

/// A page drawing `page_content`; form 5 (page-sized box) draws form 6 (also
/// page-sized) which shows text outside both boxes.
fn nested_page(page_content: &[u8]) -> PdfDocument {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /XObject << /Fm1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, page_content);
    form_object(
        &mut buf,
        &mut off,
        5,
        "/BBox [0 0 580 600] /Resources << /XObject << /Fm2 6 0 R >> >>",
        b"/Fm2 Do",
    );
    form_object(
        &mut buf,
        &mut off,
        6,
        "/BBox [0 0 580 600] /Resources << /Font << /F1 7 0 R >> >>",
        b"BT /F1 12 Tf 50 100 Td (Inside) Tj ET BT /F1 12 Tf 400 700 Td (Outside) Tj ET",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", off.len()).as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", off.len())
            .as_bytes(),
    );
    PdfDocument::from_bytes(buf).unwrap()
}

#[test]
fn test_text_outside_nested_form_boxes_is_counted_once() {
    let doc = nested_page(b"/Fm1 Do");
    let _ = doc.extract_text(0).unwrap();
    let said = reported(&doc);
    assert_eq!(said.len(), 1, "{said:?}");
    assert!(said[0].contains("7 characters"), "{said:?}");
}

#[test]
fn test_a_form_drawn_twice_is_reported_once() {
    let doc = nested_page(b"/Fm1 Do /Fm1 Do");
    let _ = doc.extract_text(0).unwrap();
    assert_eq!(reported(&doc).len(), 1, "{:?}", reported(&doc));
}

#[test]
fn test_characters_outside_a_form_box_are_reported_by_the_character_path() {
    let doc = page("[0 0 300 300]");
    let chars = doc.extract_chars(0).unwrap();
    assert!(
        chars.iter().filter(|c| c.char == 'O').all(|c| c.clipped)
            && chars.iter().any(|c| c.char == 'O'),
        "the clipped text is kept, flagged as clipped"
    );
    let said = reported(&doc);
    assert!(said.iter().any(|m| m.contains("7 characters")), "{said:?}");
}

#[test]
fn test_a_form_box_that_holds_all_its_text_reports_nothing() {
    let doc = page("[0 0 612 792]");
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Inside") && text.contains("Outside"), "{text}");
    assert!(reported(&doc).is_empty());
}
