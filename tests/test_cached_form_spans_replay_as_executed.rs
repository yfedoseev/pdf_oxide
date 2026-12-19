//! A form XObject's text comes out the same whether the form was executed or
//! served from the per-document form-span cache.
//!
//! The cache keys a form's spans by the form and the CTM it is drawn under. A
//! second page drawing the same form under the same CTM is served the stored
//! spans instead of executing the form — and they carried what was stamped on
//! them the first time: their place in reading order (numbered where the form
//! was first drawn, possibly on another page) and the context the form
//! inherited there, such as being drawn inside an `/Artifact` sequence. So a
//! page's text depended on which page had been read first.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// Page 0 draws form X at the top of its stream, inside `/Artifact` when
/// `first_as_artifact`. Page 1 draws two lines of its own, then X under the
/// same CTM, then a closing line.
fn document(first_as_artifact: bool) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 10];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    for (id, content) in [(3, 5), (4, 6)] {
        obj(
            &mut buf,
            &mut off,
            id,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] \
                 /Resources << /Font << /F1 7 0 R >> /XObject << /Fx 8 0 R >> >> \
                 /Contents {content} 0 R >>"
            ),
        );
    }
    let first: &[u8] = if first_as_artifact {
        b"/Artifact BMC /Fx Do EMC\nBT /F1 12 Tf 20 60 Td (Page one closing) Tj ET"
    } else {
        b"/Fx Do\nBT /F1 12 Tf 20 60 Td (Page one closing) Tj ET"
    };
    stream(&mut buf, &mut off, 5, first);
    stream(
        &mut buf,
        &mut off,
        6,
        b"BT /F1 12 Tf 20 360 Td (Alpha first line) Tj ET\n\
          BT /F1 12 Tf 20 340 Td (Bravo second line) Tj ET\n\
          /Fx Do\n\
          BT /F1 12 Tf 20 60 Td (Delta closing line) Tj ET",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let form = b"BT /F1 12 Tf 20 200 Td (Charlie from the form) Tj ET";
    off[8] = buf.len();
    buf.extend_from_slice(
        format!(
            "8 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 400 400] \
             /Resources << /Font << /F1 7 0 R >> >> /Length {} >>\nstream\n",
            form.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(form);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn spans_of_page_two(bytes: Vec<u8>, read_page_one_first: bool) -> Vec<String> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    if read_page_one_first {
        let _ = doc.extract_spans(0);
    }
    doc.extract_spans(1)
        .expect("spans")
        .iter()
        .map(|s| format!("{} seq={} artifact={:?}", s.text, s.sequence, s.artifact_type))
        .collect()
}

#[test]
fn test_cached_form_spans_keep_their_place_in_reading_order() {
    let fresh = spans_of_page_two(document(false), false);
    let warm = spans_of_page_two(document(false), true);
    assert_eq!(warm, fresh, "page 2 read after page 1 differs from page 2 read alone");
}

#[test]
fn test_cached_form_spans_do_not_carry_another_callers_artifact_context() {
    let fresh = spans_of_page_two(document(true), false);
    let warm = spans_of_page_two(document(true), true);
    assert_eq!(warm, fresh, "page 2 read after page 1 differs from page 2 read alone");
    let text = PdfDocument::from_bytes(document(true))
        .and_then(|d| {
            let _ = d.extract_text(0);
            d.extract_text(1)
        })
        .expect("text");
    assert!(text.contains("Charlie from the form"), "{text:?}");
}
