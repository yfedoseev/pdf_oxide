//! Destructive redaction does not report success over content it did not
//! remove: a form XObject or an inline image drawn inside the region.
//!
//! The engine prunes glyphs from the page's content stream and refuses what
//! it cannot remove — an image or a painted path in the region. A `Do` it
//! took for an image on the unit square under the CTM, which is where an
//! image is drawn (ISO 32000-1:2008 §8.9.4) but not where a form is: a form
//! XObject paints its own content stream inside its `/BBox`, mapped by its
//! `/Matrix` and the CTM (§8.10.1). A form drawing `SECRET` into the region
//! was therefore judged to sit at the page origin, the redaction returned
//! `Ok`, and the form's stream — untouched — kept the text. An inline image
//! (`BI … ID … EI`, §8.9.7) was not examined at all.
//!
//! Until those are removed they are refused, and the file keeps nothing the
//! caller was told is gone.

mod common;

use common::{obj, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;

fn page_with(content: &[u8], extra_resources: &str, extra: &[(usize, Vec<u8>)]) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6 + extra.len()];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> {extra_resources} >> >>"
        ),
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for (id, body) in extra {
        off[*id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    }
    write_xref(&mut buf, &off);
    buf
}

/// Either the redaction is refused, or the saved file no longer holds `secret`.
fn redaction_does_not_leave(bytes: Vec<u8>, region: [f32; 4], secret: &[u8]) {
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    editor.add_redaction(0, region, None).expect("queue");
    match editor.apply_redactions_destructive(RedactionOptions::default()) {
        Err(_) => {},
        Ok(_) => {
            let out = editor.save_to_bytes().expect("save");
            let decoded = pdf_oxide::PdfDocument::from_bytes(out.clone())
                .and_then(|d| d.extract_text(0))
                .unwrap_or_default();
            assert!(
                !out.windows(secret.len()).any(|w| w == secret)
                    && !decoded
                        .as_bytes()
                        .windows(secret.len())
                        .any(|w| w == secret),
                "redaction reported success and the content is still in the file"
            );
        },
    }
}

/// A page that draws a form whose `/Matrix` entry is `matrix`, with a number
/// of it in object 7.
fn page_with_a_form(matrix: &str) -> Vec<u8> {
    let form_body = b"BT /F1 12 Tf 10 20 Td (SECRET) Tj ET";
    let form = [
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 200 50] /Matrix {matrix} \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n",
            form_body.len()
        )
        .into_bytes(),
        form_body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat();
    page_with(b"/Fm1 Do", "/XObject << /Fm1 6 0 R >>", &[(6, form), (7, b"600".to_vec())])
}

#[test]
fn test_form_xobject_text_in_the_region_is_not_left_behind() {
    // The matrix may hold a number as an object of its own (§7.3.10); one
    // without six numbers does not say where the form is.
    for matrix in ["[1 0 0 1 72 600]", "[1 0 0 1 72 7 0 R]", "[1 0 0 1 72]"] {
        let bytes = page_with_a_form(matrix);
        redaction_does_not_leave(bytes, [60.0, 590.0, 300.0, 660.0], b"SECRET");
    }
}

/// A form is where its `/Matrix` and `/BBox` place it: a region elsewhere on
/// the page is redacted, and the form is left as it is.
#[test]
fn test_a_form_outside_the_region_is_kept() {
    let mut editor =
        DocumentEditor::from_bytes(page_with_a_form("[1 0 0 1 72 600]")).expect("open");
    editor
        .add_redaction(0, [60.0, 100.0, 300.0, 500.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("nothing is in the region");
    let saved = editor.save_to_bytes().expect("save");
    let text = pdf_oxide::PdfDocument::from_bytes(saved)
        .and_then(|doc| doc.extract_text(0))
        .expect("the page");
    assert_eq!(text.trim(), "SECRET");
}

#[test]
fn test_inline_image_in_the_region_is_not_left_behind() {
    // A one-sample image; its sample byte 0x5A ('Z') is the "secret".
    let content = b"q 100 0 0 100 72 600 cm BI /W 1 /H 1 /CS /G /BPC 8 ID Z EI Q";
    let bytes = page_with(content, "", &[]);
    let mut editor = DocumentEditor::from_bytes(bytes).expect("open");
    editor
        .add_redaction(0, [60.0, 590.0, 300.0, 720.0], None)
        .expect("queue");
    assert!(
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .is_err(),
        "an inline image inside the region was neither removed nor refused"
    );
}
