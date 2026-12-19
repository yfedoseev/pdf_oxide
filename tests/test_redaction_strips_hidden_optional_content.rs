//! A destructive redaction strips the page's hidden layers, as its options say.
//!
//! `RedactionOptions::optional_content` defaults to `OcgPolicy::StripHidden`,
//! documented as removing "OFF-by-default groups and their `BDC … EMC` spans
//! so a hidden layer cannot be toggled back on" — the classic redaction leak,
//! where content the viewer does not show is still in the file for anyone who
//! turns the layer on (ISO 32000-1:2008 §8.11). Nothing read the option. A
//! redacted page kept its hidden layer's text in the content stream, whatever
//! the policy said.

mod common;

use common::{obj, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::{OcgPolicy, RedactionOptions};
use pdf_oxide::PdfDocument;

/// A page with visible text and a hidden-by-default layer holding `HIDDEN`.
fn page_with_a_hidden_layer() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (Visible text) Tj ET\n\
        /OC /L1 BDC BT /F1 12 Tf 72 650 Td (HIDDEN) Tj ET EMC\n";
    let mut buf = b"%PDF-1.5\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R \
         /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /Properties << /L1 6 0 R >> >> >>",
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
    obj(&mut buf, &mut off, 6, "<< /Type /OCG /Name (Draft notes) >>");
    write_xref(&mut buf, &off);
    buf
}

fn redacted_content(options: RedactionOptions) -> String {
    let mut editor = DocumentEditor::from_bytes(page_with_a_hidden_layer()).expect("open");
    // A region nowhere near either line: the policy, not the region, decides.
    editor
        .add_redaction(0, [300.0, 100.0, 400.0, 150.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(options)
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    String::from_utf8_lossy(&doc.get_page_content_data(0).expect("content")).into_owned()
}

#[test]
fn test_default_policy_strips_the_hidden_layer() {
    let content = redacted_content(RedactionOptions::default());
    assert!(!content.contains("HIDDEN"), "{content}");
    assert!(content.contains("Visible text"), "{content}");
}

#[test]
fn test_keep_policy_keeps_the_hidden_layer() {
    let mut options = RedactionOptions::default();
    options.optional_content = OcgPolicy::Keep;
    assert!(redacted_content(options).contains("HIDDEN"));
}

/// `Flatten` keeps the default-visible content and discards the layer
/// configuration itself, so no reader can offer the layers again.
#[test]
fn test_flatten_policy_discards_the_layer_configuration() {
    let mut options = RedactionOptions::default();
    options.optional_content = OcgPolicy::Flatten;
    let mut editor = DocumentEditor::from_bytes(page_with_a_hidden_layer()).expect("open");
    editor
        .add_redaction(0, [300.0, 100.0, 400.0, 150.0], None)
        .expect("queue");
    editor
        .apply_redactions_destructive(options)
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let catalog = doc.catalog().expect("catalog");
    let catalog = catalog.as_dict().expect("dict");
    assert!(!catalog.contains_key("OCProperties"), "{catalog:?}");
    let content =
        String::from_utf8_lossy(&doc.get_page_content_data(0).expect("content")).into_owned();
    assert!(!content.contains("HIDDEN"));
}
