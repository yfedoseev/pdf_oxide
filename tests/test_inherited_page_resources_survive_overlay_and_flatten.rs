//! `/Resources` is inheritable, and a page's own entry replaces the
//! inherited one (ISO 32000-1 §7.7.3.4, Table 30). A redaction overlay or a
//! flattened appearance added to a page that inherits its resources must be
//! merged into the inherited ones, or the fonts the rest of the page uses no
//! longer resolve.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::object::Object;
use pdf_oxide::{PdfDocument, RedactionOptions};

/// One page with no `/Resources` of its own: `/Pages` holds `/Font /F1`.
/// `KEEPWORD` is drawn at the bottom, `GONE` at the top; `annot` is the
/// page's one annotation (object 6), `form` the catalog's `/AcroForm` entry.
fn page(annot: &str, form: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, &format!("<< /Type /Catalog /Pages 2 0 R {form} >>"));
    obj(
        &mut buf,
        &mut off,
        2,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Annots [6 0 R] >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 12 Tf 72 100 Td (KEEPWORD) Tj ET BT /F1 12 Tf 72 700 Td (GONE) Tj ET",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, annot);
    // Object 7: the annotation's appearance, a form XObject.
    let appearance = b"0 0 1 rg 0 0 20 20 re f";
    off[7] = buf.len();
    buf.extend_from_slice(
        format!(
            "7 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] /Length {} >>\nstream\n",
            appearance.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(appearance);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn effective_fonts(doc: &PdfDocument) -> Vec<String> {
    let resolve = |o: &Object| match o {
        Object::Reference(r) => doc.load_object(*r).expect("resolve"),
        other => other.clone(),
    };
    let mut node = doc.get_page(0).expect("page");
    for _ in 0..8 {
        let dict = node.as_dict().expect("a dictionary").clone();
        if let Some(res) = dict.get("Resources") {
            let res = resolve(res);
            return match res.as_dict().and_then(|r| r.get("Font")) {
                Some(fonts) => {
                    let fonts = resolve(fonts);
                    let mut names: Vec<String> = fonts
                        .as_dict()
                        .map(|f| f.keys().cloned().collect())
                        .unwrap_or_default();
                    names.sort();
                    names
                },
                None => Vec::new(),
            };
        }
        match dict.get("Parent") {
            Some(p) => node = resolve(p),
            None => break,
        }
    }
    Vec::new()
}

fn check(saved: Vec<u8>) {
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let fonts = effective_fonts(&doc);
    assert!(
        fonts.iter().any(|f| f == "F1"),
        "the page's content names /F1, which no longer resolves: {fonts:?}"
    );
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("KEEPWORD"), "{text:?}");
}

#[test]
fn test_redaction_overlay_keeps_inherited_fonts() {
    let mut editor = DocumentEditor::from_bytes(page(
        "<< /Type /Annot /Subtype /Redact /Rect [60 690 300 720] /IC [0 0 0] \
         /OverlayText (WITHHELD) /DA (/Helv 12 Tf 1 1 1 rg) >>",
        "",
    ))
    .expect("open");
    editor.apply_all_redactions().expect("mark");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    check(
        editor
            .save_to_bytes_with_options(SaveOptions::full_rewrite())
            .expect("save"),
    );
}

#[test]
fn test_flattening_annotation_keeps_inherited_fonts() {
    let mut editor = DocumentEditor::from_bytes(page(
        "<< /Type /Annot /Subtype /Square /Rect [400 400 420 420] /AP << /N 7 0 R >> >>",
        "",
    ))
    .expect("open");
    editor.flatten_page_annotations(0).expect("flatten");
    check(editor.save_to_bytes().expect("save"));
}

#[test]
fn test_flattening_form_keeps_inherited_fonts() {
    let mut editor = DocumentEditor::from_bytes(page(
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (x) /P 3 0 R \
         /Rect [400 400 420 420] /AP << /N 7 0 R >> >>",
        "/AcroForm << /Fields [6 0 R] >>",
    ))
    .expect("open");
    editor.flatten_forms().expect("flatten");
    check(editor.save_to_bytes().expect("save"));
}
