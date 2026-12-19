//! `remove_javascript` scrubs JavaScript wherever an action carries it.
//!
//! The scrub removed the catalog `/OpenAction` and `/AA`, `/Names/JavaScript`,
//! page and annotation `/AA`, and an annotation `/A` that was itself
//! JavaScript. A parent form field's `/AA`, an outline item's `/A`, and a
//! JavaScript action reached through `/Next` (ISO 32000-1:2008 §12.6.2) were
//! not looked at, and survived a save that reported JavaScript scrubbed.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::{PdfDocument, RedactionOptions};

const JS: &str = "<< /S /JavaScript /JS (app.alert\\(1\\)) >>";

/// Objects 1–3 are the catalog, the page tree and the one page; `extra` are
/// numbered from 4.
fn pdf(catalog_extra: &str, page_extra: &str, extra: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} >>"),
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

/// Whether any object in the file is, or holds, an action of type `kind`.
fn holds_action(doc: &PdfDocument, kind: &str) -> bool {
    fn walk(o: &Object, kind: &str) -> bool {
        match o {
            Object::Dictionary(d) => {
                d.get("S").and_then(|s| s.as_name()) == Some(kind)
                    || d.values().any(|v| walk(v, kind))
            },
            Object::Array(a) => a.iter().any(|v| walk(v, kind)),
            Object::Stream { dict, .. } => walk(&Object::Dictionary(dict.clone()), kind),
            _ => false,
        }
    }
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(|s| s.as_integer())
        .unwrap_or(0) as u32;
    (1..size).any(|id| {
        doc.load_object(ObjectRef::new(id, 0))
            .is_ok_and(|o| walk(&o, kind))
    })
}

fn sanitized(bytes: Vec<u8>) -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(bytes).unwrap();
    editor
        .sanitize_document(RedactionOptions::default())
        .unwrap();
    PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap()
}

#[test]
fn test_remove_javascript_reaches_fields_outlines_and_next_chains() {
    let link =
        |action: &str| format!("<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A {action} >>");
    let cases = [
        (
            "form field /AA",
            pdf(
                "/AcroForm << /Fields [4 0 R] >>",
                "/Annots [5 0 R]",
                &[
                    format!("<< /FT /Tx /T (f) /AA << /K {JS} >> /Kids [5 0 R] >>"),
                    "<< /Type /Annot /Subtype /Widget /Parent 4 0 R /Rect [0 0 10 10] /P 3 0 R >>"
                        .to_string(),
                ],
            ),
        ),
        (
            "outline item /A",
            pdf(
                "/Outlines 4 0 R",
                "",
                &[
                    "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 1 >>".to_string(),
                    format!("<< /Title (t) /Parent 4 0 R /A {JS} >>"),
                ],
            ),
        ),
        (
            "/Next array after a link",
            pdf(
                "",
                "/Annots [4 0 R]",
                &[link(&format!(
                    "<< /S /URI /URI (https://example.com) /Next [{JS}] >>"
                ))],
            ),
        ),
    ];
    let survived: Vec<_> = cases
        .into_iter()
        .filter(|(_, bytes)| holds_action(&sanitized(bytes.clone()), "JavaScript"))
        .map(|(name, _)| name)
        .collect();
    assert!(survived.is_empty(), "JavaScript survived the scrub: {survived:?}");
}

/// **The control.** A link whose action is not JavaScript keeps it.
#[test]
fn test_a_link_that_is_not_javascript_keeps_its_action() {
    let doc = sanitized(pdf(
        "",
        "/Annots [4 0 R]",
        &["<< /Type /Annot /Subtype /Link /Rect [0 0 10 10] /A << /S /URI /URI (https://example.com) >> >>"
            .to_string()],
    ));
    assert!(holds_action(&doc, "URI"));
}
