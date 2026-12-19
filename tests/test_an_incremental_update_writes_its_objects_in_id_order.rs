//! An incremental update writes its modified objects in id order.
//!
//! `DocumentEditor` keeps the objects it has modified in a `HashMap` by id
//! and wrote them to the update section by iterating it, so two saves of the
//! same edit appended the objects in two different orders — valid updates
//! both, every offset recorded in the new cross-reference section (ISO
//! 32000-1:2008 §7.5.6), but not the same bytes. Identical input producing
//! identical output is a property of the order chosen; the objects are
//! written in ascending id.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};

const FIELDS: usize = 8;

fn obj(buf: &mut Vec<u8>, offsets: &mut [usize], id: usize, body: &str) {
    offsets[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
    buf.extend_from_slice(body.as_bytes());
    buf.extend_from_slice(b"\nendobj\n");
}

/// A one-page form with eight text fields, each a merged field/widget.
fn form() -> Vec<u8> {
    let first_field = 6;
    let mut buf: Vec<u8> = Vec::new();
    let n = first_field + FIELDS;
    let mut off = vec![0usize; n];
    buf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");
    let refs: Vec<String> = (0..FIELDS)
        .map(|k| format!("{} 0 R", first_field + k))
        .collect();
    obj(
        &mut buf,
        &mut off,
        1,
        &format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{}] /DA (/Helv 0 Tf 0 g) \
             /DR << /Font << /Helv 4 0 R >> >> >> >>",
            refs.join(" ")
        ),
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Annots [{}] \
             /Resources << /Font << /Helv 4 0 R >> >> >>",
            refs.join(" ")
        ),
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let content = b"0 0 m 1 1 l S\n";
    off[5] = buf.len();
    buf.extend_from_slice(format!("5 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    for k in 0..FIELDS {
        let y = 700 - 30 * k;
        obj(
            &mut buf,
            &mut off,
            first_field + k,
            &format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (field{k}) /F 4 \
                 /Rect [72 {y} 300 {}] /P 3 0 R /DA (/Helv 10 Tf 0 g) >>",
                y + 20
            ),
        );
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for id in 1..n {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

/// The object numbers in the order they appear in `bytes`.
fn object_ids_in_order(bytes: &[u8]) -> Vec<u32> {
    let text = String::from_utf8_lossy(bytes);
    let mut ids = Vec::new();
    let mut pos = 0;
    while let Some(i) = text[pos..].find(" 0 obj") {
        let at = pos + i;
        let start = text[..at].rfind('\n').map(|n| n + 1).unwrap_or(0);
        if let Ok(id) = text[start..at].trim().parse::<u32>() {
            ids.push(id);
        }
        pos = at + 6;
    }
    ids
}

#[test]
fn test_the_update_sections_objects_ascend() {
    let original = form();
    let dir = std::env::temp_dir().join(format!("pdf_oxide_incr_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let src = dir.join("form.pdf");
    let out = dir.join("filled.pdf");
    std::fs::write(&src, &original).expect("write source");

    let mut editor = DocumentEditor::open(&src).expect("open");
    for k in 0..FIELDS {
        editor
            .set_form_field_value(&format!("field{k}"), FormFieldValue::Text(format!("value {k}")))
            .expect("set value");
    }
    editor
        .save_with_options(&out, SaveOptions::incremental())
        .expect("incremental save");
    let saved = std::fs::read(&out).expect("read");
    let _ = std::fs::remove_dir_all(&dir);

    assert!(saved.len() > original.len(), "the update is appended");
    assert_eq!(&saved[..original.len()], &original[..], "the original bytes are untouched");
    let ids = object_ids_in_order(&saved[original.len()..]);
    assert!(ids.len() >= FIELDS, "the eight modified fields are written, got {ids:?}");
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(ids, sorted, "the update's objects are written in id order");
}
