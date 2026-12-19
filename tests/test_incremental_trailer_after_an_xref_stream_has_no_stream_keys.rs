//! An incremental update of a file whose last cross-reference section is a
//! stream writes a classic trailer. It carries the previous trailer's
//! entries (ISO 32000-1 §7.5.6), which for a stream source are those of
//! Table 15 — not the stream's own `/Type /XRef`, `/W`, `/Index`, `/Filter`,
//! `/DecodeParms`, `/Length` or `/DL` (§7.5.8.2, Table 17).

mod common;

use common::{obj, stream};
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

/// One page; the cross-reference section is an unfiltered stream (object 5,
/// `/W [1 4 2]`).
fn xref_stream_pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.5\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    off[5] = buf.len();
    let mut rows: Vec<u8> = Vec::new();
    rows.extend_from_slice(&[0, 0, 0, 0, 0, 0xFF, 0xFF]);
    for &o in &off[1..] {
        rows.push(1);
        rows.extend_from_slice(&(o as u32).to_be_bytes());
        rows.extend_from_slice(&[0, 0]);
    }
    buf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XRef /Size 6 /Index [0 6] /W [1 4 2] /Root 1 0 R \
             /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(&rows);
    buf.extend_from_slice(
        format!("\nendstream\nendobj\nstartxref\n{}\n%%EOF\n", off[5]).as_bytes(),
    );
    buf
}

/// The names at the top level of the last `trailer` dictionary in `bytes`.
fn last_trailer_keys(bytes: &[u8]) -> Vec<String> {
    let at = bytes
        .windows(7)
        .rposition(|w| w == b"trailer")
        .expect("a classic trailer");
    let end = at
        + bytes[at..]
            .windows(9)
            .position(|w| w == b"startxref")
            .expect("startxref");
    let text = String::from_utf8_lossy(&bytes[at + 7..end]).into_owned();
    // Top-level keys only: names at dictionary depth 1, outside arrays and
    // strings.
    let mut keys = Vec::new();
    let (mut depth, mut array, mut in_hex) = (0i32, 0i32, false);
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '<' if chars.get(i + 1) == Some(&'<') => {
                depth += 1;
                i += 1;
            },
            '>' if chars.get(i + 1) == Some(&'>') => {
                depth -= 1;
                i += 1;
            },
            '<' => in_hex = true,
            '>' => in_hex = false,
            '[' => array += 1,
            ']' => array -= 1,
            '/' if depth == 1 && array == 0 && !in_hex => {
                let name: String = chars[i + 1..]
                    .iter()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                // Name values are collected too; the checks name keys only.
                keys.push(name.clone());
                i += name.len();
            },
            _ => {},
        }
        i += 1;
    }
    keys
}

#[test]
fn test_incremental_trailer_carries_no_cross_reference_stream_keys() {
    let original = xref_stream_pdf();
    let mut editor = DocumentEditor::from_bytes(original.clone()).expect("open");
    editor.set_title("Updated");
    let saved = editor
        .save_to_bytes_with_options(SaveOptions::incremental())
        .expect("incremental save");
    assert!(saved.starts_with(&original));

    let keys = last_trailer_keys(&saved);
    for stream_only in [
        "Type",
        "W",
        "Index",
        "Filter",
        "DecodeParms",
        "Length",
        "DL",
    ] {
        assert!(
            !keys.iter().any(|k| k == stream_only),
            "the classic trailer carries the stream key /{stream_only}: {keys:?}"
        );
    }
    for needed in ["Size", "Prev", "Root", "ID"] {
        assert!(keys.iter().any(|k| k == needed), "/{needed} is missing: {keys:?}");
    }

    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    assert_eq!(doc.page_count().expect("pages"), 1);
    assert_eq!(doc.document_info().expect("info").title.as_deref(), Some("Updated"));
}
