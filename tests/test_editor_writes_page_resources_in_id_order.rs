//! A full save writes a page's resource objects in object-id order.
//!
//! `DocumentEditor`'s full save copies each page's fonts, XObjects and
//! graphics states by walking the page's `/Font`, `/XObject` and `/ExtGState`
//! dictionaries — `HashMap`s, whose iteration order is seeded per map. Two
//! editors opened from the same bytes therefore wrote the same objects in
//! different orders: valid files, every offset in the cross-reference table
//! (ISO 32000-1:2008 §7.5.4), but not the same bytes, so a checksum of a saved
//! document was not a function of the document. Dictionary order carries no
//! meaning (§7.3.7), so nothing may depend on it; the objects now go out in
//! ascending id, as `PdfWriter` and the incremental save already emit theirs.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;

/// One page whose resources name six fonts, three form XObjects and three
/// graphics states, all indirect, numbered so their ids are not in name order.
fn page_with_many_resources() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 17];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << \
         /Font << /F1 10 0 R /F2 8 0 R /F3 12 0 R /F4 6 0 R /F5 11 0 R /F6 9 0 R >> \
         /XObject << /X1 14 0 R /X2 13 0 R /X3 15 0 R >> \
         /ExtGState << /G1 16 0 R /G2 7 0 R /G3 5 0 R >> >> >>",
    );
    let mut content = String::new();
    for i in 1..=6 {
        content.push_str(&format!("BT /F{i} 10 Tf 72 {} Td (Font {i}) Tj ET\n", 700 - 20 * i));
    }
    content.push_str("/G1 gs /G2 gs /G3 gs /X1 Do /X2 Do /X3 Do\n");
    stream(&mut buf, &mut off, 4, content.as_bytes());
    for (id, base) in [
        (6, "Helvetica"),
        (8, "Times-Roman"),
        (9, "Courier"),
        (10, "Helvetica-Bold"),
        (11, "Times-Bold"),
        (12, "Courier-Bold"),
    ] {
        obj(
            &mut buf,
            &mut off,
            id,
            &format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>"),
        );
    }
    for id in [5, 7, 16] {
        obj(&mut buf, &mut off, id, "<< /Type /ExtGState /LW 1 >>");
    }
    for id in [13, 14, 15] {
        off[id] = buf.len();
        let body = b"0 0 m 10 10 l S";
        buf.extend_from_slice(
            format!(
                "{id} 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n",
                body.len()
            )
            .as_bytes(),
        );
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendstream\nendobj\n");
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_full_saves_of_one_document_are_byte_identical() {
    let source = page_with_many_resources();
    let saves: Vec<Vec<u8>> = (0..8)
        .map(|_| {
            let mut editor = DocumentEditor::from_bytes(source.clone()).expect("open");
            editor.save_to_bytes().expect("save")
        })
        .collect();
    for (i, s) in saves.iter().enumerate().skip(1) {
        assert!(s == &saves[0], "save {i} differs from save 0");
    }
}
