//! A run that ends in a space, and the next run on its baseline drawn from
//! inside that space: a value and its unit in two subsets of one face (`5k ` then `Ω` from
//! where `5k` ends). The space opened no gap on the page and parts nothing;
//! a space the next run starts after still parts the words, and so does a
//! space measured by a fallback width table (no `/Widths`).

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

// Helvetica at 10 pt: `5k` from 110 ends at 120.56 and its space at 123.34.
const CONTENT: &[u8] = b"BT /F1 10 Tf 110 700 Td (5k ) Tj ET \
BT /F2 10 Tf 120.56 700 Td (W) Tj ET \
BT /F1 10 Tf 110 680 Td (5k ) Tj ET \
BT /F2 10 Tf 123.34 680 Td (W) Tj ET \
BT /F3 10 Tf 110 660 Td (I ) Tj ET BT /F4 10 Tf 112 660 Td (am) Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 9];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R /F4 8 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /AAAAAA+Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /BBBBBB+Helvetica \
         /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [87 /Omega] >> >>",
    );
    for (id, face) in [(7, "AAAAAA+PlainFace"), (8, "BBBBBB+PlainFace")] {
        obj(
            &mut buf,
            &mut off,
            id,
            &format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /{face} /Encoding /WinAnsiEncoding >>"
            ),
        );
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_space_the_next_run_is_drawn_over_parts_nothing() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let out = out.replace('\u{2126}', "\u{03A9}");
        assert!(out.contains("5k\u{03A9}"), "{surface}: {out:?}");
        assert!(out.contains("5k \u{03A9}"), "{surface}: {out:?}");
        // With no width table every glyph has one advance: the runs seem to
        // overlap where they do not, and the space stays.
        assert!(out.contains("I am"), "{surface}: {out:?}");
    }
}
