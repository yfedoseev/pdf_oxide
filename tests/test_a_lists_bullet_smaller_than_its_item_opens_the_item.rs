//! A list whose bullets are set in a symbol font a little smaller than the
//! items, in the margin before each item, on the item's baseline. A bullet
//! is a mark of its item's line, not a note set in the margin: it carries no
//! letter. It opens its item on every text surface.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

// Symbol's bullet is code 0xB7. Items at 12 pt from x = 108, bullets at
// 10.08 pt at x = 90, each on its item's first baseline.
const CONTENT: &[u8] = b"BT /F2 10.08 Tf 1 0 0 1 90 409 Tm <B7> Tj ET \
BT /F1 12 Tf 1 0 0 1 108 409 Tm (Ledger Press: a machine that kept its lines on tape) Tj ET \
BT /F1 12 Tf 1 0 0 1 108 395 Tm (and played them back to the page when asked to.) Tj ET \
BT /F2 10.08 Tf 1 0 0 1 90 360 Tm <B7> Tj ET \
BT /F1 12 Tf 1 0 0 1 108 360 Tm (Quill Works: a desk that held a whole letter in store) Tj ET \
BT /F1 12 Tf 1 0 0 1 108 346 Tm (until its writer sent it on to be printed.) Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_lists_bullet_smaller_than_its_item_opens_the_item() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        for item in ["Ledger Press", "Quill Works"] {
            let at = out
                .find(item)
                .unwrap_or_else(|| panic!("{surface}: {item}: {out:?}"));
            let before = &out[..at];
            let line_start = before.rfind('\n').map_or(0, |k| k + 1);
            let opening: String = before[line_start..]
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            // Markdown may write the bullet as its own list marker.
            assert!(
                opening.ends_with('\u{2022}')
                    || opening.ends_with('-')
                    || opening.ends_with("<li>"),
                "{surface}: the bullet opens {item:?}'s line: {out:?}"
            );
            let after = &out[at..];
            let line_end = after.find('\n').unwrap_or(after.len());
            assert!(
                !after[..line_end].contains('\u{2022}'),
                "{surface}: no bullet after {item:?}: {out:?}"
            );
        }
    }
}
