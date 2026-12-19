//! A title whose words are each drawn in two runs is one block.
//!
//! A cover title is set with each word's initial in a run of its own and
//! the rest of the word in another, at one size: `T` + `he`, `A` +
//! `dvantage`. The heading level was decided run by run, and a
//! single letter is no heading text, so the initial stayed a paragraph and
//! the rest of the word became a heading: `<p>T</p><h1>he</h1>`. Runs that
//! join into one word on one line are one block.
//!
//! The page: `The` / `Advantage` on two lines at 64 pt, each word's initial
//! and its rest in marked-content sections of their own, the initial's
//! advance overlapping the rest by its kerning; a short body line below.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // Each run in a marked-content section of its own, the initial's
    // advance overlapping the rest of its word by its kerning.
    let content = "/Span <</MCID 0>> BDC BT /F1 64 Tf 1 0 0 1 170.5 512.4 Tm (T) Tj ET EMC\n\
                   /Span <</MCID 1>> BDC BT /F1 64 Tf 1 0 0 1 205.7 512.4 Tm (he) Tj ET EMC\n\
                   /Span <</MCID 2>> BDC BT /F1 64 Tf 1 0 0 1 78.6 453.4 Tm (A) Tj ET EMC\n\
                   /Span <</MCID 3>> BDC BT /F1 64 Tf 1 0 0 1 118.5 453.4 Tm (dvantage) Tj ET EMC\n\
                   BT /F1 10 Tf 1 0 0 1 100 300 Tm (A short line of body text under the title.) Tj ET";
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off[..7]);
    buf
}

#[test]
fn test_a_title_word_drawn_in_two_runs_is_one_block() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    // Each word whole, in one block: no initial left behind as a paragraph.
    assert!(!html.contains("<p>T</p>") && !html.contains("<p>A</p>"), "{html}");
    assert!(html.contains("The") && html.contains("Advantage"), "{html}");
    assert!(!md.lines().any(|l| l.trim() == "T" || l.trim() == "A"), "{md}");
    assert!(md.contains("The") && md.contains("Advantage"), "{md}");
}
