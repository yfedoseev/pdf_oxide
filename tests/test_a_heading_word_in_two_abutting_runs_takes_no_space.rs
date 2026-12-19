//! A heading whose first word is drawn in two runs that touch (`How`, then
//! `’s the plan for this Release` drawn a twentieth of a point on, where the
//! first run's advance ends). The
//! rest of the heading's line was joined to it with a space in HTML
//! (`How ’s the plan`); runs that touch are one word, as in the text and the
//! Markdown.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F2 18 Tf 90 720 Td (Release Notes) Tj ET \
BT /F2 15 Tf 90 690 Td (How) Tj ET BT /F1 15 Tf 120.05 690 Td (\\222s the plan for this Release) Tj ET \
BT /F1 12 Tf 90 668 Td 14 TL \
(In this version we add new features, improve the speed of the viewer) Tj T* \
(and fix a number of problems that readers of the last version reported.) Tj T* \
(The notes below list the changes in the order of the menus that hold them.) Tj ET \
BT /F2 14 Tf 90 610 Td (New features) Tj ET \
BT /F1 12 Tf 90 590 Td 14 TL \
(The viewer opens files from the cloud and keeps a list of recent ones.) Tj T* \
(Pages can be turned with a swipe and zoomed with two fingers at once.) Tj ET";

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
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_heading_word_in_two_abutting_runs_takes_no_space() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    let html = doc.to_html(0, &opts).expect("html");
    let md = doc.to_markdown(0, &opts).expect("markdown");
    let text = doc.extract_text(0).expect("text");
    for (surface, out) in [("html", &html), ("markdown", &md), ("text", &text)] {
        assert!(!out.contains("How \u{2019}s"), "{surface}: {out}");
    }
}
