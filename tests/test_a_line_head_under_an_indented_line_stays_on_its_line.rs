//! A line that opens with a run and a subscript, set under a paragraph's
//! indented first line with body leading a little under 1.2 em, is read
//! after the line above it, its head first.
//!
//! The geometry is a TeX page: 9.96 pt type on 11.88 pt leading, a paragraph
//! whose first line is indented 11.93 pt, and under it a line that opens
//! with `(g` and a 6.97 pt subscript `1` 1.5 pt below the line, then the rest
//! of the line, below a paragraph's first line set apart from the one before
//! it. `(g` ends just left of the indent. The plain-text surface
//! read `(g1` on a line of its own before the indented line.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn one_font_page(content: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn page() -> Vec<u8> {
    let (body, small, lead) = (9.96_f32, 6.97_f32, 11.88_f32);
    let mut content = String::new();
    let mut y = 700.0_f32;
    for n in 0..4 {
        content.push_str(&format!(
            "BT /F1 {body} Tf 1 0 0 1 70.87 {y:.2} Tm (The earlier paragraph goes on with line {n} of its words.) Tj ET\n"
        ));
        y -= lead;
    }
    // A display ends the paragraph before; the new paragraph opens well below.
    y -= 12.0;
    content.push_str(&format!(
        "BT /F1 {body} Tf 1 0 0 1 82.80 {y:.2} Tm (A new paragraph opens on its indented first line) Tj ET\n"
    ));
    y -= lead;
    content.push_str(&format!(
        "BT /F1 {body} Tf 1 0 0 1 70.87 {y:.2} Tm (\\(g) Tj ET\n\
         BT /F1 {small} Tf 1 0 0 1 82.68 {:.2} Tm (1) Tj ET\n\
         BT /F1 {body} Tf 1 0 0 1 86.90 {y:.2} Tm (\\(t\\)\\) carries the paragraph on to its second line) Tj ET\n",
        y - 1.5
    ));
    y -= lead;
    for n in 0..4 {
        content.push_str(&format!(
            "BT /F1 {body} Tf 1 0 0 1 70.87 {y:.2} Tm (The paragraph then reads on with line {n} of its words.) Tj ET\n"
        ));
        y -= lead;
    }
    one_font_page(&content)
}

#[test]
fn test_a_line_head_under_an_indented_line_stays_on_its_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let first = out
            .find("A new paragraph opens")
            .unwrap_or_else(|| panic!("{name}: first line lost: {out:?}"));
        let head = out
            .find("(g")
            .unwrap_or_else(|| panic!("{name}: line head lost: {out:?}"));
        let rest = out
            .find("carries the paragraph")
            .unwrap_or_else(|| panic!("{name}: second line lost: {out:?}"));
        assert!(
            first < head && head < rest,
            "{name}: the second line's head follows the line above and opens its own line: {out:?}"
        );
    }
}
