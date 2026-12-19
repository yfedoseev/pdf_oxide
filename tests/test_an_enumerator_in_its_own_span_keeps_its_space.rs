//! An enumerator set as its own span stays apart from the text it labels.
//!
//! A producer that sets `1. ` as one span and the item's words as the next, on
//! one baseline, draws the space glyph inside the enumerator's string. The
//! HTML surface holds a bare marker until the list proves it has an item, and
//! when the list closed without one it returned the marker to the paragraph
//! with its trailing whitespace trimmed; the next span abuts the marker's box,
//! so no gap called for a space and the words glued: `1.Finalize the budget.`
//! §9.4.3 makes the space the page shows part of the string the surface
//! carries.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One `Tj` per row in 11 pt: `/F1` Helvetica for the enumerator, `/F2`
/// Helvetica-Oblique for the item, which keeps the two separate spans as the
/// producer set them.
fn html(rows: &[(&str, f32, f32, &str)]) -> String {
    let mut content = String::new();
    for (font, x, y, text) in rows {
        content.push_str(&format!("BT /{font} 11 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
    }
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, content.as_bytes());
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    common::write_xref(&mut buf, &off);
    let doc = PdfDocument::from_bytes(buf).expect("parse");
    doc.to_html_all(&ConversionOptions::default())
        .expect("html")
}

/// The text a reader sees: inline tags (`<em>`, `<strong>`, `<a>`) join their
/// neighbours, block tags separate them.
fn visible(html: &str) -> String {
    let mut out = String::new();
    let mut tag = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => {
                in_tag = true;
                tag.clear();
            },
            '>' => {
                in_tag = false;
                let name = tag.trim_start_matches('/');
                let name = name.split_whitespace().next().unwrap_or("");
                if !matches!(name, "em" | "strong" | "a" | "span" | "b" | "i") {
                    out.push(' ');
                }
            },
            _ if in_tag => tag.push(c),
            _ => out.push(c),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_an_enumerator_span_is_not_glued_to_its_item() {
    // Helvetica 11 pt: `1. ` advances 0.556 + 0.278 + 0.278 em = 12.2 pt, so
    // the body span starts where the enumerator's string ends.
    let out = html(&[
        ("F1", 72.0, 700.0, "1. "),
        ("F2", 84.2, 700.0, "Finalize the budget."),
        ("F1", 72.0, 686.0, "2. "),
        ("F2", 84.2, 686.0, "Hire two engineers."),
    ]);
    let words = visible(&out);
    assert!(!words.contains("1.Finalize"), "{out}");
    assert!(!words.contains("2.Hire"), "{out}");
    assert!(words.contains("Finalize the budget."), "{out}");
}
