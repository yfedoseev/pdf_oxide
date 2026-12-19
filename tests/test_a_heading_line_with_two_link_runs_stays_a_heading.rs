//! A heading whose text is set in two runs under one link stays a heading.
//!
//! The runs of a link in two colours are two spans, and each carried its own
//! anchor into the heading's text; the check that a heading reads as a title
//! counted the anchors' markup in its length, and the heading came out as bold
//! body text.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn page() -> Vec<u8> {
    let mut content = String::from("BT /F1 10 Tf\n");
    for k in 0..8 {
        content.push_str(&format!(
            "1 0 0 1 72 {} Tm (An ordinary line of body text {k} that runs across the page measure here.) Tj\n",
            600.0 - 12.0 * k as f32
        ));
    }
    content.push_str(
        "ET\nBT /F1 20 Tf 0 g 1 0 0 1 72 700 Tm (Welcome to ) Tj 0 0 0.8 rg (TC) Tj 0.8 0 0 rg (PDF) Tj 0 g ( !) Tj ET\n",
    );
    build(&Doc {
        content: &content,
        page_extra: "/Annots [8 0 R]",
        root: "/K []",
        objects: vec![(
            8,
            "<< /Type /Annot /Subtype /Link /Rect [160 696 250 720] /Border [0 0 0] \
             /A << /S /URI /URI (http://example.test/) >> >>"
                .to_string(),
        )],
        ..Doc::default()
    })
}

#[test]
fn test_a_heading_whose_link_is_set_in_two_runs_stays_a_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &Default::default()).unwrap();
    let line = html
        .lines()
        .find(|l| l.contains("Welcome"))
        .expect("the line");
    assert!(line.starts_with("<h"), "the heading line is not a heading: {html}");
}
