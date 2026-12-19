//! Vertical writing is decided once for every surface, and its columns run
//! the way their script runs.
//!
//! A vertical font (`/Identity-V`, WMode 1, ISO 32000-1:2008 §9.7.4.3) may
//! still be used for glyphs set in a row along one baseline; their positions
//! (§9.4.4) show a horizontal word. `extract_text` read such a word forward
//! while `extract_spans` read it as columns, reversed. And vertical columns
//! were always ordered right to left, as Chinese and Japanese run, though
//! traditional Mongolian columns run left to right.
//! The pages: (a) a word in a vertical font, its glyphs placed left to
//! right along one baseline; (b) two columns of Mongolian letters in a
//! vertical font, at x = 100 and x = 130.
//! Expected: (a) text and the spans in order read the word forward;
//! (b) the left column reads first.

mod common;

use common::scripts::{type0_page, type0_page_from_stream, Placed};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_vertical_font_word_set_in_a_row_reads_forward_on_every_surface() {
    let mut stream = String::from("BT /F1 12 Tf\n");
    for (k, c) in "MEADOWS".chars().enumerate() {
        let x = 100.0 + 12.0 * k as f32;
        stream.push_str(&format!("1 0 0 1 {x} 700 Tm \u{27E8}{c}\u{27E9} Tj\n"));
    }
    stream.push_str("ET\n");
    let doc = PdfDocument::from_bytes(type0_page_from_stream(&stream, true)).expect("open");
    let text: String = doc
        .extract_text(0)
        .expect("text")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(text, "MEADOWS", "text");
    let spans: String = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.text.clone())
        .collect::<String>()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(spans, "MEADOWS", "spans");
    // Markdown reads the row as one word too: glyphs set along a baseline are
    // no columns, whatever the font's writing mode.
    let md: String = doc
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(md, "MEADOWS", "markdown");
}

#[test]
fn test_mongolian_vertical_columns_read_left_to_right() {
    let left = "ᠠᠡᠢᠣ";
    let right = "ᠤᠥᠦᠧ";
    let runs = [
        Placed {
            x: 100.0,
            y: 700.0,
            size: 12.0,
            text: left.to_string(),
        },
        Placed {
            x: 130.0,
            y: 700.0,
            size: 12.0,
            text: right.to_string(),
        },
    ];
    let doc = PdfDocument::from_bytes(type0_page(&runs, true)).expect("open");
    let text = doc.extract_text(0).expect("text");
    let (l, r) = (
        text.find(left)
            .unwrap_or_else(|| panic!("text: the left column is not whole: {text:?}")),
        text.find(right)
            .unwrap_or_else(|| panic!("text: the right column is not whole: {text:?}")),
    );
    assert!(
        l < r,
        "text: Mongolian columns run left to right; the left column reads first: {text:?}"
    );
    let spans: String = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.text.clone())
        .collect();
    let (l, r) = (spans.find(left), spans.find(right));
    assert!(
        matches!((l, r), (Some(l), Some(r)) if l < r),
        "spans: the left column reads first: {spans:?}"
    );
}
