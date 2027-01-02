//! A page can name one long thing for each of its many short ones. What is made of that is
//! bounded, and what is left out is said.

#![cfg(feature = "rendering")]

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn messages(doc: &PdfDocument) -> Vec<String> {
    let warnings = doc.take_structured_warnings();
    warnings.into_iter().map(|w| w.message).collect()
}

/// What one page of `content` shows in text and in pixels.
fn shown(content: &str) -> (Vec<String>, String, Vec<u8>) {
    let doc = PdfDocument::from_bytes(common::one_page(content)).expect("opens");
    let options = RenderOptions::with_dpi(72).as_raw();
    let picture = render_page(&doc, 0, &options).expect("renders").data;
    (messages(&doc), doc.extract_text(0).expect("reads"), picture)
}

/// A page of `lines` lines under one link to an address of `length` bytes.
fn linked_lines(lines: usize, length: usize) -> (PdfDocument, String) {
    let address = format!("http://e.com/{}", "a".repeat(length - 13));
    let content: String = (0..lines)
        .map(|n| format!("BT /F1 8 Tf 20 {} Td (line) Tj ET\n", 780 - 36 * n))
        .collect();
    let link = format!(
        "<< /Type /Annot /Subtype /Link /Rect [0 0 612 792] \
         /A << /S /URI /URI ({address}) >> >>"
    );
    let pdf = common::sized_page(&content, (612.0, 792.0), "/Annots [6 0 R]", "", &[link]);
    (PdfDocument::from_bytes(pdf).expect("opens"), address)
}

/// The address of a link is written for each line under it, to a number of bytes for the
/// page; the lines past that are text without a link.
#[test]
fn test_a_long_address_is_not_repeated_without_limit() {
    let linked = |length: usize| {
        let (doc, address) = linked_lines(20, length);
        let options = ConversionOptions::default();
        let markdown = doc.to_markdown(0, &options).expect("converts");
        let lines = markdown.matches("line").count();
        (markdown.matches(&address).count(), lines, messages(&doc))
    };
    assert_eq!(linked(100), (20, 20, Vec::new()));
    let said = "the targets of a page's linked text add up to more than 4194304 bytes; the rest \
                of the text is not linked";
    assert_eq!(linked(1_000_000), (4, 20, vec![said.to_string()]));
}

/// A long string is drawn in pieces, each glyph where it is when the string is shown in
/// short ones.
#[test]
fn test_a_long_string_is_drawn_as_short_ones_are() {
    let words: Vec<String> = (0..600).map(|n| format!("w{n} ")).collect();
    let page = |shown: &str| format!("BT /F1 1 Tf 10 400 Td {shown} ET");
    let short: String = words.iter().map(|word| format!("({word}) Tj ")).collect();
    let (_, text, picture) = shown(&page(&format!("({}) Tj", words.concat())));
    let (_, same_text, same_picture) = shown(&page(&short));
    assert_eq!(text, same_text);
    assert!(picture.iter().any(|&level| level < 250));
    // Where a glyph is, added up over the string, is rounded at other places: an edge may
    // be a few levels darker or lighter.
    let apart = picture
        .iter()
        .zip(&same_picture)
        .map(|(a, b)| a.abs_diff(*b));
    let most = apart.max();
    assert!(most <= Some(32), "{most:?}");
}

/// A stroke ten thousand million units wide is drawn: it covers the page.
#[test]
fn test_a_stroke_of_any_width_is_drawn() {
    let stroke = "1 M 2 J 10000000000 w 100 100 m 100 100000000 l S";
    for turn in ["", "-1 0 0 1 612 0 cm ", "0 1 -1 0 612 0 cm "] {
        let (said, _, picture) = shown(&format!("{turn}{stroke}"));
        assert_eq!(said, Vec::<String>::new());
        let inked = picture.chunks(4).filter(|px| px[..3] == [0, 0, 0]).count();
        assert_eq!(inked, 612 * 792, "{turn}");
    }
}
