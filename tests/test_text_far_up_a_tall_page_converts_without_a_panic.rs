//! Text set hundreds of millions of units up a page is converted without a panic.
//!
//! At such a height the numbers of a page are further apart than its lines are
//! tall: a line's height added to its place gives the same place.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Four numbered lines from the height `y` down, over one line at the page's
/// foot. The lines are 64 units apart, so each keeps a place of its own.
fn page(y: f64) -> PdfDocument {
    let run =
        |x: u32, y: f64, text: &str| format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n");
    let mut content = String::new();
    for (k, grain) in ["oats", "barley", "rye", "wheat"].iter().enumerate() {
        let at = y - 64.0 * k as f64;
        content += &run(72, at, &format!("{}.", k + 1));
        content += &run(90, at, grain);
    }
    content += &run(72, 700.0, "The foot of the page.");
    let bytes = common::sized_page(&content, (612.0, y + 100.0), "", "", &[]);
    PdfDocument::from_bytes(bytes).expect("the page opens")
}

#[test]
fn test_numbered_lines_far_up_a_tall_page_are_read_and_converted() {
    let options = ConversionOptions::default();
    for y in [1e4, 4e8] {
        let doc = page(y);
        assert_eq!(
            doc.extract_text(0).unwrap(),
            "1. oats\n\n\n2. barley\n\n\n3. rye\n\n\n4. wheat\n\n\nThe foot of the page.",
            "text at {y:e}"
        );
        assert_eq!(
            doc.to_markdown(0, &options).unwrap(),
            "1. oats\n2. barley\n3. rye\n4. wheat\n\nThe foot of the page.\n",
            "Markdown at {y:e}"
        );
        assert_eq!(
            doc.to_html(0, &options).unwrap(),
            "<p>1. oats</p>\n<p>2. barley</p>\n<p>3. rye</p>\n<p>4. wheat</p>\n\
             <p>The foot of the page.</p>\n",
            "HTML at {y:e}"
        );
    }
}
