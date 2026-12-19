//! A line of terms each with a two-glyph subscript (`L` with `ij`), set
//! with character spacing and each glyph placed on its own: the subscript's
//! first glyph, a space glyph at its end, and the second glyph overlapping
//! that space by a fraction of a point. The subscripts' baseline
//! holds nothing but such pairs, spaced out by the character spacing, so the
//! baseline reads as letter-spaced; each pair is still one script, and the
//! HTML sets both glyphs in one subscript.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

#[test]
#[ignore = "red: on this synthetic page the pair is cut by a path other than the letter-spacing allowance; open"]
fn test_a_two_glyph_subscript_on_a_line_of_them_stays_one_run() {
    let mut content = String::from("BT /F1 11 Tf 1 0 0 1 72 700 Tm (The score is V\\() Tj ET\n");
    for (k, x) in [150.0f32, 230.0].iter().enumerate() {
        content.push_str(&format!("BT /F1 11 Tf 1 0 0 1 {x} 700 Tm (L) Tj ET\n"));
        // Each glyph placed on its own: `i`, the space glyph at its end, and
        // `j` moved back over the space's last 0.8 pt.
        for (glyph, dx) in [("i", 6.1f32), (" ", 7.88), ("j", 9.3)] {
            content.push_str(&format!(
                "BT /F1 8 Tf 1.2 Tc 1 0 0 1 {} 698.4 Tm ({glyph}) Tj ET\n",
                x + dx
            ));
        }
        let tail = if k == 0 {
            "\\) = M\\("
        } else {
            "\\) for each pair."
        };
        content.push_str(&format!("BT /F1 11 Tf 1 0 0 1 {} 700 Tm ({tail}) Tj ET\n", x + 12.5));
    }
    let doc = PdfDocument::from_bytes(common::one_page(&content)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let compact: String = html.split_whitespace().collect();
    assert!(
        !compact.contains("<sub>i</sub>j"),
        "a subscript pair was cut, its second glyph set on the line: {html}"
    );
}
