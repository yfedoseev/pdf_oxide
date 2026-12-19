//! Two Type 3 fonts that name themselves nowhere stay two fonts.
//!
//! A Type 3 font dictionary has no `/BaseFont` (ISO 32000-1:2008 Table 112),
//! and one with neither a font descriptor nor a `/Name` has no name of its
//! own, and is reported under a placeholder every such font shares (its
//! characters and its runs alike). The placeholder names no face: two runs
//! under it are not one face, so the change from one such font to another is
//! a change of font, and two words a tenth of an em apart in two fonts stay
//! two words.
//!
//! Two nameless Type 3 fonts each draw `Hi` on one line, 0.13 em apart: under
//! the gap that parts two runs of one face, over the one that parts two
//! faces.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// Two runs of `Hi` 0.133 em apart, in `/F0` then `second`.
fn pdf(second: &str) -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                2 beginbfchar\n<01> <0048>\n<02> <0069>\nendbfchar\nendcmap\nend\nend";
    let glyph = "500 0 0 0 500 500 d1\n0 0 500 500 re f";
    let font = |bbox: &str| {
        format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [{bbox}] \
                /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /g1 6 0 R /g2 6 0 R >> \
                /Encoding << /Type /Encoding /Differences [1 /g1 /g2] >> \
                /FirstChar 1 /LastChar 2 /Widths [700 260] /ToUnicode 5 0 R >>"
        )
    };
    // `Hi` is 11.52 pt wide at 12 pt; the second run starts 1.6 pt (0.133 em) after it.
    let content =
        format!("BT /F0 12 Tf 72 700 Td <0102> Tj ET BT /{second} 12 Tf 85.12 700 Td <0102> Tj ET");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F0 10 0 R /F1 11 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, stream_body("", cmap.as_bytes())),
        (6, 0, stream_body("", glyph.as_bytes())),
        // Two fonts: their glyph boxes differ.
        (10, 0, font("0 0 500 500").into_bytes()),
        (11, 0, font("0 0 600 600").into_bytes()),
    ])
}

#[test]
fn test_two_nameless_type3_fonts_keep_their_words_apart() {
    let doc = PdfDocument::from_bytes(pdf("F1")).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Hi Hi"), "the two fonts' words ran together: {text:?}");
    let names: Vec<String> = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| s.text.contains("Hi"))
        .map(|s| s.font_name)
        .collect();
    assert_eq!(names, ["Unknown", "Unknown"], "the runs are reported as their characters are");
}
