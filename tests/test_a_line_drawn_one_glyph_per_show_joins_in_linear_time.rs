//! A line drawn one glyph per show operator joins its runs in time
//! proportional to its glyphs.
//!
//! Joining a line's runs into spans rescanned the whole span built so far at
//! every step (its characters counted, its advances checked, its scripts
//! tested), so a line of L glyphs each drawn by its own `Td … Tj` cost O(L²).
//!
//! The work is counted, not timed (the count is the same on any machine): the
//! characters the join's bookkeeping reads, including the word-boundary
//! tie-break's count of the run and the look-up of the character before a
//! merged-in run. Three shapes: one word, words with ambiguous gaps, and the
//! same line read as Arabic. Eight times the glyphs is eight times linear
//! work and sixty-four times quadratic work.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// How the line is drawn.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// One word: every glyph at the advance the letter has.
    Word,
    /// Words of five glyphs: every fifth advance leaves a gap of 0.3 em,
    /// which the join weighs as a possible word space.
    Gaps,
    /// The same glyphs read as an Arabic letter through the font's
    /// `/ToUnicode` map, so the join takes its right-to-left paths.
    Arabic,
}

/// One line of `glyphs` letters `a`, each drawn by its own show operator at
/// the advance the letter has (Helvetica `a` is 556/1000 em, 1.112 pt at 2 pt).
fn line(glyphs: usize, shape: Shape) -> Vec<u8> {
    let mut content = String::from("BT /F1 2 Tf 10 50 Td\n");
    for i in 0..glyphs {
        let advance = if matches!(shape, Shape::Gaps) && i % 5 == 4 {
            1.712
        } else {
            1.112
        };
        content.push_str(&format!("(a) Tj {advance} 0 Td\n"));
    }
    content.push_str("ET\n");
    let width = 20.0 + 1.4 * glyphs as f64;
    if !matches!(shape, Shape::Arabic) {
        return common::sized_page(&content, (width, 100.0), "", "", &[]);
    }
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CMapName /Arabic-Beh def 1 begincodespacerange <00> <FF> endcodespacerange \
                1 beginbfchar <61> <0628> endbfchar endcmap CMapName currentdict /CMap defineresource pop end end";
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} 100] \
                 /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            )
            .into_bytes(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>"
                .to_vec(),
        ),
        (6, 0, common::stream_body("", cmap.as_bytes())),
    ];
    common::build_pdf_from_objects(&objects)
}

fn cost(glyphs: usize, shape: Shape) -> usize {
    let doc = PdfDocument::from_bytes(line(glyphs, shape)).expect("open");
    pdf_oxide::work::reset();
    let spans = doc.extract_spans(0).expect("spans");
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::MergeChars);
    let letter = if matches!(shape, Shape::Arabic) {
        '\u{0628}'
    } else {
        'a'
    };
    let read: usize = spans.iter().map(|s| s.text.matches(letter).count()).sum();
    assert_eq!(read, glyphs, "{shape:?}: every glyph is read");
    spent
}

#[test]
fn test_a_line_of_eight_times_the_glyphs_joins_with_about_eight_times_the_work() {
    for shape in [Shape::Word, Shape::Gaps, Shape::Arabic] {
        let (small, large) = (cost(800, shape), cost(6_400, shape));
        assert!(small > 0, "{shape:?}: the join's work is counted");
        assert!(
            large <= 9 * small,
            "{shape:?}: 800 glyphs read {small} characters, 6,400 read {large}: {:.1}x",
            large as f64 / small as f64
        );
    }
}
