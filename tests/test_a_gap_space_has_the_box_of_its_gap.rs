//! The space put in at a wide gap of a `TJ` array covers the gap, however the
//! text is scaled or turned (ISO 32000-1:2008 §9.4.4).

use pdf_oxide::document::PdfDocument;

mod common;
use common::raw_pdf::{one_page, HELVETICA};

const FONT: &str = "/Resources << /Font << /F1 5 0 R >> >>";

/// The box of the one space of a page that shows `text`, as x, y, width and
/// height in hundredths.
fn space_box(text: &str) -> [i32; 4] {
    let pdf = one_page(FONT, &format!("BT {text} ET"), HELVETICA, vec![]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let chars = doc.extract_chars(0).expect("characters");
    let spaces: Vec<_> = chars.iter().filter(|c| c.char == ' ').collect();
    assert_eq!(spaces.len(), 1, "one gap, one space");
    let b = spaces[0].bbox;
    [b.x, b.y, b.width, b.height].map(|v| (v * 100.0).round() as i32)
}

/// `ab` is 1.112 em wide in Helvetica, and the gap half an em.
#[test]
fn test_a_gap_space_is_as_wide_as_its_gap_wherever_the_size_is_set() {
    let expected = [11334, 70000, 600, 1200];
    assert_eq!(space_box("/F1 12 Tf 1 0 0 1 100 700 Tm [(ab) -500 (cd)] TJ"), expected);
    assert_eq!(space_box("/F1 1 Tf 12 0 0 12 100 700 Tm [(ab) -500 (cd)] TJ"), expected);
    assert_eq!(space_box("/F1 6 Tf 2 0 0 2 100 700 Tm [(ab) -500 (cd)] TJ"), expected);
}

#[test]
fn test_a_gap_space_follows_the_direction_of_the_text() {
    // Up the page: the gap runs along y and the em to the left of the baseline.
    assert_eq!(
        space_box("/F1 1 Tf 0 12 -12 0 100 700 Tm [(ab) -500 (cd)] TJ"),
        [8800, 71334, 1200, 600]
    );
    // Down the page.
    assert_eq!(
        space_box("/F1 1 Tf 0 -12 12 0 100 700 Tm [(ab) -500 (cd)] TJ"),
        [10000, 68066, 1200, 600]
    );
    // Upside down.
    assert_eq!(
        space_box("/F1 1 Tf -12 0 0 -12 100 700 Tm [(ab) -500 (cd)] TJ"),
        [8066, 68800, 600, 1200]
    );
}

/// Text turned over by a negative size, or run leftward by a negative scale:
/// the characters are listed from left to right, the space between the words.
#[test]
fn test_a_gap_space_stays_between_its_words_where_the_size_is_negative() {
    let text = |ops: &str| -> String {
        let content = format!("BT {ops} [(ab) -500 (cd)] TJ ET");
        let doc =
            PdfDocument::from_bytes(one_page(FONT, &content, HELVETICA, vec![])).expect("open");
        doc.extract_chars(0)
            .expect("characters")
            .iter()
            .map(|c| c.char)
            .collect()
    };
    assert_eq!(text("/F1 -12 Tf 1 0 0 1 300 700 Tm"), "dc ba");
    assert_eq!(text("-100 Tz /F1 12 Tf 1 0 0 1 300 700 Tm"), "dc ba");
}

/// In vertical writing the gap runs down the line from the end of a glyph one em
/// long, and the em is centred on the line, which stands at x = 100 (§9.4.4,
/// §9.7.4.3).
#[test]
fn test_a_gap_space_in_vertical_writing_runs_along_its_line() {
    let font = "<< /Type /Font /Subtype /Type0 /BaseFont /Song /Encoding /UniGB-UCS2-V \
                /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Song \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> /DW 1000 >>] >>";
    for size in [
        "/F1 12 Tf 1 0 0 1 100 700 Tm",
        "/F1 1 Tf 12 0 0 12 100 700 Tm",
    ] {
        let content = format!("BT {size} [<4E00> 500 <4E8C>] TJ ET");
        let doc = PdfDocument::from_bytes(one_page(FONT, &content, font, vec![])).expect("open");
        let chars = doc.extract_chars(0).expect("characters");
        let space = chars.iter().find(|c| c.synthetic).expect("a space");
        let b = space.bbox;
        let hundredths = [b.x, b.y, b.width, b.height].map(|v| (v * 100.0).round() as i32);
        assert_eq!(hundredths, [9400, 68200, 1200, 600], "{size}");
    }
}

/// The spacing of a line set at a negative size is reckoned along its glyphs: a
/// positive `Tc` then draws them together (§9.4.4).
#[test]
fn test_a_number_that_undoes_the_spacing_of_a_negative_size_is_no_gap() {
    let characters = |ops: &str| -> String {
        let content = format!("BT /F1 -12 Tf 1 0 0 1 300 700 Tm {ops} TJ ET");
        let doc =
            PdfDocument::from_bytes(one_page(FONT, &content, HELVETICA, vec![])).expect("open");
        let chars = doc.extract_chars(0).expect("characters");
        chars.iter().map(|c| c.char).collect()
    };
    assert_eq!(characters("2.4 Tc [(ab) -200 (cd)]"), "dcba");
    assert_eq!(characters("-2.4 Tc [(ab) -200 (cd)]"), "dc ba");
}
