//! Character spacing (`Tc`, ISO 32000-1:2008 §9.3.2) is added to the advance
//! of a run's last glyph too (§9.4.4), and moves the pen, not the ink. Counted
//! in the run's box, it hid the gap before a run placed inside it: `) g` read
//! `)g`.

mod common;

use common::raw_pdf::{one_page, stream_body, HELVETICA};
use pdf_oxide::fonts::type1_program::synth::{build_pfa, num};
use pdf_oxide::PdfDocument;

fn document(content: &str) -> PdfDocument {
    let fonts = "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >>";
    let bold = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_vec();
    PdfDocument::from_bytes(one_page(fonts, content, HELVETICA, vec![bold])).unwrap()
}

/// The page's spans: text, left edge and width to a tenth of a point.
fn spans(document: &PdfDocument) -> Vec<(String, f32, f32)> {
    let tenth = |v: f32| (v * 10.0).round() / 10.0;
    document
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .map(|s| (s.text, tenth(s.bbox.x), tenth(s.bbox.width)))
        .collect()
}

/// `)`, `g` 7.2 pt after its ink, and `=` far off, shown with `tc` after
/// `)` and `=`.
fn formula(tc: f32) -> PdfDocument {
    document(&format!(
        "BT /F1 12 Tf {tc} Tc 1 0 0 1 100 720 Tm (\\)) Tj \
         0 Tc 1 0 0 1 111.2 720 Tm (g) Tj {tc} Tc 1 0 0 1 300 720 Tm (=) Tj ET"
    ))
}

#[test]
fn test_a_run_placed_inside_the_spacing_keeps_its_gap() {
    for tc in [0.0, 5.0, 10.4, 53.3] {
        let page = formula(tc);
        assert_eq!(page.extract_text(0).unwrap().trim_end(), ") g =", "Tc {tc}");
        let words: Vec<String> = page
            .extract_words(0)
            .unwrap()
            .into_iter()
            .map(|w| w.text)
            .collect();
        assert_eq!(words, [")", "g", "="], "Tc {tc}");
    }
}

#[test]
fn test_the_box_of_a_run_ends_at_its_last_glyph() {
    for tc in [0.0, 5.0, 10.4, 53.3] {
        assert_eq!(
            spans(&formula(tc)),
            [
                (") g".to_string(), 100.0, 17.9),
                ("=".to_string(), 300.0, 7.0)
            ],
            "Tc {tc}"
        );
    }
}

/// The width of a character does not hold the spacing after it either.
#[test]
fn test_the_widths_of_the_characters_add_up_to_the_box() {
    let page = document("BT /F1 12 Tf 3 Tc 1 0 0 1 100 720 Tm (HEADING) Tj ET");
    let [span] = &page.extract_spans(0).unwrap()[..] else {
        panic!("one run is one span");
    };
    let sum: f32 = span.char_widths.iter().sum();
    assert!((sum - span.bbox.width).abs() < 0.01, "{sum} for {}", span.bbox.width);
    // H, E, A, D, I, N and G are 4.556 em wide; six gaps stand between them.
    assert!((span.bbox.width - (4.556 * 12.0 + 18.0)).abs() < 0.05, "{}", span.bbox.width);
}

/// A tracked word whose second half is drawn at the pen, in the same font and
/// in another, stays one word.
#[test]
fn test_a_tracked_word_drawn_in_two_parts_is_one_word() {
    for between in ["", "/F2 12 Tf"] {
        let page =
            document(&format!("BT /F1 12 Tf 3 Tc 100 720 Td (HEAD) Tj {between} (ING) Tj ET"));
        assert_eq!(page.extract_text(0).unwrap().trim_end(), "HEADING", "{between:?}");
    }
}

/// A part of a tracked word set a little back from the pen, no further from
/// the last letter than the letters are from each other, continues the word.
#[test]
fn test_a_tracked_word_continued_short_of_the_pen_is_one_word() {
    // HEAD is 2.778 em wide and has three gaps of 4 pt; the pen is 4 pt on.
    let end = 100.0 + 2.778 * 12.0 + 12.0;
    let page = document(&format!(
        "BT /F1 12 Tf 4 Tc 1 0 0 1 100 720 Tm (HEAD) Tj 1 0 0 1 {} 720 Tm (ING) Tj ET",
        end + 3.0
    ));
    assert_eq!(page.extract_text(0).unwrap().trim_end(), "HEADING");
}

/// A run that ends in the gap of another one, or is too far off to join it,
/// leaves that one its last glyph and no less.
#[test]
fn test_the_spacing_is_taken_off_once() {
    let page = |tc: f32, font: &str, x: f32| {
        spans(&document(&format!(
            "BT /F1 12 Tf {tc} Tc 1 0 0 1 100 720 Tm (\\)) Tj \
             {font} 12 Tf 0 Tc 1 0 0 1 {x} 720 Tm (g) Tj ET"
        )))
    };
    let expected =
        |x: f32, width: f32| [(")".to_string(), 100.0, 4.0), ("g".to_string(), x, width)];
    assert_eq!(page(12.0, "/F2", 111.2), expected(111.2, 7.3));
    assert_eq!(page(53.3, "/F2", 149.0), expected(149.0, 7.3));
    assert_eq!(page(53.3, "/F1", 149.0), page(0.0, "/F1", 149.0));
}

/// The dots of a contents line are spread by `Tc`, and the number stands a
/// little past the last one's spacing: it stays on its line, whether one
/// operator shows the dots or each four are placed for themselves.
#[test]
fn test_a_contents_line_keeps_its_number_after_spread_dots() {
    // The titles, each with its width and the gap before the dots.
    let entries = [
        ("Fancy words", 60.7),
        ("Lemniscate", 55.1),
        ("Centillions", 50.1),
        ("Golden section", 70.7),
        ("Rings of a prince", 79.0),
        ("A sieve", 36.8),
    ];
    // Four dots, each advancing by 0.278 em and spread by 0.3858 em, and
    // 0.012 em more before the next four.
    let four = 4.0 * (2.78 + 3.858) + 0.12;
    let mut read = Vec::new();
    let mut expected = Vec::new();
    for in_pieces in [false, true] {
        let mut content = String::new();
        // A long list: its numbers are many enough to be taken for a column.
        for row in 0..30 {
            let (title, width) = entries[row % entries.len()];
            let y = 700 - 12 * row;
            let fours = ((240.0 - width) / four) as usize;
            let start = 312.0 - fours as f64 * four;
            let shown = if in_pieces {
                format!("(....) Tj {four:.3} 0 Td ").repeat(fours)
            } else {
                format!("[{}] TJ", "(....) -12 ".repeat(fours))
            };
            content.push_str(&format!(
                "BT /F1 10 Tf 1 0 0 1 72 {y} Tm 0 Tc ({title}) Tj \
                 1 0 0 1 {start:.3} {y} Tm 3.858 Tc {shown} \
                 1 0 0 1 320 {y} Tm 0 Tc ({}) Tj ET\n",
                row + 1
            ));
            // The first dots of a leader in pieces read as spaced ones,
            // which has nothing to do with where its box ends.
            let (spaced, dots) = if in_pieces { (". . . ", 3) } else { ("", 0) };
            let leader = ".".repeat(4 * fours - dots);
            expected.push(format!("{title} {spaced}{leader} {}", row + 1));
        }
        let text = document(&content).extract_text(0).unwrap();
        read.extend(text.lines().map(String::from));
    }
    assert_eq!(read, expected);
}

/// A Type 1 charstring that fills a box 300 units wide from `bottom` to `top`.
fn filled_box(bottom: i32, top: i32) -> Vec<u8> {
    let (hsbw, rmoveto, hlineto, vlineto, closepath, endchar) = (13, 21, 6, 7, 9, 14);
    [
        num(0),
        num(889),
        vec![hsbw],
        num(0),
        num(bottom),
        vec![rmoveto],
        num(300),
        vec![hlineto],
        num(top - bottom),
        vec![vlineto],
        num(-300),
        vec![hlineto, closepath, endchar],
    ]
    .concat()
}

/// The upper end, a straight piece and the middle of a brace, each drawn below
/// its baseline as an extension font sets them.
fn brace_font() -> Vec<Vec<u8>> {
    let program = build_pfa(
        &[
            ("bracelefttp", filled_box(-910, 0)),
            ("braceleftmid", filled_box(-1810, 10)),
            ("braceex", filled_box(-310, 10)),
        ],
        &[
            (b'8', "bracelefttp"),
            (b'<', "braceleftmid"),
            (b'>', "braceex"),
        ],
    );
    let clear = program.windows(5).position(|w| w == b"eexec").unwrap() + 6;
    let lengths = format!("/Length1 {clear} /Length2 {} /Length3 0", program.len() - clear);
    let characters = b"1 begincodespacerange <00> <FF> endcodespacerange \
        3 beginbfchar <38> <23A7> <3C> <23A8> <3E> <23AA> endbfchar";
    vec![
        b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Braces /FirstChar 56 /LastChar 62 \
          /Widths [889 0 0 0 889 0 889] /FontDescriptor 7 0 R /ToUnicode 9 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /ABCDEF+Braces /Flags 4 /ItalicAngle 0 /StemV 40 \
          /FontBBox [0 -2959 1387 40] /Ascent 40 /Descent -2959 /CapHeight 40 /FontFile 8 0 R >>"
            .to_vec(),
        stream_body(&lengths, &program),
        stream_body("", characters),
    ]
}

/// The first case of a definition by cases stands beside a straight piece of
/// the brace. A kern of a thirtieth of a point after that piece is no gap to
/// measure from, and the case keeps its first letter.
#[test]
fn test_a_kern_after_a_brace_piece_takes_no_letter_from_its_line() {
    let fonts = "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >>";
    let content = "BT /F1 9.96264 Tf 256.08 443.04 Td (w =) Tj \
        /F2 9.96264 Tf 17.2801 23.4 Td [(8)-3.33031] TJ 0 -8.88008 Td [(>)-3.33031] TJ \
        0 -3 Td [(<)-3.33031] TJ /F1 9.96264 Tf 8.87969 2.51985 Td (d) Tj \
        /F1 6.97385 Tf 5.54 -1.43984 Td (g) Tj \
        /F1 9.96264 Tf 43.68 1.43984 Td (, a < 1) Tj ET";
    let page = one_page(fonts, content, HELVETICA, brace_font());
    let document = PdfDocument::from_bytes(page).unwrap();
    assert_eq!(document.extract_text(0).unwrap(), "⎪dg , a < 1\n⎧\nw = ⎨");
}

/// The words of the page.
fn words(document: &PdfDocument) -> Vec<String> {
    let words = document.extract_words(0).unwrap();
    words.into_iter().map(|w| w.text).collect()
}

/// An equation editor draws the brackets of `(x) + (y) >` as one string, the
/// signs as another and the letters as a third, each spread to its places. The
/// string of the brackets is cut at the letters, and its last bracket ends at
/// its glyph where the sign is placed in its spacing, though the string of the
/// sign starts far before.
#[test]
fn test_the_last_piece_of_a_cut_run_ends_at_its_glyph() {
    // At 10 pt a bracket is 3.33 wide, a letter 5 and a sign 5.84; `>` stands
    // 3.2 after the last bracket, whose spacing is 5.2.
    let page = document(
        "BT /F1 10 Tf 5.2 Tc 1 0 0 1 100 700 Tm [(\\(\\)) -900 (\\(\\))] TJ \
         18.4 Tc 1 0 0 1 116.86 700 Tm (+>) Tj \
         21.06 Tc 1 0 0 1 103.4 700 Tm (xy) Tj ET",
    );
    assert_eq!(page.extract_text(0).unwrap().trim_end(), "(x) + (y) >");
    assert_eq!(words(&page), ["(x)", "+", "(y)", ">"]);
    let inked: Vec<_> = spans(&page)
        .into_iter()
        .filter(|(text, ..)| !text.trim().is_empty())
        .collect();
    assert_eq!(
        inked,
        [
            ("(x)".to_string(), 100.0, 11.9),
            ("+".to_string(), 116.9, 5.8),
            ("(y)".to_string(), 126.1, 11.9),
            // Nothing is placed in the spacing after the sign: it keeps it.
            (">".to_string(), 141.1, 24.2),
        ]
    );
}

/// Two glyphs in one string, spread wider than words are: the run after them,
/// set back by more than a kern to half an em from the glyph, has that gap.
#[test]
fn test_a_run_placed_well_short_of_the_pen_keeps_its_gap_after_two_glyphs() {
    let page = document(
        "BT /F1 15 Tf 10.29 Tc 1 0 0 1 299.35 690 Tm (\\(\\)) Tj \
         0 Tc 1 0 0 1 327.13 690 Tm (>) Tj ET",
    );
    assert_eq!(page.extract_text(0).unwrap().trim_end(), "() >");
    assert_eq!(words(&page), ["()", ">"]);
}

/// A part of a tracked word set back from the pen, near or far, by a `Tm`
/// continues the word: letters a word space apart at most are one word.
#[test]
fn test_a_tracked_word_continued_well_short_of_the_pen_is_one_word() {
    // The pen stands at 149.336, the ink of `D` ends at 145.336.
    for x in [143.336, 145.336, 145.836, 146.836, 147.536, 148.336] {
        let page = document(&format!(
            "BT /F1 12 Tf 4 Tc 1 0 0 1 100 720 Tm (HEAD) Tj 1 0 0 1 {x} 720 Tm (ING) Tj ET"
        ));
        assert_eq!(page.extract_text(0).unwrap().trim_end(), "HEADING", "at {x}");
    }
}

/// The number after a leader, set back inside the spacing after its last dot,
/// leaves the dots whole, however wide they are spread.
#[test]
fn test_a_number_set_back_into_a_leader_leaves_its_dots_whole() {
    for (tc, set_back) in [(3.858, 2.0), (3.858, 3.0), (8.0, 2.0), (8.0, 3.0)] {
        let x = 100.0 + 8.0 * (2.78 + tc) - set_back;
        let page = document(&format!(
            "BT /F1 10 Tf {tc} Tc 1 0 0 1 100 700 Tm (........) Tj \
             0 Tc 1 0 0 1 {x} 700 Tm (5) Tj ET"
        ));
        assert_eq!(
            page.extract_text(0).unwrap().trim_end(),
            "........5",
            "Tc {tc}, set back {set_back}"
        );
    }
}

/// The same with the size in the text matrix and the letters loosely set. The
/// spaces in the brackets are only what the letter's place reads as today.
#[test]
fn test_a_sign_after_a_cut_run_keeps_its_gap_at_a_size_set_by_the_matrix() {
    let page = document(
        "BT /F1 1 Tf 0.686 Tc 15 0 0 15 224.38 690 Tm \
         [(A) 92.6 (\\(\\)) -485.1 (B) 138.4 (\\(\\))] TJ \
         3.357 Tc 15 0 0 15 268.12 690 Tm (+>) Tj 15 0 0 15 248.69 690 Tm (gg) Tj ET",
    );
    assert_eq!(page.extract_text(0).unwrap().trim_end(), "A(g) + B( g ) >");
    assert_eq!(words(&page), ["A(g)", "+", "B(", "g)", ">"]);
}

/// A leader drawn two dots at a time keeps the spacing after its last dot too.
#[test]
fn test_a_number_set_back_into_a_leader_in_pieces_stands_at_its_dots() {
    let page = document(&format!(
        "BT /F1 10 Tf 8 Tc 1 0 0 1 100 700 Tm (..) Tj {} \
         0 Tc 1 0 0 1 270.48 700 Tm (5) Tj ET",
        "21.56 0 Td (..) Tj ".repeat(7)
    ));
    assert_eq!(page.extract_text(0).unwrap().trim_end(), "................5");
}
