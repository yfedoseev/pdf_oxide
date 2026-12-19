//! A raised citation drawn in several pieces (numbers in a link colour, a
//! dash or comma in black between them) belongs to the line its base is on:
//! every piece is read on that line, whole and in order, and the paragraph
//! stays one paragraph. Each piece keeps the place it is drawn at. All text
//! is invented.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Helvetica advance of `the harbour wall` at 10 pt.
const BASE_END: f32 = 72.0 + 76.13;

/// A three-line paragraph whose last line ends `the harbour wall`, then
/// `pieces` raised 3.5 pt at 7 pt, alternately in a link blue and in black,
/// then `. It was built in a year.` back on the line at `tail_x`. `between`
/// is drawn between the base and the first piece.
fn paragraph_with(between: &str, pieces: &[&str], tail_x: f32) -> PdfDocument {
    let mut content = String::from(
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm (The boats come into the bay at dawn and tie up) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 688 Tm (along the stone quay that runs out from the town to) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 72 676 Tm (the harbour wall) Tj ",
    );
    content.push_str(between);
    content.push_str(&format!("1 0 0 1 {BASE_END} 679.5 Tm /F1 7 Tf "));
    for (i, piece) in pieces.iter().enumerate() {
        let colour = if i % 2 == 0 { "0 0 1 rg" } else { "0 g" };
        content.push_str(&format!("{colour} ({piece}) Tj "));
    }
    content.push_str(&format!(
        "0 g /F1 10 Tf 1 0 0 1 {tail_x} 676 Tm (. It was built in a year.) Tj ET\n"
    ));
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

fn paragraph(pieces: &[&str], tail_x: f32) -> PdfDocument {
    paragraph_with("", pieces, tail_x)
}

/// `citation` reads right after `wall` and before the sentence's end on the
/// text, Markdown and HTML surfaces.
fn assert_on_every_surface(doc: &PdfDocument, citation: &str) {
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        let mut plain = String::new();
        let mut in_tag = false;
        for c in out.chars() {
            match c {
                '<' => in_tag = true,
                '>' if in_tag => in_tag = false,
                '^' | '*' | '_' => {},
                _ if !in_tag => plain.push(c),
                _ => {},
            }
        }
        let flat = plain.split_whitespace().collect::<Vec<_>>().join(" ");
        let at = flat
            .find("harbour wall")
            .unwrap_or_else(|| panic!("{name}: the base is lost: {out:?}"));
        let rest = flat[at + "harbour wall".len()..].trim_start();
        assert!(
            rest.starts_with(citation),
            "{name}: the citation is read whole after its base: {out:?}"
        );
        let end = flat.find("It was built").expect("the sentence's end");
        assert!(at < end, "{name}: {out:?}");
    }
}

/// The baselines the spans report: each raised piece above its base's.
fn assert_pieces_raised(doc: &PdfDocument, text: &str) {
    let spans = doc.extract_spans(0).expect("spans");
    let base = spans
        .iter()
        .find(|s| s.text.contains("wall"))
        .expect("the base")
        .bbox
        .y;
    let pieces: Vec<_> = spans
        .iter()
        .filter(|s| s.font_size < 8.0 && s.text.contains(text))
        .collect();
    assert!(!pieces.is_empty(), "no piece {text:?}: {spans:?}");
    for piece in pieces {
        assert!(piece.bbox.y > base, "{:?} at {}, its base at {base}", piece.text, piece.bbox.y);
    }
}

#[test]
fn test_a_citation_range_in_three_pieces_reads_whole_on_every_surface() {
    let doc = paragraph(&["42", "\\226", "46"], 170.0);
    assert_on_every_surface(&doc, "42\u{2013}46");
}

#[test]
fn test_a_citation_list_in_pieces_reads_whole_on_every_surface() {
    let doc = paragraph(&["16,", " ", "25,", " ", "61"], 190.0);
    assert_on_every_surface(&doc, "16, 25, 61");
}

#[test]
fn test_a_citation_in_one_piece_reads_on_its_line() {
    let doc = paragraph(&["42\\22646"], 170.0);
    assert_on_every_surface(&doc, "42\u{2013}46");
}

#[test]
fn test_a_paragraph_with_a_citation_in_pieces_stays_one_paragraph() {
    let doc = paragraph(&["42", "\\226", "46"], 170.0);
    let opts = ConversionOptions::default();
    let markdown = doc.to_markdown(0, &opts).expect("markdown");
    assert_eq!(markdown.trim().split("\n\n").count(), 1, "{markdown:?}");
    let html = doc.to_html(0, &opts).expect("html");
    assert_eq!(html.matches("<p").count(), 1, "{html:?}");
}

#[test]
fn test_every_piece_of_a_raised_citation_keeps_its_drawn_height() {
    let doc = paragraph(&["42", "\\226", "46"], 170.0);
    assert_pieces_raised(&doc, "42");
    assert_pieces_raised(&doc, "46");
}

#[test]
fn test_a_space_run_between_the_base_and_its_citation_changes_nothing() {
    for between in ["( ) Tj ", "/F1 8 Tf ( ) Tj "] {
        let doc = paragraph_with(between, &["42", "\\226", "46"], 170.0);
        assert_pieces_raised(&doc, "46");
        assert_on_every_surface(&doc, "42\u{2013}46");
    }
}

/// Lines beside an initial two lines tall are no script of it: the first
/// line's words, drawn in two colours, keep their baseline and read in
/// order, and the second line is not read through them.
#[test]
fn test_a_line_beside_a_drop_cap_is_not_read_as_a_script_in_pieces() {
    let mut content = String::from("BT /F1 24 Tf 1 0 0 1 100 500 Tm (W) Tj ET\n");
    content += "BT /F1 10 Tf 1 0 0 1 124 512 Tm ";
    for (i, word) in ["hen", "the", "tide", "turns"].iter().enumerate() {
        let colour = if i % 2 == 0 { "0 0 1 rg" } else { "0 g" };
        content += &format!("{colour} ({word} ) Tj ");
    }
    content += "ET\n";
    content += "0 g BT /F1 10 Tf 1 0 0 1 124 500 Tm (the boats leave the quay again) Tj ET\n";
    let doc = PdfDocument::from_bytes(common::one_page(&content)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    for word in ["hen", "tide", "turns"] {
        let run = spans.iter().find(|s| s.text.contains(word)).expect("word");
        assert!((run.bbox.y - 512.0).abs() < 0.5, "{word} at {}", run.bbox.y);
    }
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("hen the tide turns"), "{text:?}");
    assert!(text.contains("the boats leave the quay"), "{text:?}");
}

/// One run per entry `(text, x, baseline, size)` in Helvetica.
fn runs(entries: &[(&str, f32, f32, f32)]) -> PdfDocument {
    let content: String = entries
        .iter()
        .map(|(t, x, y, size)| format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"))
        .collect();
    PdfDocument::from_bytes(common::one_page(&content)).expect("open")
}

/// An exponent with a script of its own: `3` raised over `g`, `a-2` raised
/// again over the `3`, then `-k` back on the `3`'s level, and the line going
/// on at the larger size half a point after it: no word space is read
/// before the sign.
#[test]
fn test_a_second_level_piece_taken_to_its_line_takes_no_space_before_a_sign() {
    let doc = runs(&[
        ("Then", 72.0, 500.0, 10.0),
        ("g", 100.0, 500.0, 10.0),
        ("3", 105.6, 504.0, 7.0),
        ("a", 109.5, 507.0, 5.0),
        ("-", 112.3, 507.0, 5.0),
        ("2", 114.0, 507.0, 5.0),
        ("-k", 116.8, 504.0, 7.0),
        ("(tz) is the rise.", 121.2, 500.0, 10.0),
    ]);
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("g3a-2-k(tz)"), "{text:?}");
}

/// A base with a superscript that has one of its own, `R` with `N` raised
/// and `2` raised again over the `N`: the `2` keeps its height over the `N`.
#[test]
fn test_a_script_of_a_script_keeps_its_height_over_its_base() {
    let doc = runs(&[
        ("in the space", 72.0, 500.0, 10.0),
        ("R", 135.0, 500.0, 10.0),
        ("N", 142.3, 504.0, 7.0),
        ("2", 147.4, 507.5, 5.0),
        ("of points.", 152.0, 500.0, 10.0),
    ]);
    let spans = doc.extract_spans(0).expect("spans");
    let y = |size: f32| {
        spans
            .iter()
            .find(|s| (s.font_size - size).abs() < 0.5)
            .unwrap_or_else(|| panic!("no run at {size} pt: {spans:?}"))
            .bbox
            .y
    };
    assert!(y(5.0) - y(7.0) > 2.0, "N at {}, its script at {}: {spans:?}", y(7.0), y(5.0));
}
