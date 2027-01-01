//! The subscripts of several letters can be shown one after another, or by one string whose
//! character spacing leaves room for the letters. Each belongs to the letter it stands at.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const A: &str = "0 Tc 15 0 0 15 100 690 Tm (A) Tj ";
const B: &str = "0 Tc 15 0 0 15 140 690 Tm (B) Tj ";
const A2: &str = "0 Tc 8.7 0 0 8.7 110.3 686 Tm (2) Tj ";
const B2: &str = "0 Tc 8.7 0 0 8.7 150.3 686 Tm (2) Tj ";
/// Both subscripts, the second one 40 points from the first.
const BOTH: &str = "4.042 Tc 8.7 0 0 8.7 110.3 686 Tm (22) Tj ";

fn page(shows: &[&str]) -> PdfDocument {
    let content = format!("BT /F1 1 Tf {}ET", shows.concat());
    PdfDocument::from_bytes(one_page(&content)).expect("open")
}

#[test]
fn test_each_script_is_read_at_its_letter() {
    for shows in [
        &[A, A2, B, B2][..],
        &[A, B, A2, B2],
        &[A, B, BOTH],
        &[A2, B2, A, B],
        &[BOTH, A, B],
    ] {
        let doc = page(shows);
        assert_eq!(doc.extract_text(0).unwrap().trim_end(), "A\u{2082} B\u{2082}", "{shows:?}");
        let mut spans: Vec<_> = doc
            .extract_spans(0)
            .unwrap()
            .into_iter()
            .map(|span| (span.bbox.x.round() as i32, span.text, span.bbox.width.round() as i32))
            .collect();
        spans.sort();
        let at = |x, text: &str, width| (x, text.to_string(), width);
        assert_eq!(
            spans,
            [
                at(100, "A", 10),
                at(110, "\u{2082}", 5),
                at(140, "B", 10),
                at(150, "\u{2082}", 5)
            ],
            "{shows:?}"
        );
    }
}

/// Digits spread by the character spacing with nothing between them stay one run: a row of a
/// matrix in a formula.
#[test]
fn test_spread_digits_with_nothing_between_them_stay_one_run() {
    let doc = page(&[A, BOTH]);
    let spans = doc.extract_spans(0).unwrap();
    let texts: Vec<_> = spans.iter().map(|span| span.text.as_str()).collect();
    assert_eq!(texts, ["A", "2 2"]);
}

/// The spacing after the last script is no part of it: the text after its letter is not under it.
/// Raised scripts read as they do where each is shown after its letter.
#[test]
fn test_text_after_the_last_script_is_read_after_it() {
    let equals = "0 Tc 15 0 0 15 160 690 Tm (= C) Tj ";
    let raised = |x: &str, text: &str, spacing: &str| {
        format!("{spacing} Tc 8.7 0 0 8.7 {x} 696 Tm ({text}) Tj ")
    };
    let (first, second) = (raised("110.3", "2", "0"), raised("150.3", "2", "0"));
    let each_in_turn = page(&[A, &first, B, &second, equals]);
    let both = raised("110.3", "22", "4.042");
    for (scripts, text) in [
        (BOTH, "A\u{2082} B\u{2082} = C"),
        (&both, each_in_turn.extract_text(0).unwrap().trim_end()),
    ] {
        for shows in [
            [A, B, equals, scripts],
            [scripts, A, B, equals],
            [A, B, scripts, equals],
        ] {
            assert_eq!(page(&shows).extract_text(0).unwrap().trim_end(), text, "{shows:?}");
        }
    }
}

/// Digits spread under a line of larger text belong to a line of their own.
#[test]
fn test_spread_digits_under_a_line_of_larger_text_stay_one_run() {
    let under = "4.042 Tc 8.7 0 0 8.7 110.3 680 Tm (22) Tj ";
    let doc = page(&[A, B, under]);
    let texts: Vec<_> = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .map(|s| s.text)
        .collect();
    assert_eq!(texts, ["A B", "2 2"]);
}
