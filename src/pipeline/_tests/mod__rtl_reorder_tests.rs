use super::*;
use crate::geometry::Rect;
use crate::layout::TextSpan;

fn ordered(text: &str, x: f32, y: f32, order: usize) -> OrderedTextSpan {
    let span = TextSpan {
        text: text.to_string(),
        bbox: Rect::new(x, y, 10.0, 12.0),
        font_size: 12.0,
        ..TextSpan::default()
    };
    OrderedTextSpan::new(span, order)
}

// #557b: per-word RTL spans arrive in left-to-right reading order
// (x ascending). The pipeline must reverse the WORD order so md/html/
// plain-text read right-to-left, without char-flipping each word.
#[test]
fn reorder_rtl_word_runs_reverses_word_order() {
    // "اﻧﻮاع اﳋﻄﻮط اﻟﻌﺮﺑﻴﺔ": logical-first word "اﻧﻮاع" is rightmost.
    let mut v = vec![
        ordered("اﻟﻌﺮﺑﻴﺔ", 160.0, 700.0, 0),
        ordered(" ", 277.0, 700.0, 1),
        ordered("اﳋﻄﻮط", 288.0, 700.0, 2),
        ordered(" ", 409.0, 700.0, 3),
        ordered("اﻧﻮاع", 420.0, 700.0, 4),
    ];
    reorder_rtl_word_runs(&mut v);
    let texts: Vec<&str> = v.iter().map(|o| o.span.text.as_str()).collect();
    assert_eq!(texts, vec!["اﻧﻮاع", " ", "اﳋﻄﻮط", " ", "اﻟﻌﺮﺑﻴﺔ"]);
    // reading_order renumbered to match new sequence.
    assert!(v.iter().enumerate().all(|(i, o)| o.reading_order == i));
}

// LTR content must be left untouched.
#[test]
fn reorder_rtl_word_runs_leaves_ltr_alone() {
    let mut v = vec![
        ordered("The", 10.0, 700.0, 0),
        ordered(" ", 30.0, 700.0, 1),
        ordered("quick", 40.0, 700.0, 2),
    ];
    reorder_rtl_word_runs(&mut v);
    let texts: Vec<&str> = v.iter().map(|o| o.span.text.as_str()).collect();
    assert_eq!(texts, vec!["The", " ", "quick"]);
}
