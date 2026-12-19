//! A right-to-left word a producer draws as two runs — its letters but the
//! last, then the last letter touching them on the left — reads whole and in
//! order on every surface, alone on its line or after another word.
//!
//! The second run lies left of the first, as the next run of a right-to-left
//! line does, and no space stands between them. Two ways of drawing it are
//! covered: each run in a text object of its own, and one `TJ` followed by a
//! `TD` back to the left (ISO 32000-1:2008 §9.4.2, §9.4.4).

mod common;

use common::scripts::{em_width, type0_page_from_stream, visual_order, ALL_SCRIPTS};
use pdf_oxide::PdfDocument;

const SIZE: f32 = 12.0;
const RIGHT: f32 = 540.0;

/// A page drawing `before` (if any) at the right margin, then `word` one
/// space to its left in two runs, the second drawn by `TD` back from the
/// first when `td_back`.
fn page(before: Option<&str>, word: &str, td_back: bool) -> Vec<u8> {
    let mut stream = String::new();
    let mut right = RIGHT;
    if let Some(b) = before {
        let x = right - em_width(b) * SIZE;
        stream.push_str(&format!(
            "BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} 700 Tm \u{27E8}{}\u{27E9} Tj ET\n",
            visual_order(b)
        ));
        right = x - em_width(" ") * SIZE;
    }
    let cut = word.char_indices().last().unwrap().0;
    let (head, tail) = word.split_at(cut);
    let head_x = right - em_width(head) * SIZE;
    let tail_x = head_x - em_width(tail) * SIZE;
    let (head, tail) = (visual_order(head), visual_order(tail));
    if td_back {
        stream.push_str(&format!(
            "BT /F1 {SIZE} Tf 1 0 0 1 {head_x:.2} 700 Tm [\u{27E8}{head}\u{27E9}] TJ \
             {:.2} 0 TD \u{27E8}{tail}\u{27E9} Tj ET\n",
            tail_x - head_x
        ));
    } else {
        for (x, t) in [(head_x, head), (tail_x, tail)] {
            stream.push_str(&format!(
                "BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} 700 Tm \u{27E8}{t}\u{27E9} Tj ET\n"
            ));
        }
    }
    type0_page_from_stream(&stream, false)
}

#[test]
fn test_a_right_to_left_word_drawn_in_two_runs_reads_whole() {
    let mut failures = Vec::new();
    for script in ALL_SCRIPTS.into_iter().filter(|s| s.rtl()) {
        let words = script.words();
        for before in [None, Some(words[0])] {
            for td_back in [false, true] {
                let doc = PdfDocument::from_bytes(page(before, words[1], td_back)).unwrap();
                let opts = Default::default();
                let expected = match before {
                    Some(b) => format!("{b} {}", words[1]),
                    None => words[1].to_string(),
                };
                for (surface, out) in [
                    ("text", doc.extract_text(0).unwrap()),
                    ("markdown", doc.to_markdown(0, &opts).unwrap()),
                    ("html", doc.to_html(0, &opts).unwrap()),
                ] {
                    if !out.contains(&expected) {
                        failures.push(format!(
                            "{script:?} before={} td_back={td_back} {surface}: want {expected:?} in {out:?}",
                            before.is_some()
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
