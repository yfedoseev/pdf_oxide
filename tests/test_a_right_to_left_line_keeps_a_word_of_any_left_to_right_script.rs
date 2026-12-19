//! A right-to-left line that holds a word of a left-to-right script keeps
//! that word as it is written, whatever the script: Cyrillic, Greek and
//! Chinese are left to right as Latin is (Unicode `Bidi_Class` L), and the
//! line is put back in logical order by the bidirectional algorithm.

mod common;

use common::scripts::{em_width, type0_page, Placed};
use pdf_oxide::PdfDocument;
use unicode_bidi::{BidiInfo, Level};

/// `text` as a right-to-left paragraph draws it: its characters in visual
/// order, left to right as they stand on the page.
fn visual(text: &str) -> String {
    let info = BidiInfo::new(text, Some(Level::rtl()));
    let para = &info.paragraphs[0];
    info.reorder_line(para, para.range.clone()).into_owned()
}

#[test]
fn test_a_right_to_left_line_keeps_a_word_of_any_left_to_right_script() {
    let mut failures = Vec::new();
    for line in [
        "المدينة London والنهر",
        "المدينة Москва والنهر",
        "המדינה Αθήνα והנהר",
        "העיר 東京 והנהר",
    ] {
        // One run a word, as most producers draw a right-to-left line: the
        // visual line's words, left to right as they stand.
        let mut runs = Vec::new();
        let mut x = 72.0;
        for word in visual(line).split(' ') {
            runs.push(Placed {
                x,
                y: 700.0,
                size: 12.0,
                text: word.to_string(),
            });
            x += (em_width(word) + em_width(" ")) * 12.0;
        }
        let doc = PdfDocument::from_bytes(type0_page(&runs, false)).unwrap();
        let opts = Default::default();
        for (surface, out) in [
            ("text", doc.extract_text(0).unwrap()),
            ("markdown", doc.to_markdown(0, &opts).unwrap()),
            ("html", doc.to_html(0, &opts).unwrap()),
        ] {
            // Bidi isolates and markup aside, the line's characters in
            // logical order.
            let plain: String = out
                .chars()
                .filter(|c| !matches!(c, '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}'))
                .collect();
            if !plain.contains(line) {
                failures.push(format!("{surface}: {line:?} read {:?}", plain.trim()));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
