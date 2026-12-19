//! Two justified columns on one baseline grid, the left column drawn whole
//! before the right. Each left line ends on a word space that word spacing
//! (`Tw`) stretches to fill the measure, so the run's advance reaches the
//! right column's first glyph while its ink ends a gutter short of it. The
//! columns read whole, one after the other, and a word broken at a line-end
//! hyphen is closed against the next line of its own column.

mod common;

use common::text_pages::width;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 8.0;
const PITCH: f32 = 9.0;
const TOP: f32 = 700.0;
const LEFT_X: f32 = 72.0;
const RIGHT_X: f32 = 300.0;

/// The left column: every third line ends on a hyphen that breaks a word.
fn left_lines() -> Vec<String> {
    (0..12)
        .map(|k| match k % 3 {
            0 => format!("L{k} the office shall keep a full record of each orga-"),
            1 => "nization it serves in the region and ".to_string(),
            _ => format!("L{k} report on the work done in the last year "),
        })
        .collect()
}

fn right_lines() -> Vec<String> {
    (0..12)
        .map(|k| match k % 3 {
            0 => format!("R{k} and with every other board of the adminis-"),
            1 => "tration that takes part in the review ".to_string(),
            _ => format!("R{k} as the rules of the program set out "),
        })
        .collect()
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

/// A run at `(x, y)`; a line ending on a space is justified: its word spaces
/// widen so that the run's advance ends half a point short of `RIGHT_X`.
fn run(content: &mut String, x: f32, y: f32, text: &str, justify: bool) {
    let spaces = text.matches(' ').count() as f32;
    let tw = if justify && text.ends_with(' ') && spaces > 0.0 {
        ((RIGHT_X - 0.5 - x) - width(text, SIZE)) / spaces
    } else {
        0.0
    };
    content.push_str(&format!(
        "BT /F1 {SIZE} Tf {tw:.3} Tw 1 0 0 1 {x} {y} Tm ({}) Tj ET\n",
        escape(text)
    ));
}

fn page() -> Vec<u8> {
    let mut content = String::new();
    // The left column first, all of it; then the right column.
    for (k, text) in left_lines().iter().enumerate() {
        run(&mut content, LEFT_X, TOP - PITCH * k as f32, text, true);
    }
    for (k, text) in right_lines().iter().enumerate() {
        run(&mut content, RIGHT_X, TOP - PITCH * k as f32, text, false);
    }
    common::one_page(&content)
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_string).collect()
}

/// The column's words, each hyphen-broken word made whole.
fn column_words(lines: &[String]) -> Vec<String> {
    let mut out = String::new();
    for l in lines {
        if let Some(stem) = l.strip_suffix('-') {
            out.push_str(stem);
        } else {
            out.push_str(l);
            out.push(' ');
        }
    }
    words(&out)
}

fn assert_reads_column_by_column(surface: &str, out: &str) {
    let got = words(out);
    for (side, expected) in [
        ("left", column_words(&left_lines())),
        ("right", column_words(&right_lines())),
    ] {
        let found = got
            .windows(expected.len())
            .any(|w| w == expected.as_slice());
        assert!(found, "{surface}: the {side} column does not read whole and in order: {out}");
    }
}

#[test]
fn test_a_justified_columns_last_word_space_does_not_reach_the_next_column() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_reads_column_by_column("text", &text);
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_reads_column_by_column("markdown", &md);
}

/// No run is drawn across the gutter: each line's run ends in its column.
#[test]
fn test_a_justified_columns_runs_stay_in_their_column() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    for span in doc.extract_spans(0).unwrap() {
        if span.text.trim().is_empty() {
            continue;
        }
        let starts_left = span.bbox.x < RIGHT_X - 1.0;
        let reaches_right = span.text.contains('R');
        assert!(!(starts_left && reaches_right), "a run joins the two columns: {:?}", span.text);
    }
}
