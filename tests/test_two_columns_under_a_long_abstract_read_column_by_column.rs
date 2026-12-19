//! A journal's first page: a title, an abstract set across the full measure
//! in many runs, then a two-column body over a block of footnotes. The right
//! column's first lines share the left column's baselines; below them it
//! changes to a smaller size and pitch under a centred heading. The columns
//! hold under half of the page's runs, but they fill the band they stand in:
//! the body reads down the left column and then down the right, never line
//! by line across the gutter.

mod common;

use common::text_pages::{bold, line, raised, text_pdf, width, Line};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const WORDS: [&str; 12] = [
    "the", "study", "measured", "every", "sample", "under", "light", "and", "found", "small",
    "change", "over",
];

/// Synthetic prose that starts with `tag` and runs as near `target` points
/// wide at `size` as whole words allow, never wider.
fn prose(tag: &str, size: f32, target: f32) -> String {
    let mut out = tag.to_string();
    for k in 0.. {
        let next = format!("{out} {}", WORDS[k % WORDS.len()]);
        if width(&next, size) > target {
            break;
        }
        out = next;
    }
    out
}

/// A line of `size` at `(x, y)`, `target` wide, drawn in one run, or with a
/// reference mark raised half a line in the middle (three runs).
fn body_line(runs: &mut Vec<Line>, x: f32, y: f32, size: f32, target: f32, tag: &str, mark: bool) {
    if !mark {
        runs.push(line(x, y, size, &prose(tag, size, target)));
        return;
    }
    let head = prose(tag, size, target * 0.45);
    let head_w = width(&head, size);
    runs.push(line(x, y, size, &head));
    let mark_size = size * 0.58;
    runs.push(raised(x + head_w, y, mark_size, size * 0.33, "4"));
    let tail_x = x + head_w + width("4", mark_size);
    runs.push(line(tail_x, y, size, &prose(" and", size, target - (tail_x - x))));
}

fn page() -> Vec<u8> {
    let mut runs = vec![
        line(228.0, 727.6, 19.0, "Original Work"),
        line(53.0, 685.5, 18.5, "A Title of Three Lines Over the Page"),
        line(63.0, 666.0, 18.5, "Set in Large Type Across the"),
        line(84.0, 646.5, 18.5, "Whole Measure of the Page"),
        line(92.8, 621.5, 11.5, "First Author, Second Author, Third Author, Fourth Author"),
        line(71.7, 608.5, 11.5, "Fifth Author, Sixth Author, Seventh Author, Eighth Author"),
    ];
    // The abstract: 17 lines across the measure, some opening on a bold
    // label, some carrying a raised mark.
    for k in 0..17 {
        let y = 576.7 - 12.0 * k as f32;
        match k {
            0 | 2 | 15 => {
                runs.push(bold(46.0, y, 10.0, "Label"));
                body_line(&mut runs, 76.0, y, 10.0, 464.0, &format!("A{k}"), k == 2);
            },
            _ => body_line(&mut runs, 58.0, y, 10.0, 482.0, &format!("A{k}"), k % 4 == 1),
        }
    }
    runs.push(bold(112.7, 364.7, 10.0, "Key Words:"));
    runs.push(line(165.0, 364.7, 10.0, " first term "));
    runs.push(line(249.5, 364.7, 10.0, " second term "));
    runs.push(line(341.0, 364.7, 10.0, " third term of the list"));
    // The left column: 17 lines at 11.5 pt pitch.
    for k in 0..17 {
        let y = 331.18 - 11.5 * k as f32;
        body_line(&mut runs, 46.0, y, 9.5, 236.0, &format!("L{k}"), k % 3 == 2);
    }
    // The right column: four lines on the left column's baselines and a
    // short last line, a heading, then ten smaller lines at their own pitch.
    for k in 0..4 {
        let y = 331.17 - 11.5 * k as f32;
        body_line(&mut runs, 304.0, y, 9.5, 236.0, &format!("R{k}"), false);
    }
    runs.push(line(304.0, 285.15, 9.5, "R4 the end of it."));
    runs.push(line(399.6, 259.7, 11.5, "Methods"));
    runs.push(line(304.0, 243.7, 10.5, "Study Group"));
    for k in 0..10 {
        let y = 232.68 - 9.5 * k as f32;
        body_line(&mut runs, 304.0, y, 8.5, 236.0, &format!("S{k}"), false);
    }
    // Footnotes across the measure, and a folio.
    for k in 0..11 {
        let y = 116.0 - 9.0 * k as f32;
        body_line(&mut runs, 54.0, y, 8.0, 484.0, &format!("F{k}"), false);
    }
    runs.push(line(560.0, 22.0, 8.0, "1"));
    text_pdf(&[runs], &[])
}

/// The tags of the body lines, in the order they are read.
fn tags(out: &str) -> Vec<String> {
    out.split_whitespace()
        .filter(|w| {
            let mut c = w.chars();
            matches!(c.next(), Some('L' | 'R' | 'S'))
                && c.clone().next().is_some()
                && c.all(|d| d.is_ascii_digit())
        })
        .map(str::to_string)
        .collect()
}

fn assert_column_by_column(surface: &str, out: &str) {
    let expected: Vec<String> = (0..17)
        .map(|k| format!("L{k}"))
        .chain((0..5).map(|k| format!("R{k}")))
        .chain((0..10).map(|k| format!("S{k}")))
        .collect();
    assert_eq!(tags(out), expected, "{surface}: the body is not read column by column: {out}");
}

#[test]
fn test_two_columns_under_a_long_abstract_read_column_by_column_in_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_column_by_column("text", &text);
    // The abstract above them reads in its own order, line after line.
    let abstract_tags: Vec<&str> = text
        .split_whitespace()
        .filter(|w| w.len() > 1 && w.starts_with('A') && w[1..].chars().all(|c| c.is_ascii_digit()))
        .collect();
    let expected: Vec<String> = (0..17).map(|k| format!("A{k}")).collect();
    assert_eq!(abstract_tags, expected, "text: the abstract's lines are out of order: {text}");
}

#[test]
fn test_two_columns_under_a_long_abstract_read_column_by_column_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_column_by_column("markdown", &md);
}
