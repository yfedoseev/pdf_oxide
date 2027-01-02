//! A field's value over a table is left out of the text when the words of the
//! cell it lies in spell it. Whether they do is looked for in bounded time.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;
use std::time::{Duration, Instant};

/// A ruled table of two rows and two columns whose first cell holds `words`,
/// with a form field of `value` over that cell.
fn table_under_a_field(words: &str, value: &str) -> PdfDocument {
    let (middle, right) = (450, 550);
    let rules: String = [
        (50, 700, right, 700),
        (50, 670, right, 670),
        (50, 640, right, 640),
        (50, 700, 50, 640),
        (middle, 700, middle, 640),
        (right, 700, right, 640),
    ]
    .iter()
    .map(|(x0, y0, x1, y1)| format!("{x0} {y0} m {x1} {y1} l S\n"))
    .collect();
    let content = format!(
        "0.5 w\n{rules}BT /F1 4 Tf 1 0 0 1 54 688 Tm ({words}) Tj \
         1 0 0 1 54 658 Tm (left) Tj 1 0 0 1 {} 658 Tm (right) Tj ET",
        middle + 4
    );
    let plain = |body: String| body.into_bytes();
    let objects = [
        plain("<< /Type /Catalog /Pages 2 0 R >>".into()),
        plain("<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        plain(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>",
            right + 50
        )),
        stream_body("", content.as_bytes()),
        plain("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into()),
        plain(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f) /DA (/Helv 4 Tf) \
             /Rect [60 672 {} 688] /V ({value}) >>",
            middle - 10
        )),
    ];
    let numbered: Vec<_> = (1..).zip(objects).map(|(n, body)| (n, 0, body)).collect();
    PdfDocument::from_bytes(build_pdf_from_objects(&numbered)).expect("open")
}

/// How often the value stands in the page's text as a word of its own.
fn shown(words: &str, value: &str) -> usize {
    let text = table_under_a_field(words, value)
        .extract_text(0)
        .expect("read");
    text.split_whitespace()
        .filter(|word| *word == value)
        .count()
}

/// `A` and `AA` over and over.
fn ones_and_twos() -> String {
    vec!["A AA"; 42].join(" ")
}

/// The value ends in a letter the cell has not: there are as many ways to
/// spell what comes before it as there are sums of ones and twos.
#[test]
fn test_a_word_that_no_cell_spells_is_given_up_in_time() {
    let started = Instant::now();
    assert_eq!(shown(&ones_and_twos(), &format!("{}B", "A".repeat(59))), 1);
    let took = started.elapsed();
    assert!(took < Duration::from_secs(20), "{took:?}");
}

/// A value the cell's words do spell is the cell's text, not shown twice.
#[test]
fn test_a_word_that_the_cell_spells_is_left_to_the_cell() {
    assert_eq!(shown(&ones_and_twos(), &"A".repeat(60)), 0);
}
