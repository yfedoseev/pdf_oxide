//! An imprint page: under a small heading, two narrow blocks of addresses
//! stand side by side, each set as a text frame of its own (the right one a
//! fraction of a point higher), over a notice that runs the width of both.
//! Each block is read whole, the left one first, in the text and in the
//! HTML; no line of one block is joined to a line of the other.

mod common;

use common::text_pages::{line, text_pdf, Line};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 9.0;
const PITCH: f32 = 10.0;

fn left_block() -> Vec<&'static str> {
    vec![
        "Dr. Ada Northwood",
        "Polytechnic Institute of Lakeside",
        "School of Applied Teaching",
        "Harbour Road 33",
        "40100 Lakeside",
        "ada.northwood@lakeside.edu",
        "Prof. Bert Fairhill",
        "Centre for Numerics - B2",
        "Scientific Computing Group",
        "Polytechnic Institute of Lakeside",
        "40200 Lakeside Garden",
        "fairhill@lakeside.edu",
    ]
}

fn right_block() -> Vec<&'static str> {
    vec![
        "Prof. Cora Brookmere",
        "Department of Mathematics and Informatics",
        "Free University of Rivertown",
        "Elm Avenue 6",
        "30195 Rivertown",
        "brookmere@rivertown.edu",
        "Prof. Dan Westerly",
        "Department of Mathematics and Informatics",
        "Free University of Rivertown",
        "Elm Avenue 6",
        "30195 Rivertown",
        "westerly@rivertown.edu",
    ]
}

/// The notice under the blocks: lines across the width of both.
fn notice(count: usize, top: f32) -> Vec<Line> {
    (0..count)
        .map(|k| {
            line(
                51.0,
                top - PITCH * k as f32,
                SIZE,
                &format!("Line {k} of the notice runs across the page from the left margin to its right edge."),
            )
        })
        .collect()
}

fn page() -> Vec<u8> {
    let mut runs = vec![line(51.0, 608.0, SIZE, "Authors")];
    // Each block's two entries are a blank line apart; the right block sits
    // 0.8 pt higher than the left.
    let rows = |base: f32| (0..12).map(move |k| base - PITCH * (k + k / 6) as f32);
    for (text, y) in left_block().into_iter().zip(rows(598.0)) {
        runs.push(line(51.0, y, SIZE, text));
    }
    for (text, y) in right_block().into_iter().zip(rows(598.8)) {
        runs.push(line(227.0, y, SIZE, text));
    }
    runs.push(line(51.0, 440.0, SIZE, "A note for the reader"));
    runs.extend(notice(12, 430.0));
    runs.extend(notice(19, 299.0));
    text_pdf(&[runs], &[])
}

/// Where each of `lines` begins in `out`, in order, or a failure naming it.
fn positions(out: &str, lines: &[&str], surface: &str) -> Vec<usize> {
    let mut from = 0;
    lines
        .iter()
        .map(|l| {
            let at = out[from..]
                .find(l)
                .unwrap_or_else(|| panic!("{surface}: {l:?} missing or out of order: {out}"))
                + from;
            from = at + l.len();
            at
        })
        .collect()
}

#[test]
fn test_two_address_blocks_side_by_side_are_each_read_whole_in_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    let left = positions(&text, &left_block(), "text");
    let right = positions(&text, &right_block(), "text");
    assert!(
        left.last() < right.first(),
        "text: the left block is not read whole before the right: {text}"
    );
}

#[test]
fn test_two_address_blocks_side_by_side_are_each_read_whole_in_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let left = positions(&html, &left_block(), "html");
    let right = positions(&html, &right_block(), "html");
    assert!(
        left.last() < right.first(),
        "html: the left block is not read whole before the right: {html}"
    );
    // No element joins a line of one block to a line of the other.
    for element in html.lines() {
        let holds = |block: &[&str]| block.iter().any(|l| element.contains(l));
        assert!(
            !(holds(&left_block()) && holds(&right_block())),
            "html: one element holds lines of both blocks: {element}"
        );
    }
}
