//! Digits joined by the Arabic comma read in the order they are drawn.
//!
//! UAX #9 gives U+060C the class CS, and rule W4 turns a single common
//! separator between two numbers of one type into that type, so `٤،١٧٦` is one
//! number, left to right inside any line. ISO 32000-1:2008 §9.10 gives the
//! characters and not their order, so the order is the rule's. The comma was
//! not among the separators a number run may hold: the run was cut there and
//! its pieces swapped, or its digits reversed, a different way on each surface.

mod common;

use common::scripts::{em_width, type0_page, Placed};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CLUSTER: &str = "\u{0664}\u{060C}\u{0661}\u{0667}\u{0666}";
const SIZE: f32 = 12.0;

/// What each surface reads, one line per entry.
fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let options = ConversionOptions::default();
    let spans = doc.extract_spans(0).expect("spans");
    let lines = doc.extract_text_lines(0).expect("lines");
    let words = doc.extract_words(0).expect("words");
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
        ("plain text", doc.to_plain_text(0, &options).expect("plain")),
        (
            "lines",
            lines
                .iter()
                .map(|l| l.text.as_str())
                .collect::<Vec<_>>()
                .join("\n"),
        ),
        (
            "words",
            words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        ),
        (
            "spans",
            spans
                .iter()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(""),
        ),
    ]
}

fn assert_reads(pdf: Vec<u8>, expected: &str) {
    for (surface, read) in surfaces(pdf) {
        assert!(read.contains(expected), "{surface} reads {read:?}, not {expected:?}");
    }
}

#[test]
fn test_a_cluster_drawn_in_one_string_keeps_its_order() {
    let run = Placed {
        x: 100.0,
        y: 700.0,
        size: SIZE,
        text: CLUSTER.to_string(),
    };
    assert_reads(type0_page(&[run], false), CLUSTER);
}

#[test]
fn test_a_cluster_drawn_one_glyph_at_a_time_keeps_its_order() {
    let mut x = 100.0;
    let mut runs = Vec::new();
    for c in CLUSTER.chars() {
        runs.push(Placed {
            x,
            y: 700.0,
            size: SIZE,
            text: c.to_string(),
        });
        x += em_width(&c.to_string()) * SIZE;
    }
    assert_reads(type0_page(&runs, false), CLUSTER);
}

#[test]
fn test_a_cluster_inside_a_right_to_left_line_keeps_its_order() {
    // Logical order: first word, the number, second word. The glyphs stand on
    // the page in the opposite order of the words, each word's letters
    // reversed and the number's kept.
    let first = "\u{0643}\u{062A}\u{0627}\u{0628}";
    let second = "\u{0642}\u{0644}\u{0645}";
    let reversed = |w: &str| w.chars().rev().collect::<String>();
    let drawn = format!("{} {CLUSTER} {}", reversed(second), reversed(first));
    let run = Placed {
        x: 100.0,
        y: 700.0,
        size: SIZE,
        text: drawn,
    };
    let read = surfaces(type0_page(&[run], false));
    let logical = format!("{first} {CLUSTER} {second}");
    for (surface, text) in read {
        if surface == "text" || surface == "markdown" || surface == "html" {
            assert!(text.contains(&logical), "{surface} reads {text:?}, not {logical:?}");
        }
    }
}

/// The shape the defect was first seen in: a smaller, lowered cluster after a base,
/// as a subscript sits. In one string, and one glyph at a time.
#[test]
fn test_a_subscript_cluster_after_a_base_keeps_its_order() {
    let base = Placed {
        x: 100.0,
        y: 700.0,
        size: SIZE,
        text: "F".to_string(),
    };
    let start = 100.0 + em_width("F") * SIZE;
    let small = SIZE * 0.7;
    let one_string = Placed {
        x: start,
        y: 697.0,
        size: small,
        text: CLUSTER.to_string(),
    };
    assert_reads_in_prose_surfaces(type0_page(&[base, one_string], false));

    let base = Placed {
        x: 100.0,
        y: 700.0,
        size: SIZE,
        text: "F".to_string(),
    };
    let mut x = start;
    let mut runs = vec![base];
    for c in CLUSTER.chars() {
        runs.push(Placed {
            x,
            y: 697.0,
            size: small,
            text: c.to_string(),
        });
        x += em_width(&c.to_string()) * small;
    }
    assert_reads_in_prose_surfaces(type0_page(&runs, false));
}

fn assert_reads_in_prose_surfaces(pdf: Vec<u8>) {
    for (surface, read) in surfaces(pdf) {
        if surface == "text" || surface == "markdown" || surface == "html" {
            assert!(read.contains(CLUSTER), "{surface} reads {read:?}");
        }
    }
}
