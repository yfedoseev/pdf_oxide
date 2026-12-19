//! Words each placed by their own text matrix. Where the font's widths
//! claim less advance than the page steps between two words, the step is
//! what the page does, so the words keep the space between them. Where a
//! producer paints a word's first letter, returns to the same origin and
//! paints the whole word, the letter is read once.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// A page drawing `content` in `/F1`: Helvetica named, but every glyph from
/// 32 to 126 given the same width of 500, as a placeholder font is.
fn page(content: &str) -> Vec<u8> {
    let widths = vec!["500"; 95].join(" ");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 \
                 /LastChar 126 /Widths [{widths}] >>"
            )
            .into_bytes(),
        ),
    ])
}

fn text(content: &str) -> String {
    PdfDocument::from_bytes(page(content))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// Each word with its origin and the horizontal scale set before it: every
/// step is about 4 pt more than the scaled widths claim, and "boat" claims
/// more than its step unscaled.
const LINE: [(&str, f32, Option<u32>); 8] = [
    ("The", 100.0, Some(120)),
    ("boat", 122.0, Some(70)),
    ("left", 140.0, Some(90)),
    ("the", 162.0, None),
    ("quay", 180.0, Some(85)),
    ("at", 201.0, Some(100)),
    ("dawn", 215.0, Some(80)),
    ("today", 236.0, Some(90)),
];

fn line() -> String {
    let mut c = String::from("BT /F1 10 Tf\n");
    for (word, x, tz) in LINE {
        if let Some(tz) = tz {
            c.push_str(&format!("{tz} Tz\n"));
        }
        c.push_str(&format!("1 0 0 1 {x} 500 Tm ({word}) Tj\n"));
    }
    c.push_str("ET\n");
    c
}

#[test]
fn test_words_placed_by_their_own_matrix_keep_their_spaces() {
    // "boat" claims 4 x 0.5 x 10 x 0.7 = 14 pt and the page steps 18;
    // unscaled it would claim 20, more than its step.
    let out = text(&line());
    assert!(out.contains("The boat left the quay at dawn today"), "{out:?}");
}

#[test]
fn test_words_whose_widths_agree_with_their_steps_read_unchanged() {
    // Each word one 5 pt advance per glyph after the last, plus a 5 pt space.
    let mut c = String::from("BT /F1 10 Tf\n");
    let mut x = 100.0f32;
    for word in ["green", "apple", "trees"] {
        c.push_str(&format!("1 0 0 1 {x} 400 Tm ({word}) Tj\n"));
        x += word.len() as f32 * 5.0 + 5.0;
    }
    c.push_str("ET\n");
    let out = text(&c);
    assert!(out.contains("green apple trees"), "{out:?}");
    assert!(!out.contains("g r e e n"), "{out:?}");
}

/// "the ga", then "r" alone under a matrix whose vertical scale differs in
/// its last decimals (so it is its own run), then `0 0 TD` and "rden" from
/// that same origin: the "r" is painted twice at one place.
fn overprinted() -> String {
    "BT /F1 1 Tf\n\
     8 0 0 8 100 300 Tm (the ga) Tj\n\
     8 0 0 7.9999 124 300 Tm (r) Tj\n\
     0 0 TD (rden) Tj\n\
     ET\n"
        .to_string()
}

fn plain() -> String {
    "BT /F1 1 Tf\n\
     8 0 0 8 100 300 Tm (the ga) Tj\n\
     8 0 0 7.9999 124 300 Tm (rden) Tj\n\
     ET\n"
        .to_string()
}

#[test]
fn test_a_letter_painted_again_at_its_own_origin_is_read_once() {
    let over = text(&overprinted());
    assert!(over.contains("the garden"), "{over:?}");
    assert!(!over.contains("garrden"), "{over:?}");
    let plain = text(&plain());
    assert_eq!(
        over.split_whitespace().collect::<Vec<_>>(),
        plain.split_whitespace().collect::<Vec<_>>(),
        "overprinted:\n{over}\nplain:\n{plain}"
    );
}

/// The same letters repeated at a different origin are two pieces of text.
#[test]
fn test_a_repeated_start_at_another_origin_is_kept() {
    let out =
        text("BT /F1 8 Tf\n1 0 0 1 100 300 Tm (rain) Tj\n1 0 0 1 130 300 Tm (rainfall) Tj\nET\n");
    assert!(out.contains("rain rainfall"), "{out:?}");
    assert_eq!(out.matches("rainfall").count(), 1, "{out:?}");
}
