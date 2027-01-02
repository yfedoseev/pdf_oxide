//! Applying a redaction removes the content under it (ISO 32000-1:2008
//! §12.5.6.23). What is left must not tell what that was: two pages that differ
//! only in the word under the region are saved as the same page.

mod common;

use common::one_page;
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;

/// The content of the page `content` after the region `region` is redacted, and its
/// text.
fn redacted(content: &str, region: [f32; 4]) -> (String, String) {
    let mut editor = DocumentEditor::from_bytes(one_page(content)).expect("open");
    editor.add_redaction(0, region, None).expect("region");
    editor
        .apply_redactions_destructive(RedactionOptions::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let document = PdfDocument::from_bytes(saved).expect("reopen");
    let content = document.get_page_content_data(0).expect("content");
    let text = document.extract_text(0).expect("text");
    (String::from_utf8_lossy(&content).into_owned(), text)
}

/// Over the first 50 points of the line at 700.
const REGION: [f32; 4] = [18.0, 695.0, 70.0, 712.0];

/// Words of several widths, in Helvetica 10, each so that it ends under the region and
/// the text after it begins 3 points further on, clear of it. However that text is
/// placed, its place would give the width of the word, or how much of it the region
/// did not cover.
#[test]
fn test_the_width_of_removed_text_is_not_told_by_what_follows_it() {
    /// A page of the word, begun at `start`, and the text after it, at `x`.
    type Page = fn(word: &str, start: f32, x: f32) -> String;
    let pages: [(&str, Page); 6] = [
        ("an offset in the array", |word, start, _| {
            format!("BT /F1 10 Tf {start} 700 Td [({word}) -300 (after it)] TJ ET")
        }),
        ("the next string", |word, start, _| {
            format!("BT /F1 10 Tf {start} 700 Td [({word}) -300] TJ (after) Tj ( it) Tj ET")
        }),
        ("a move from the word's start", |word, start, x| {
            let along = x - start;
            format!("BT /F1 10 Tf {start} 700 Td ({word}) Tj {along} 0 Td (after it) Tj ET")
        }),
        ("a matrix of its own", |word, start, x| {
            format!(
                "BT /F1 10 Tf 1 0 0 1 {start} 700 Tm ({word}) Tj \
                 1 0 0 1 {x} 700 Tm (after it) Tj ET"
            )
        }),
        ("a saved state for each", |word, start, x| {
            format!(
                "q 1 0 0 1 {start} 700 cm BT /F1 10 Tf ({word}) Tj ET Q \
                 q 1 0 0 1 {x} 700 cm BT /F1 10 Tf (after it) Tj ET Q"
            )
        }),
        ("a clip around the word", |word, start, x| {
            let width = x - 3.0 - start;
            format!(
                "q {start} 697 {width} 12 re W n BT /F1 10 Tf {start} 700 Td ({word}) Tj ET Q \
                 BT /F1 10 Tf {start} 700 Td ({word}) Tj 1 0 0 1 {x} 700 Tm (after it) Tj ET"
            )
        }),
    ];
    let words = [
        ("IIII", 11.12_f32, 72.0_f32),
        ("WWWW", 37.76, 76.5),
        ("lWiW", 23.32, 74.1),
    ];
    for (way, page) in pages {
        let contents = words.map(|(word, width, x)| {
            let (content, text) = redacted(&page(word, x - 3.0 - width, x), REGION);
            assert_eq!(text, "after it", "{way}: {word}");
            content
        });
        assert_eq!(contents[1], contents[0], "{way}");
        assert_eq!(contents[2], contents[0], "{way}");
    }
}

/// Glyphs that are each placed for themselves leave none of their places behind,
/// nor how many they were.
#[test]
fn test_the_places_of_removed_glyphs_are_not_kept() {
    let page = |xs: &[i32]| {
        let glyphs: String = xs
            .iter()
            .map(|x| format!("q 1 0 0 1 {x} 700 cm BT /F1 10 Tf 0 Tc (x) Tj ET Q "))
            .collect();
        format!("{glyphs}BT /F1 10 Tf 20 650 Td (kept) Tj ET")
    };
    let (first, text) = redacted(&page(&[20, 31]), REGION);
    assert_eq!(text, "kept");
    for xs in [&[24, 30, 40, 44][..], &[21], &[20, 22, 24, 26, 28, 30, 32]] {
        assert_eq!(redacted(&page(xs), REGION).0, first, "{xs:?}");
    }
    let moved = |moves: &str| format!("BT /F1 10 Tf 20 700 Td {moves} 20 650 Td (kept) Tj ET");
    let (first, text) = redacted(&moved("(x) Tj 5 0 Td (y) Tj 5 0 Td (z) Tj -10 -700 Td"), REGION);
    assert_eq!(text, "kept");
    let other = moved("(x) Tj 9 0 Td (y) Tj 3 0 Td 7 0 Td (z) Tj 4 0 Td (z) Tj -23 -700 Td");
    assert_eq!(redacted(&other, REGION).0, first);
}

/// Where the following text stands in the next column, or on a line that lost
/// nothing, it is not moved.
#[test]
fn test_text_that_does_not_follow_removed_text_stays_where_it_was() {
    let (content, text) = redacted(
        "BT /F1 10 Tf 20 700 Td (SECRET) Tj 180 0 Td (column) Tj -180 -50 Td (below) Tj ET",
        REGION,
    );
    assert_eq!(text, "column\n\n\nbelow");
    let places: Vec<&str> = content
        .lines()
        .filter(|line| line.ends_with("Tm") || line.ends_with("Td"))
        .collect();
    assert_eq!(
        places,
        [
            "1.000000 0.000000 0.000000 1.000000 200.000000 700.000000 Tm",
            "-180.000000 -50.000000 Td"
        ]
    );
}

/// Text in a clip of its own is not moved: it would lose its first letters.
#[test]
fn test_text_in_a_clip_of_its_own_stays_in_it() {
    let (content, text) = redacted(
        "q 20 697 52 12 re W n BT /F1 10 Tf 1 0 0 1 20 700 Tm (SECRETS) Tj ET Q \
         q 76 697 60 12 re W n BT /F1 10 Tf 1 0 0 1 76 700 Tm (after) Tj ET Q",
        REGION,
    );
    assert_eq!(text, "after");
    let places: Vec<&str> = content
        .lines()
        .filter(|line| line.ends_with("Tm"))
        .collect();
    assert_eq!(places, ["1.000000 0.000000 0.000000 1.000000 76.000000 700.000000 Tm"]);
}
