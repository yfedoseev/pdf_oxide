//! A soft-hyphen wrap marker drawn as its own run closes a wrap only where a
//! line of one column ends and its next line begins. A marker after a space
//! broke no word and is kept; a marker at the foot of one column, whose next
//! text in reading order opens another column, joins nothing across the
//! gutter.

mod common;

use common::sized_page;
use pdf_oxide::PdfDocument;

/// `\255` is the soft hyphen under WinAnsiEncoding; each entry its own run.
fn text_of(runs: &[(&str, f32, f32)]) -> String {
    let mut c = String::from("BT /F1 10 Tf\n");
    for (text, x, y) in runs {
        c.push_str(&format!("1 0 0 1 {x} {y} Tm ({text}) Tj\n"));
    }
    c.push_str("ET\n");
    PdfDocument::from_bytes(sized_page(&c, (612.0, 792.0), "", "", &[]))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_marker_after_a_space_is_kept() {
    // "rain " ends at about 92; the marker run stands after the space.
    let out = text_of(&[
        ("The rain ", 72.0, 700.0),
        ("\\255", 113.4, 700.0),
        ("fell all night long", 72.0, 686.0),
    ]);
    assert!(out.contains('\u{ad}'), "{out:?}");
    assert!(out.contains("fell all night long"), "{out:?}");
}

#[test]
fn test_a_marker_at_a_column_foot_joins_nothing_in_the_next_column() {
    let mut runs: Vec<(&str, f32, f32)> = vec![
        ("The boats came in slowly from the", 72.0, 700.0),
        ("open sea as the light began to", 72.0, 686.0),
        ("fade over the low hills behind the", 72.0, 672.0),
        ("har", 72.0, 658.0),
        ("\\255", 86.5, 658.0),
        ("The market opened early on the", 320.0, 700.0),
        ("square and the stalls were full", 320.0, 686.0),
        ("of apples, pears and fresh bread", 320.0, 672.0),
        ("from the bakery by the old bridge", 320.0, 658.0),
    ];
    let out = text_of(&runs);
    assert!(!out.contains("harThe") && !out.contains("har\u{ad}The"), "{out:?}");
    assert!(out.contains("The market opened early"), "{out:?}");
    // Control: the same column with its continuation below wraps.
    runs.push(("bour wall.", 72.0, 644.0));
    let out = text_of(&runs);
    assert!(out.contains("harbour"), "{out:?}");
}
