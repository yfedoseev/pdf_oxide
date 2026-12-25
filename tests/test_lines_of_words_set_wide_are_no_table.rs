//! The lines of a title block, each word placed by a text matrix of its own
//! and set far from the word before it (ISO 32000-1:2008 §9.4.4), are lines:
//! the second word of one line runs over the gap of another, and no gutter
//! stands between them.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Each line's words with their left edges.
const LINES: [&[(f32, &str)]; 4] = [
    &[(110.0, "Miranda"), (173.0, "Q. Stone")],
    &[(110.0, "Alan"), (152.0, "Birch")],
    &[
        (110.0, "The"),
        (134.0, "Harbor"),
        (176.0, "Institute"),
        (229.0, "Library"),
    ],
    &[(110.0, "Lakeside"), (162.0, "Heights")],
];

fn title_page() -> Vec<u8> {
    let mut content = String::new();
    for (k, words) in LINES.iter().enumerate() {
        let y = 560 - 14 * k;
        content += "BT /F1 9 Tf ";
        for (x, word) in *words {
            content += &format!("1 0 0 1 {x} {y} Tm ({word} ) Tj ");
        }
        content += "ET\n";
    }
    for k in 0..12 {
        let y = 420 - 14 * k;
        content += &format!(
            "BT /F1 9 Tf 110 {y} Td (every line below the names is filled with plain words to the edge {k}) Tj ET\n"
        );
    }
    common::one_page(&content)
}

#[test]
fn test_lines_of_words_set_wide_are_no_table() {
    let doc = PdfDocument::from_bytes(title_page()).unwrap();
    let options = ConversionOptions::default();
    let markdown = doc.to_markdown(0, &options).unwrap();
    let filled =
        |k: usize| format!("every line below the names is filled with plain words to the edge {k}");
    let mut paragraphs: Vec<String> = LINES
        .iter()
        .map(|line| {
            line.iter()
                .map(|&(_, word)| word)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    paragraphs.push((0..12).map(filled).collect::<Vec<_>>().join(" "));
    assert_eq!(markdown, paragraphs.join("\n\n") + "\n");
    let html = doc.to_html(0, &options).unwrap();
    let expected: String = paragraphs.iter().map(|p| format!("<p>{p}</p>\n")).collect();
    assert_eq!(html, expected);
    assert!(doc.extract_tables(0).unwrap().is_empty());
}
