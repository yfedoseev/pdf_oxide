//! A figure set beside a column of text, with one-glyph labels: the labels
//! are not read into the column's lines. Reproduces on the markdown surface
//! with no turned text on the page at all; 0.3.78 reads the hyphenated word
//! whole. Kept out of the test targets until it is fixed (move it up into
//! tests/ to run it; it needs `mod layout_support`).

mod layout_support;

use layout_support::{page, run, word};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn line(n: usize, words: usize) -> String {
    (0..words).map(|k| word(n * 5 + k)).collect::<Vec<_>>().join(" ")
}

#[test]
fn test_figure_labels_beside_a_column_stay_out_of_its_lines() {
    let mut runs = Vec::new();
    for n in 0..4 {
        runs.push(run(108.0, 420.0 - 12.0 * n as f32, 9.96, &line(n, 15)));
    }
    for n in 0..10 {
        let t = match n {
            3 => "plains bend sharply on mid-".to_string(),
            4 => "riverbanks and side-by-side stream-".to_string(),
            5 => "lets, so it is often noted that they dis-".to_string(),
            _ => line(n + 10, 7),
        };
        runs.push(run(108.0, 360.0 - 12.0 * n as f32, 9.96, &t));
    }
    runs.push(run(331.76, 350.85, 7.43, "NORTH FIELD"));
    runs.push(run(448.13, 350.85, 7.43, "SOUTH FIELD"));
    runs.push(run(418.46, 342.32, 8.97, "RIVER"));
    runs.push(run(385.64, 325.15, 8.1, "d"));
    runs.push(run(482.54, 320.71, 8.1, "e"));
    runs.push(run(382.67, 316.68, 8.1, "x"));
    runs.push(run(485.17, 312.01, 8.1, "z"));
    runs.push(run(381.04, 236.0, 9.96, "Figure 1: the map between the two spaces."));
    for n in 0..4 {
        runs.push(run(108.0, 220.0 - 12.0 * n as f32, 9.96, &line(n + 30, 15)));
    }
    let md = PdfDocument::from_bytes(page(&runs))
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    let flat = md.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("mid-riverbanks") || flat.contains("mid- riverbanks"),
        "a figure label was read into the hyphenated word: {md:?}"
    );
}
