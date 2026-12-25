//! A reference list set in three columns, the number of each entry a run of
//! its own before the entry's lines, is read column by column with each number
//! before its entry (ISO 32000-1:2008 §14.8.2.3: in a layout of several
//! columns, text goes on from column to column).
//!
//! The one-digit numbers stand a line's height or more before their entries,
//! and some lines from one another. Each was a piece of its own, and a page of
//! more pieces than columns was taken for a table and read across.

mod common;

use pdf_oxide::PdfDocument;

/// Helvetica's advance of the letters used here, in thousandths of an em.
fn advance(text: &str) -> f32 {
    text.chars()
        .map(|c| match c {
            'i' | 'l' => 222.0,
            'f' | 't' | ' ' => 278.0,
            'r' => 333.0,
            'c' | 's' | 'v' => 500.0,
            'm' => 833.0,
            _ => 556.0,
        })
        .sum()
}

/// Lines of `count` words that fill a column to a ragged edge.
fn lines(entry: usize) -> Vec<String> {
    const WORDS: [&str; 11] = [
        "alder", "stone", "river", "cloud", "maple", "north", "field", "ember", "delta", "coral",
        "linden",
    ];
    (0..4 + entry % 3)
        .map(|line| {
            let words = if line == 3 + entry % 3 { 2 } else { 5 };
            (0..words)
                .map(|k| WORDS[(entry * 5 + line * 7 + k * 3) % WORDS.len()])
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// `columns` columns of nine entries of `size` points, each word drawn by
/// itself when `by_word`.
fn page(columns: usize, by_word: bool) -> Vec<u8> {
    let size = 24.0 / columns as f32;
    let pitch = 516.0 / columns as f32;
    let mut content = String::new();
    let mut show = |x: f32, y: f32, text: &str| {
        content += &format!("BT /F1 {size} Tf {x:.2} {y:.2} Td ({text}) Tj ET\n");
    };
    let mut entry = 0;
    for column in 0..columns {
        let left = 42.0 + pitch * column as f32;
        let mut y = 750.0;
        for _ in 0..9 {
            entry += 1;
            show(left, y, &format!("{entry}."));
            for line in lines(entry) {
                let mut x = left + 1.95 * size;
                if by_word {
                    for word in line.split(' ') {
                        show(x, y, word);
                        x += (advance(word) + 278.0) * size / 1000.0;
                    }
                } else {
                    show(x, y, &line);
                }
                y -= 1.5 * size;
            }
        }
    }
    common::one_page(&content)
}

/// The words of the entries `range`, each after its number.
fn words_of(range: std::ops::RangeInclusive<usize>) -> Vec<String> {
    let numbered = range.map(|entry| format!("{entry}. {}", lines(entry).join(" ")));
    let entries: Vec<String> = numbered.collect();
    words(&entries.join(" "))
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_string).collect()
}

/// The numbers of the entries in the order they are read.
fn numbers(text: &str) -> Vec<usize> {
    text.split(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '\\'))
        .filter_map(|word| word.strip_suffix('.')?.parse().ok())
        .collect()
}

#[test]
fn test_every_number_is_read_with_its_entry_down_the_columns() {
    for (columns, by_word) in [(3, false), (3, true), (4, false)] {
        let doc = PdfDocument::from_bytes(page(columns, by_word)).unwrap();
        let text = doc.extract_text(0).unwrap();
        assert_eq!(words(&text), words_of(1..=columns * 9), "{columns} columns: {text}");
        let expected: Vec<usize> = (1..=columns * 9).collect();
        let markdown = doc.to_markdown(0, &Default::default()).unwrap();
        assert_eq!(numbers(&markdown), expected, "{columns} columns: {markdown}");
    }
}

/// The end of an article in two columns, then a heading at the left edge over
/// its reference list in three: the heading opens the list, and does not end
/// the article's left column.
#[test]
fn test_the_heading_of_a_list_is_read_between_the_columns_above_and_the_list() {
    let mut content = String::new();
    let mut expected = Vec::new();
    let mut show = |x: f32, y: f32, size: f32, text: &str| {
        content += &format!("BT /F1 {size} Tf {x:.2} {y:.2} Td ({text}) Tj ET\n");
    };
    for (left, side) in [(42.0, "west"), (311.0, "east")] {
        for line in 0..24 {
            let (words, more) = (&lines(line)[0], &lines(line + 1)[3 + (line + 1) % 3]);
            let text = format!("{side} {words} {more} maple");
            show(left, 760.0 - 12.0 * line as f32, 9.0, &text);
            expected.push(text);
        }
    }
    show(42.0, 440.0, 16.0, "Sources");
    let mut entry = 0;
    for column in 0..3 {
        let left = 42.0 + 175.0 * column as f32;
        let mut y = 412.0;
        for _ in 0..5 {
            entry += 1;
            show(left, y, 8.0, &format!("{entry}."));
            for line in lines(entry) {
                show(left + 15.6, y, 8.0, &line);
                y -= 12.0;
            }
        }
    }
    let doc = PdfDocument::from_bytes(common::one_page(&content)).unwrap();
    let text = doc.extract_text(0).unwrap();
    let mut expected = words(&expected.join(" "));
    expected.push("Sources".to_string());
    expected.extend(words_of(1..=15));
    assert_eq!(words(&text), expected, "{text}");
}
