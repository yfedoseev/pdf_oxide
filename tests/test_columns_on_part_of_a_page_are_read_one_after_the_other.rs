//! Two columns of a few lines, on a page that is something else besides, are
//! read one after the other (ISO 32000-1 §14.8.2.3: "from top to bottom
//! (and, in a multiple-column layout, from column to column)"), and rows that
//! only stand in columns are still read across.

mod common;
use common::raw_pdf::{one_page_bodies, raw_pdf};
use pdf_oxide::PdfDocument;

const COURIER: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>";
const WORDS: [&str; 13] = [
    "stone", "river", "garden", "paper", "window", "quiet", "copper", "morning", "basket",
    "letter", "summer", "valley", "candle",
];

/// Lines of made-up words in Courier, each of a given number of characters.
#[derive(Default)]
struct Page {
    content: String,
    drawn: usize,
}

impl Page {
    /// `chars` characters at (`x`, `y`) that begin with `head`.
    fn line(&mut self, x: f32, y: f32, size: f32, chars: usize, head: &str) {
        let mut text = head.to_string();
        let mut word = self.drawn;
        while text.len() < chars {
            text.push(' ');
            text.push_str(WORDS[word % WORDS.len()]);
            word += 5;
        }
        text.truncate(chars.max(head.len()));
        if text.ends_with(' ') {
            text.pop();
            text.push('s');
        }
        self.drawn += 1;
        self.content
            .push_str(&format!("BT /F1 {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }

    /// A column of lines of `chars` characters, marked `mark` and a number.
    fn column(&mut self, at: (f32, f32), size: f32, pitch: f32, mark: char, chars: &[usize]) {
        for (k, &n) in chars.iter().enumerate() {
            self.line(at.0, at.1 - pitch * k as f32, size, n, &format!("{mark}{k}"));
        }
    }

    fn text(&self, media: &str) -> String {
        let mut bodies = one_page_bodies(
            "/Resources << /Font << /F1 5 0 R >> >>",
            &self.content,
            COURIER,
            Vec::new(),
        );
        let page = String::from_utf8(bodies[2].clone()).unwrap();
        bodies[2] = page.replace("0 0 612 792", media).into_bytes();
        let doc = PdfDocument::from_bytes(raw_pdf(&bodies, 0)).expect("opens");
        let text = doc.extract_text(0).expect("reads");
        // The converters read the page in the same order.
        let options = Default::default();
        for other in [doc.to_markdown(0, &options), doc.to_html(0, &options)] {
            let other = other.expect("converts").replace(['<', '>'], " ");
            assert_eq!(marks(&other), marks(&text), "{other}");
        }
        text
    }
}

/// The marks of the two columns (`A0`, `B0`, ...) in the order `text` has
/// them.
fn marks(text: &str) -> Vec<&str> {
    text.split_whitespace()
        .filter(|w| w.len() == 2 && w.starts_with(['A', 'B']) && w.as_bytes()[1].is_ascii_digit())
        .collect()
}

fn assert_read_down(text: &str, a: usize, b: usize) {
    let want: Vec<String> = (0..a)
        .map(|k| format!("A{k}"))
        .chain((0..b).map(|k| format!("B{k}")))
        .collect();
    assert_eq!(marks(text), want, "{text}");
}

#[test]
fn test_two_columns_under_a_figure_with_small_lettering() {
    for lines in [4, 5, 8] {
        let mut page = Page::default();
        for (x, y) in [(250.0, 497.0), (410.0, 494.0)] {
            for k in 0..7 {
                page.line(x, y - 3.3 * k as f32, 2.7, [60, 45, 75][k % 3], "note");
            }
        }
        page.line(96.0, 430.0, 9.0, 23, "Figure 7:");
        page.column((54.0, 150.0), 9.0, 11.0, 'A', &vec![43; lines]);
        page.column((318.0, 148.0), 9.0, 11.0, 'B', &vec![43; lines]);
        assert_read_down(&page.text("0 0 612 792"), lines, lines);
    }
}

#[test]
fn test_two_short_columns_under_a_table() {
    let mut page = Page::default();
    for row in 0..14 {
        for (k, x) in [147.0, 239.0, 331.0, 423.0].into_iter().enumerate() {
            let figure = format!("{}.{}", 10 + row + k, 10 + (row * 17 + k * 31) % 89);
            page.line(x, 603.0 - 13.0 * row as f32, 9.0, [5, 10][(row + k) % 2], &figure);
        }
    }
    page.line(136.0, 398.0, 9.0, 35, "Note:");
    page.column((51.0, 373.0), 10.0, 12.4, 'A', &[40, 40, 40, 38]);
    page.column((320.0, 368.0), 10.0, 12.4, 'B', &[6, 40, 40, 40]);
    let text = page.text("0 0 612 792");
    assert_read_down(&text, 4, 4);
    // The table's rows are read across.
    assert!(text.find("23.").unwrap() < text.find("Note:").unwrap());
}

#[test]
fn test_two_columns_between_full_width_sections() {
    let mut page = Page::default();
    for k in 0..7 {
        page.line(27.0, 700.0 - 12.0 * k as f32, 9.0, [68, 77, 64][k % 3], "full");
    }
    page.column((41.0, 596.0), 9.0, 12.0, 'A', &[40, 17, 38, 41]);
    page.column((316.0, 596.0), 9.0, 12.0, 'B', &[41, 6, 41, 39, 41, 40, 41]);
    for k in 0..5 {
        page.line(27.0, 497.0 - 12.0 * k as f32, 9.0, [75, 86, 79][k % 3], "full");
    }
    let text = page.text("0 0 612 792");
    assert_read_down(&text, 4, 7);
    // The section above is before the columns, the one below after them.
    assert!(text.trim_start().starts_with("full"));
    assert!(text.rfind("full").unwrap() > text.find("B6").unwrap());
}

#[test]
fn test_two_columns_in_a_corner_of_a_wide_page() {
    let mut page = Page::default();
    page.line(30.0, 383.0, 10.0, 14, "last");
    page.line(642.0, 171.0, 10.0, 11, "One");
    page.line(901.0, 171.0, 10.0, 11, "Two");
    page.line(30.0, 36.0, 9.0, 47, "foot");
    page.column((642.0, 158.0), 10.0, 13.0, 'A', &[41, 40, 41, 40]);
    page.column((901.0, 158.0), 10.0, 13.0, 'B', &[40, 41, 40, 40, 41, 40, 6]);
    assert_read_down(&page.text("0 0 1190 842"), 4, 7);
}

#[test]
fn test_rows_that_stand_in_columns_are_read_across() {
    // Short names and values, one of each a row, between paragraphs.
    let mut page = Page::default();
    for k in 0..8 {
        page.line(60.0, 700.0 - 12.0 * k as f32, 9.0, 88, "full");
    }
    for k in 0..6 {
        let y = 500.0 - 14.0 * k as f32;
        page.line(60.0, y, 10.0, 5, &format!("A{k}"));
        page.line(320.0, y, 10.0, 5, &format!("B{k}"));
    }
    for k in 0..6 {
        page.line(60.0, 380.0 - 12.0 * k as f32, 9.0, 88, "full");
    }
    let text = page.text("0 0 612 792");
    let want: Vec<String> = (0..6)
        .flat_map(|k| [format!("A{k}"), format!("B{k}")])
        .collect();
    assert_eq!(marks(&text), want, "{text}");
}
