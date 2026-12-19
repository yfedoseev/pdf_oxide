//! A paragraph built from Markdown, HTML or plain text wraps at the right
//! margin instead of running off the page.
//!
//! The builder's default page is US Letter (612 pt wide) with 72 pt margins,
//! so every glyph must end at or before x = 540. Each fixture is one long
//! source line of ordinary words; the words must all come back, in order,
//! on several lines inside the measure.

use pdf_oxide::api::{Pdf, PdfBuilder};

const RIGHT_EDGE: f32 = 612.0 - 72.0;
const LEFT_EDGE: f32 = 72.0;

/// About ninety words of synthetic text: several lines at 12 pt.
fn long_paragraph() -> String {
    let words = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
    ];
    (0..90)
        .map(|i| words[i % words.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

/// The text of every page, in page order.
fn all_text(pdf: &mut Pdf) -> String {
    let pages = pdf.page_count().unwrap();
    (0..pages)
        .map(|p| pdf.to_text(p).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
}

fn words_of(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

/// Every glyph on page 0 ends inside the right margin; returns the number of
/// distinct baselines and the x of the leftmost glyph on each baseline.
fn assert_inside_measure(pdf: &mut Pdf, shape: &str) -> Vec<(f32, f32)> {
    let chars = pdf.extract_chars(0).unwrap();
    assert!(!chars.is_empty(), "{shape}: no characters");
    let mut lines: Vec<(f32, f32)> = Vec::new();
    for c in chars.iter().filter(|c| !c.char.is_whitespace()) {
        let right = c.bbox.x + c.bbox.width;
        assert!(
            right <= RIGHT_EDGE + 0.5 && c.bbox.x >= LEFT_EDGE - 0.5,
            "{shape}: {:?} spans x {:.1}..{right:.1}, outside {LEFT_EDGE}..{RIGHT_EDGE}",
            c.char,
            c.bbox.x
        );
        match lines.iter_mut().find(|(y, _)| (y - c.origin_y).abs() < 1.0) {
            Some(line) => line.1 = line.1.min(c.bbox.x),
            None => lines.push((c.origin_y, c.bbox.x)),
        }
    }
    lines.sort_by(|a, b| b.0.total_cmp(&a.0));
    lines
}

#[test]
fn test_markdown_paragraph_wraps_inside_the_margins() {
    let text = long_paragraph();
    let mut pdf = Pdf::from_markdown(&text).unwrap();
    let lines = assert_inside_measure(&mut pdf, "markdown paragraph");
    assert!(lines.len() >= 4, "markdown paragraph: {} lines", lines.len());
    assert_eq!(words_of(&all_text(&mut pdf)), words_of(&text));
}

#[test]
fn test_markdown_paragraph_with_styled_runs_wraps_as_one_paragraph() {
    let plain = long_paragraph();
    let styled = plain
        .replacen("charlie delta", "**charlie delta**", 2)
        .replacen("mike", "*mike*", 3)
        .replacen("oscar papa", "`oscar papa`", 1);
    let mut pdf = Pdf::from_markdown(&styled).unwrap();
    let lines = assert_inside_measure(&mut pdf, "styled paragraph");
    assert!(lines.len() >= 4, "styled paragraph: {} lines", lines.len());
    assert_eq!(words_of(&all_text(&mut pdf)), words_of(&plain));
}

#[test]
fn test_markdown_heading_and_bullet_wrap_and_the_bullet_hangs() {
    let text = long_paragraph();
    let md = format!("## {text}\n\n- {text}\n");
    let mut pdf = Pdf::from_markdown(&md).unwrap();
    let lines = assert_inside_measure(&mut pdf, "heading and bullet");
    assert!(lines.len() >= 6, "heading and bullet: {} lines", lines.len());
    let all = all_text(&mut pdf);
    let got: Vec<String> = words_of(&all)
        .into_iter()
        .filter(|w| w != "\u{2022}")
        .collect();
    let mut want = words_of(&text);
    want.extend(words_of(&text));
    assert_eq!(got, want);
    // The bullet's continuation lines start where its first word does, not
    // under the bullet.
    let bullet = pdf
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .find(|c| c.char == '\u{2022}')
        .expect("bullet drawn");
    let after: Vec<&(f32, f32)> = lines
        .iter()
        .filter(|(y, _)| *y < bullet.origin_y - 1.0)
        .collect();
    assert!(!after.is_empty(), "bullet did not wrap");
    for (_, x) in after {
        assert!(*x > bullet.bbox.x + bullet.bbox.width, "continuation at x={x}");
    }
}

#[test]
fn test_html_paragraph_wraps_inside_the_margins() {
    let text = long_paragraph();
    let mut pdf = Pdf::from_html(&format!("<p>{text}</p>")).unwrap();
    let lines = assert_inside_measure(&mut pdf, "html paragraph");
    assert!(lines.len() >= 4, "html paragraph: {} lines", lines.len());
    assert_eq!(words_of(&all_text(&mut pdf)), words_of(&text));
}

#[test]
fn test_unicode_paragraph_wraps_by_the_embedded_font_widths() {
    // Greek letters take the embedded Unicode font, whose glyphs are wider
    // than the standard Helvetica the ASCII path measures with.
    let words = [
        "\u{3b1}\u{3bb}\u{3c6}\u{3b1}",
        "\u{3b2}\u{3ae}\u{3c4}\u{3b1}",
        "WWWW",
        "mmmm",
    ];
    let text = (0..80)
        .map(|i| words[i % words.len()])
        .collect::<Vec<_>>()
        .join(" ");
    let mut pdf = Pdf::from_markdown(&text).unwrap();
    let lines = assert_inside_measure(&mut pdf, "unicode paragraph");
    assert!(lines.len() >= 3, "unicode paragraph: {} lines", lines.len());
    assert_eq!(words_of(&all_text(&mut pdf)), words_of(&text));
}

#[test]
fn test_word_wider_than_the_measure_is_broken_inside_it() {
    let long_word = "x".repeat(150);
    let text = format!("before {long_word} after");
    let mut pdf = Pdf::from_markdown(&text).unwrap();
    let lines = assert_inside_measure(&mut pdf, "over-wide word");
    assert!(lines.len() >= 2, "over-wide word: {} lines", lines.len());
    let chars: String = pdf
        .extract_chars(0)
        .unwrap()
        .iter()
        .map(|c| c.char)
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(chars, format!("before{long_word}after"));
}

#[test]
fn test_wrapped_paragraph_continues_on_the_next_page() {
    // A 120 pt body (a 600 pt bottom margin) holds eight lines, so three
    // paragraphs of several lines each run over three pages.
    let text = long_paragraph();
    let md = [text.as_str(); 3].join("\n\n");
    let mut pdf = PdfBuilder::new()
        .margins(72.0, 72.0, 72.0, 600.0)
        .from_markdown(&md)
        .unwrap();
    let pages = pdf.page_count().unwrap();
    assert!(pages >= 2, "three paragraphs fit one page");
    for page in 0..pages {
        for c in pdf.extract_chars(page).unwrap() {
            assert!(c.bbox.x + c.bbox.width <= RIGHT_EDGE + 0.5, "page {page}: {:?}", c.char);
            assert!(c.origin_y >= 600.0 - 1.0, "page {page}: {:?} below the margin", c.char);
        }
    }
    let want: Vec<String> = (0..3).flat_map(|_| words_of(&text)).collect();
    assert_eq!(words_of(&all_text(&mut pdf)), want);
}

#[test]
fn test_plain_text_line_wraps_inside_the_margins() {
    let text = long_paragraph();
    let mut pdf = PdfBuilder::new().from_text(&text).unwrap();
    let lines = assert_inside_measure(&mut pdf, "plain text");
    assert!(lines.len() >= 4, "plain text: {} lines", lines.len());
    assert_eq!(words_of(&all_text(&mut pdf)), words_of(&text));
}
