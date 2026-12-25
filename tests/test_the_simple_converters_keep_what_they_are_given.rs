//! `from_markdown`, `from_html` and `from_text` lay every line on a page with
//! room for it, in a font that has its characters, and write the metadata the
//! caller set.

use pdf_oxide::api::{Pdf, PdfBuilder};
use pdf_oxide::extractors::warnings::drain_global_warnings;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn open(pdf: Pdf) -> PdfDocument {
    PdfDocument::from_bytes(pdf.into_bytes()).unwrap()
}

fn text(pdf: Pdf) -> String {
    open(pdf).extract_text(0).unwrap()
}

/// The size of the characters of page 0 that show `ch`, and their font without
/// the tag of its subset (§9.6.4).
fn drawn_in(document: &PdfDocument, ch: char) -> (f32, String) {
    let chars = document.extract_chars(0).unwrap();
    let found = chars.iter().find(|c| c.char == ch);
    let found = found.unwrap_or_else(|| panic!("{ch:?} is not on the page"));
    let name = &found.font_name;
    let name = name.split_once('+').map_or(name.as_str(), |(_, name)| name);
    (found.font_size, name.to_string())
}

/// `lines` with enough empty ones between the two to leave the first page.
fn two_parts(empty_lines: usize) -> String {
    format!("first{}second", "\n".repeat(empty_lines + 1))
}

fn assert_on_two_pages(pdf: Pdf) {
    let document = open(pdf);
    assert_eq!(document.page_count().unwrap(), 2);
    assert_eq!(document.extract_text(0).unwrap().trim(), "first");
    assert_eq!(document.extract_text(1).unwrap().trim(), "second");
}

/// The page has 36 lines. The empty ones used to hide the page's end when the
/// next text landed lower than the last one, over the first page's text.
#[test]
fn test_text_after_empty_lines_past_the_end_goes_to_the_next_page() {
    for empty in [36, 40] {
        assert_on_two_pages(Pdf::from_text(&two_parts(empty)).unwrap());
        assert_on_two_pages(Pdf::from_markdown(&two_parts(empty)).unwrap());
    }
}

/// The first line of a page stands where the first line of page 1 does, and
/// the lines after it follow on the same page.
#[test]
fn test_the_lines_of_a_next_page_begin_at_its_top() {
    let source = format!("first{}second\nthird", "\n".repeat(36));
    for pdf in [Pdf::from_text(&source), Pdf::from_markdown(&source)] {
        let document = open(pdf.unwrap());
        assert_eq!(document.page_count().unwrap(), 2);
        let baselines = |page: usize| -> Vec<f32> {
            let lines = document.extract_text_lines(page).unwrap();
            lines.iter().map(|line| line.bbox.y).collect()
        };
        let (one, two) = (baselines(0), baselines(1));
        assert_eq!((one.len(), two.len()), (1, 2));
        assert_eq!(two[0], one[0], "the first line of each page");
        assert!(two[1] < two[0]);
    }
}

#[test]
fn test_leading_empty_lines_leave_no_page_without_content() {
    let source = format!("{}only", "\n".repeat(40));
    for pdf in [Pdf::from_text(&source), Pdf::from_markdown(&source)] {
        assert_eq!(open(pdf.unwrap()).page_count().unwrap(), 1);
    }
}

#[test]
fn test_an_empty_source_gives_one_empty_page() {
    for pdf in [Pdf::from_text(""), Pdf::from_markdown("")] {
        assert_eq!(open(pdf.unwrap()).page_count().unwrap(), 1);
    }
}

#[test]
fn test_headings_of_the_two_last_levels_are_headings() {
    let html = "<h4>four</h4><h5>five</h5><h6>six</h6>";
    for pdf in [
        Pdf::from_html(html).unwrap(),
        Pdf::from_markdown("#### four\n##### five\n###### six").unwrap(),
    ] {
        let document = open(pdf);
        let words: Vec<String> = document
            .extract_text(0)
            .unwrap()
            .split_whitespace()
            .map(str::to_string)
            .collect();
        assert_eq!(words, ["four", "five", "six"]);
        assert_eq!(drawn_in(&document, 'v').1, "Helvetica-Bold");
        assert_eq!(drawn_in(&document, 'x').1, "Helvetica-Bold");
        // Smaller than the 12 points of the text.
        assert!((drawn_in(&document, 'x').0 - 10.8).abs() < 0.01);
    }
}

fn lines_of(html: &str) -> Vec<String> {
    let text = text(Pdf::from_html(html).unwrap());
    let lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    lines.map(str::to_string).collect()
}

#[test]
fn test_an_ordered_list_is_numbered() {
    assert_eq!(lines_of("<ol><li>one<li>two</ol>"), ["1. one", "2. two"]);
    assert_eq!(
        lines_of("<ol start=4><li>one</li><li value='9'>two</li><li>three</li></ol>"),
        ["4. one", "9. two", "10. three"]
    );
    // Elements around some of the items leave the count running.
    assert_eq!(
        lines_of("<ol><div><li>one</li></div><div><li>two</li></div><li>three</li></ol>"),
        ["1. one", "2. two", "3. three"]
    );
}

#[test]
fn test_a_list_within_a_list_has_its_own_markers() {
    assert_eq!(
        lines_of("<ol><li>one<ul><li>inner</ul><li>two</ol>"),
        ["1. one", "\u{2022} inner", "2. two"]
    );
}

/// The white space that indents the source is no text of the item.
#[test]
fn test_the_items_of_an_indented_list_keep_their_markers() {
    assert_eq!(
        lines_of("<ul>\n  <li>one</li>\n  <li>two</li>\n</ul>"),
        ["\u{2022} one", "\u{2022} two"]
    );
}

/// Nor does it set the items further apart.
#[test]
fn test_the_items_of_an_indented_list_are_as_close_as_without_it() {
    let height = |html: &str| {
        let document = open(Pdf::from_html(html).unwrap());
        let of = |ch: char| {
            let chars = document.extract_chars(0).unwrap();
            chars.iter().find(|c| c.char == ch).unwrap().origin_y
        };
        of('a') - of('b')
    };
    let close = height("<ul><li>a</li><li>b</li></ul>");
    let indented = height("<ul>\n  <li>a</li>\n  <li>b</li>\n</ul>");
    assert!((indented - close).abs() < 0.01, "{indented} is not {close}");
}

#[test]
fn test_plain_text_has_the_size_asked_for() {
    let pdf = PdfBuilder::new().font_size(20.0).from_text("big").unwrap();
    let (size, _) = drawn_in(&open(pdf), 'b');
    assert!((size - 20.0).abs() < 0.01, "{size}");
}

/// 28 letters of 10 points reach the margin at 20 points, 46 at 12.
#[test]
fn test_plain_text_wraps_by_the_width_of_its_size() {
    let pdf = PdfBuilder::new()
        .font_size(20.0)
        .from_text(&"nn ".repeat(20))
        .unwrap();
    let document = open(pdf);
    let chars = document.extract_chars(0).unwrap();
    let right = chars
        .iter()
        .map(|c| c.bbox.x + c.bbox.width)
        .fold(0.0f32, f32::max);
    assert!(right <= 612.0 - 72.0 + 0.1, "{right}");
}

#[test]
fn test_plain_text_outside_winansi_is_drawn() {
    let source = "Привет αβγ x";
    assert_eq!(text(Pdf::from_text(source).unwrap()).trim(), source);
}

/// Courier has no Greek. The letters it has stay in it.
#[test]
fn test_code_draws_what_courier_lacks_in_another_font() {
    let document = open(Pdf::from_markdown("```\nlet α = 1\n```").unwrap());
    assert_eq!(document.extract_text(0).unwrap().trim(), "let α = 1");
    assert_eq!(drawn_in(&document, 'l').1, "Courier");
    assert_eq!(drawn_in(&document, 'α').1, "DejaVuSans");
}

/// What is reported when no font has the characters: `named` by the converter
/// and `written` by the font they are left to.
fn missing(named: &str, written: &str) -> [String; 2] {
    [
        format!("no font has the character(s) {named}: they are not drawn"),
        format!(
            "font DejaVuSans has no glyph for {written}; written as .notdef, which shows and \
             extracts as nothing — register a font that covers them"
        ),
    ]
}

/// The messages of the warnings raised since they were last taken.
fn reported() -> Vec<String> {
    let warnings = drain_global_warnings().into_iter();
    warnings.map(|warning| warning.message).collect()
}

#[test]
fn test_characters_no_font_has_are_reported() {
    for convert in [Pdf::from_text, Pdf::from_markdown] {
        let _ = drain_global_warnings();
        convert("漢字 x").unwrap();
        assert_eq!(reported(), missing("U+5B57, U+6F22", "U+5B57, U+6F22"));
        convert("plain α").unwrap();
        assert!(drain_global_warnings().is_empty());
    }
}

/// Ten characters are named; of more, how many there are.
#[test]
fn test_the_report_of_missing_characters_names_ten() {
    let told = |count: u32| {
        let text: String = (0..count)
            .filter_map(|i| char::from_u32(0x4E00 + i))
            .collect();
        let _ = drain_global_warnings();
        Pdf::from_text(&text).unwrap();
        reported()
    };
    let eight = "U+4E00, U+4E01, U+4E02, U+4E03, U+4E04, U+4E05, U+4E06, U+4E07";
    let ten = format!("{eight}, U+4E08, U+4E09");
    assert_eq!(told(10), missing(&ten, &format!("{eight} and 2 more")));
    let twelve = format!("{ten}, and 2 more");
    assert_eq!(told(12), missing(&twelve, &format!("{eight} and 4 more")));
}

/// White space and control characters draw nothing, so no font lacks them.
#[test]
fn test_white_space_no_font_has_is_not_reported() {
    let _ = drain_global_warnings();
    Pdf::from_text("a\u{2003}b\tc\u{7}").unwrap();
    assert_eq!(reported(), [""; 0]);
}

/// A bundled font has a bold face, which headings are drawn in; text in one
/// font is one string.
#[test]
fn test_a_heading_outside_winansi_is_bold() {
    let document = open(Pdf::from_markdown("# αβγ\n\nplain δ words").unwrap());
    assert_eq!(drawn_in(&document, 'α').1, "DejaVuSans-Bold");
    assert_eq!(drawn_in(&document, 'δ').1, "DejaVuSans");
    let content = document.get_page_content_data(0).unwrap();
    let shows = content.windows(3).filter(|w| w == b" Tj").count();
    assert_eq!(shows, 2, "{}", String::from_utf8_lossy(&content));
}

#[test]
fn test_a_font_that_cannot_be_read_is_refused_by_name() {
    let fonts = [("Bad".to_string(), vec![1, 2, 3])];
    let refused = Pdf::from_markdown_with_fonts("x", &fonts).err().unwrap();
    assert_eq!(
        refused.to_string(),
        "Font error: the font `Bad` cannot be used: Failed to parse font: Failed to parse font \
         file: unknown magic"
    );
}

/// DejaVu Sans with the character map's entry for Greek alpha made one for a
/// character the bundled fonts lack.
#[test]
fn test_a_given_font_draws_what_the_bundled_fonts_lack() {
    let font = common::font_with_glyph_for(DEJAVU, '漢');
    let pdf = Pdf::from_markdown_with_fonts("漢 x", &[("Mine".to_string(), font)]).unwrap();
    let document = open(pdf);
    assert_eq!(document.extract_text(0).unwrap().trim(), "漢 x");
    assert_eq!(drawn_in(&document, '漢').1, "Mine");
    assert_eq!(drawn_in(&document, 'x').1, "DejaVuSans");
}

/// The parts of a cell that are drawn in different fonts follow each other.
#[test]
fn test_a_table_cell_is_drawn_in_every_font_it_needs() {
    let font = common::font_with_glyph_for(DEJAVU, '漢');
    let table = "| a漢b | c |\n|---|---|\n| d | e |";
    let pdf = Pdf::from_markdown_with_fonts(table, &[("Mine".to_string(), font)]).unwrap();
    let chars = open(pdf).extract_chars(0).unwrap();
    let find = |ch: char| chars.iter().find(|c| c.char == ch).unwrap();
    let mut end = 72.0;
    for ch in ['a', '漢', 'b'] {
        let at = find(ch);
        assert!((at.origin_x - end).abs() < 0.1, "{ch} at {} not {end}", at.origin_x);
        assert_eq!(at.origin_y, find('c').origin_y);
        end += at.advance_width;
    }
}

/// A table that does not fit goes on on the next page, below its top margin;
/// each rule is on the page of the row it belongs to.
#[test]
fn test_a_table_across_a_page_end_keeps_its_rules_and_rows_apart() {
    let table = "| head |\n|---|\n| one |\n| two |";
    // The page has room for the header alone, for one row, and for no line.
    // The rules are over the header, under it, and under the last row.
    for (empty, pages, rules) in [
        (32, ["first head one", "two"], [2, 1]),
        (33, ["first head", "one two"], [2, 1]),
        (34, ["first", "head one two"], [0, 3]),
    ] {
        let source = format!("first\n{}{table}", "\n".repeat(empty));
        let document = open(Pdf::from_markdown(&source).unwrap());
        assert_eq!(document.page_count().unwrap(), 2, "{empty}");
        for (page, expected) in rules.into_iter().enumerate() {
            let texts = document.extract_text_lines(page).unwrap();
            let lines = document.extract_lines(page).unwrap();
            assert_eq!(lines.len(), expected, "{empty}, page {page}");
            for line in &lines {
                let y = line.bbox.y;
                assert!((60.0..=720.0).contains(&y), "a rule at {y}");
                for text in &texts {
                    let is_apart = y > text.bbox.y + 9.0 || y < text.bbox.y;
                    assert!(is_apart, "a rule at {y} crosses {:?}", text.text);
                }
            }
        }
        for (page, expected) in pages.iter().enumerate() {
            let text = document.extract_text(page).unwrap();
            let words: Vec<&str> = text.split_whitespace().collect();
            assert_eq!(words.join(" "), *expected, "{empty}, page {page}");
        }
    }
}

/// A `]` before the `[` of a link is not its end.
#[test]
fn test_a_bracket_closed_before_a_link_is_not_its_end() {
    let pdf = Pdf::from_markdown("a][b](https://example.com) c").unwrap();
    assert_eq!(text(pdf).trim(), "a]b c");
}

/// The lines a bullet's text wraps to begin under its first word; a line
/// that has no bullet wraps to the margin.
#[test]
fn test_a_wrapped_bullet_hangs_and_a_wrapped_line_does_not() {
    let starts = |markdown: &str| -> Vec<f32> {
        let document = open(Pdf::from_markdown(markdown).unwrap());
        let words = document.extract_words(0).unwrap();
        let mut lines: Vec<(f32, f32)> = Vec::new();
        for word in words.iter().filter(|w| w.text != "\u{2022}") {
            match lines
                .iter_mut()
                .find(|(y, _)| (*y - word.bbox.y).abs() < 1.0)
            {
                Some((_, x)) => *x = x.min(word.bbox.x),
                None => lines.push((word.bbox.y, word.bbox.x)),
            }
        }
        lines.into_iter().map(|(_, x)| x).collect()
    };
    let words = "nnnn ".repeat(40);
    let bullet = starts(&format!("- {words}"));
    assert!(bullet.len() > 1);
    assert!(
        bullet
            .iter()
            .all(|x| (x - bullet[0]).abs() < 0.5 && *x > 75.0),
        "{bullet:?}"
    );
    let plain = starts(&words);
    assert!(plain.len() > 1);
    assert!(
        plain
            .iter()
            .all(|x| (x - plain[0]).abs() < 0.5 && *x < 75.0),
        "{plain:?}"
    );
}

#[test]
fn test_the_metadata_set_is_written() {
    let builder = || {
        PdfBuilder::new()
            .title("T")
            .author("A")
            .subject("S")
            .keywords("K, L")
    };
    for pdf in [
        builder().from_markdown("x").unwrap(),
        builder().from_text("x").unwrap(),
        builder().from_html("<p>x</p>").unwrap(),
    ] {
        let document = open(pdf);
        let info = document.trailer().as_dict().unwrap()["Info"].clone();
        let info = document.resolve_object(&info).unwrap();
        let info = info.as_dict().unwrap();
        for (key, value) in [
            ("Title", "T"),
            ("Author", "A"),
            ("Subject", "S"),
            ("Keywords", "K, L"),
        ] {
            assert_eq!(info.get(key).and_then(Object::as_string), Some(value.as_bytes()), "{key}");
        }
    }
}

mod common {
    use ttf_parser::Face;

    /// `font` as a TrueType font whose only character is `ch`, drawn as its
    /// letter `A`: the tables are kept and the character map is replaced.
    pub fn font_with_glyph_for(font: &[u8], ch: char) -> Vec<u8> {
        let glyph = Face::parse(font, 0).unwrap().glyph_index('A').unwrap().0;
        // One format 12 subtable for platform 3, encoding 10.
        let code = u32::from(ch);
        let mut map: Vec<u8> = Vec::new();
        for short in [0u16, 1, 3, 10] {
            map.extend(short.to_be_bytes());
        }
        map.extend(12u32.to_be_bytes());
        for short in [12u16, 0] {
            map.extend(short.to_be_bytes());
        }
        for long in [28, 0, 1, code, code, u32::from(glyph)] {
            map.extend(long.to_be_bytes());
        }
        replace_table(font, b"cmap", &map)
    }

    /// Put `table` at the end of the file and point its directory entry there.
    fn replace_table(font: &[u8], tag: &[u8; 4], table: &[u8]) -> Vec<u8> {
        let mut font = font.to_vec();
        while !font.len().is_multiple_of(4) {
            font.push(0);
        }
        let count = usize::from(u16::from_be_bytes([font[4], font[5]]));
        let entry = (0..count)
            .map(|i| 12 + i * 16)
            .find(|&at| &font[at..at + 4] == tag)
            .unwrap();
        let offset = font.len() as u32;
        font[entry + 8..entry + 12].copy_from_slice(&offset.to_be_bytes());
        font[entry + 12..entry + 16].copy_from_slice(&(table.len() as u32).to_be_bytes());
        font.extend_from_slice(table);
        font
    }
}
