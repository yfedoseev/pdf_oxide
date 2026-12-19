//! A line that draws its word spaces as space glyphs sets its words apart
//! with them; a narrow gap at a change of font inside a word — a vowel with a
//! macron taken from another font subset, letter-spaced by about 0.09 em on a
//! justified line — is no word space there.
//!
//! The gap is the only evidence (ISO 32000-1:2008 §9.4.4 places each run by
//! its text matrix, and §14.8.2.5 leaves word breaks to the reader). The line
//! already draws a space glyph after its first word, so its words are marked;
//! a 0.09 em gap between two letters is tracking. A line that draws no space
//! glyph at all, whose words are set apart by position alone, still reads its
//! narrow word gaps as spaces.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Helvetica advances at 12 pt.
fn width(c: char) -> f32 {
    match c {
        'a' | 'e' | 'n' | 'u' | 'h' => 6.672,
        'c' => 6.0,
        'f' | 't' | ' ' => 3.336,
        'r' => 3.996,
        _ => panic!("no width for {c:?}"),
    }
}

/// One run: the font resource, its bytes, its text for widths, and the gap
/// before it in points.
type Run = (&'static str, &'static str, f32);

/// A one-page PDF drawing `runs` on one baseline, each run placed by its own
/// text matrix. `/F1` is Helvetica; `/F2` is `second_font`.
fn pdf(runs: &[Run], second_font: &str) -> Vec<u8> {
    text_objects(runs, second_font, false)
}

/// [`pdf`], each run in a text object of its own when `apart`, as producers
/// that place every glyph on its own draw them.
fn text_objects(runs: &[Run], second_font: &str, apart: bool) -> Vec<u8> {
    let mut x = 72.0f32;
    let mut content = String::from("BT ");
    for (font, text, gap) in runs {
        x += gap;
        if let Some(array) = text.strip_prefix('=') {
            // A run shown by `TJ`, written as is; its width is given after `|`.
            let (array, advance) = array.split_once('|').expect("TJ run width");
            content.push_str(&format!("/{font} 12 Tf 1 0 0 1 {x:.3} 700 Tm {array} TJ "));
            if apart {
                content.push_str("ET BT ");
            }
            x += advance.parse::<f32>().expect("width");
            continue;
        }
        content.push_str(&format!("/{font} 12 Tf 1 0 0 1 {x:.3} 700 Tm ({text}) Tj "));
        if apart {
            content.push_str("ET BT ");
        }
        x += text.chars().map(width).sum::<f32>();
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        second_font.to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref = out.len();
    out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).bytes());
    for o in offsets {
        out.extend(format!("{o:010} 00000 n \n").bytes());
    }
    out.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .bytes(),
    );
    out
}

const OBLIQUE: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>";

/// The same face in a second subset, its `a` drawing the vowel with a macron.
const SECOND_SUBSET: &str = "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEG+Helvetica \
     /FirstChar 97 /LastChar 97 /Widths [556] \
     /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [97 /amacron] >> >>";

/// "neat fetchatur", the two `a`s in `/F2`, `gap` before the second `a` and
/// before `tur`. The only space glyph is the one after `neat`.
fn row(gap: f32) -> [Run; 6] {
    [
        ("F1", "ne", 0.0),
        ("F2", "a", 0.0),
        ("F1", "t ", 0.0),
        ("F1", "fetch", 0.0),
        ("F2", "a", gap),
        ("F1", "tur", gap),
    ]
}

/// `html` with its tags dropped, each a word break.
fn without_tags(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            },
            _ if !in_tag => out.push(c),
            _ => {},
        }
    }
    out
}

/// Every text surface of page 0, each squeezed to single spaces. Separate
/// spans are set a space apart: a span boundary is not a word, but a space
/// inside one span's text is what this checks.
fn surfaces(bytes: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let squeeze = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let spans = doc
        .extract_spans(0)
        .expect("spans")
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let words: Vec<String> = doc
        .extract_words(0)
        .expect("words")
        .iter()
        .map(|w| w.text.clone())
        .collect();
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let structured: Vec<String> = doc
        .extract_structured(0)
        .expect("structured")
        .regions
        .iter()
        .map(|r| r.text.clone())
        .collect();
    vec![
        ("spans", squeeze(&spans)),
        ("text", squeeze(&doc.extract_text(0).expect("text"))),
        ("words", words.join(" ")),
        // The oblique runs are set in emphasis; the words are what is checked.
        ("markdown", squeeze(&md.replace('*', ""))),
        ("html", squeeze(&without_tags(&html))),
        ("structured", squeeze(&structured.join(" "))),
    ]
}

#[test]
fn test_a_letter_spaced_font_switch_inside_a_word_takes_no_space() {
    for gap in [0.0, 0.9, 1.1, 1.22] {
        for (name, text) in surfaces(pdf(&row(gap), OBLIQUE)) {
            assert_eq!(text, "neat fetchatur", "{name} at a {gap} pt gap");
        }
    }
}

#[test]
fn test_a_vowel_from_another_subset_of_the_face_stays_in_its_word() {
    for gap in [0.0, 1.1, 1.22] {
        for (name, text) in surfaces(pdf(&row(gap), SECOND_SUBSET)) {
            assert_eq!(text, "ne\u{101}t fetch\u{101}tur", "{name} at a {gap} pt gap");
        }
    }
}

/// A word space at a change of font is still a space.
#[test]
fn test_a_word_gap_at_a_font_switch_is_still_a_space() {
    let runs = [
        ("F1", "neat ", 0.0),
        ("F1", "fetch", 0.0),
        ("F2", "a", 3.9),
        ("F1", "tur", 0.0),
    ];
    for (name, text) in surfaces(pdf(&runs, OBLIQUE)) {
        assert_eq!(text, "neat fetch atur", "{name}");
    }
}

/// On a line with no space glyph, words set apart by position alone keep
/// their narrow gaps as spaces: each glyph in its own text object, 1.3 pt (0.108 em)
/// between the words, under the kerning guard, the glyphs abutting inside
/// them. Only the line's own gaps tell the words apart here.
#[test]
fn test_a_line_without_space_glyphs_keeps_its_narrow_word_gaps() {
    let runs = [
        ("F1", "t", 0.0),
        ("F1", "h", 0.0),
        ("F1", "e", 0.0),
        ("F1", "c", 1.3),
        ("F1", "u", 0.0),
        ("F1", "t", 0.0),
    ];
    for (name, text) in surfaces(text_objects(&runs, OBLIQUE, true)) {
        assert_eq!(text, "the cut", "{name}");
    }
}

/// A line can draw one space glyph and set its other words apart by
/// position: a gap of most of a space, with no glyph in it, is still a word
/// space there. Only a gap narrower than half the font's space is tracking.
#[test]
fn test_a_line_with_one_space_glyph_keeps_its_positional_word_gaps() {
    // 2.4 pt is 0.2 em, under the kerning guard, over half a space (1.67 pt).
    let runs = [
        ("F1", "the", 0.0),
        ("F1", "cat ", 2.4),
        ("F1", "hut", 0.0),
        ("F1", "net", 2.4),
        ("F1", "fur", 2.4),
    ];
    for (name, text) in surfaces(text_objects(&runs, OBLIQUE, true)) {
        assert_eq!(text, "the cat hut net fur", "{name}");
    }
}

/// A space the extractor makes for a wide `TJ` offset is no space glyph the
/// line draws: the line's narrow positional word gaps are still read.
#[test]
fn test_a_space_made_for_a_tj_offset_leaves_the_positional_word_gaps_read() {
    // t h e | c u t each glyph on its own, 1.3 pt (0.108 em) between the
    // words, then "and" and "un" a wide `TJ` offset apart.
    let runs = [
        ("F1", "t", 0.0),
        ("F1", "h", 0.0),
        ("F1", "e", 0.0),
        ("F1", "c", 1.3),
        ("F1", "u", 0.0),
        ("F1", "t", 0.0),
        ("F1", "=[(and) -400 (un)]|38.16", 1.3),
    ];
    for (name, text) in surfaces(text_objects(&runs, OBLIQUE, true)) {
        assert_eq!(text, "the cut and un", "{name}");
    }
}
