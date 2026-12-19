//! A subscript or superscript is read with the base it is set against, in
//! the order the line is drawn, on every text surface.
//!
//! Each case draws a line of base runs and smaller runs raised or lowered
//! beside them (ISO 32000-1:2008 §9.4.4 places each run by its text matrix;
//! nothing in the content stream says which base a script belongs to), in a
//! fixed-pitch font so the geometry is exact.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One run: its text, size in points, and the rise of its baseline above the
/// line's in points. Runs follow each other with no gap.
type Run = (&'static str, f32, f32);

/// A one-page PDF drawing `lines` (each a list of runs, top line first) in
/// Courier, whose every glyph advances 0.6 em.
fn pdf(lines: &[&[Run]]) -> Vec<u8> {
    let mut content = String::from("BT ");
    for (n, runs) in lines.iter().enumerate() {
        let baseline = 700.0 - 30.0 * n as f32;
        let mut x = 72.0f32;
        for (text, size, rise) in runs.iter() {
            // Parentheses and backslashes are escaped in a literal string
            // (ISO 32000-1:2008 §7.3.4.2).
            let literal = text
                .replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)");
            content.push_str(&format!(
                "/F1 {size} Tf 1 0 0 1 {x:.3} {:.3} Tm ({literal}) Tj ",
                baseline + rise
            ));
            x += text.chars().count() as f32 * 0.6 * size;
        }
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>".to_string(),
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

/// `html` with its tags dropped (a script's `<sub>` reads in place).
fn without_tags(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {},
        }
    }
    out
}

/// The text, markdown and HTML of page 0, each with all white space removed:
/// these cases check which characters follow which, not the spacing.
fn surfaces(bytes: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let squeeze = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    let html = doc.to_html(0, &options).expect("html");
    vec![
        ("text", squeeze(&doc.extract_text(0).expect("text"))),
        ("markdown", squeeze(&md.replace(['*', '_', '\\'], ""))),
        ("html", squeeze(&without_tags(&html))),
    ]
}

fn assert_reads(lines: &[&[Run]], expected: &str) {
    for (name, text) in surfaces(pdf(lines)) {
        // Order is what is read here, not a script's form: the text surface
        // may write a lowered or raised digit as its script character.
        let text: String = text.chars().map(plain_script).collect();
        assert!(text.contains(expected), "{name}: expected {expected:?} in order, got {text:?}");
    }
}

/// A subscript or superscript character as the plain character drawn.
fn plain_script(c: char) -> char {
    match c {
        '\u{2080}'..='\u{2089}' => char::from_digit(c as u32 - 0x2080, 10).unwrap_or(c),
        '\u{2070}' => '0',
        '\u{00B9}' => '1',
        '\u{00B2}' => '2',
        '\u{00B3}' => '3',
        '\u{2074}'..='\u{2079}' => char::from_digit(c as u32 - 0x2070, 10).unwrap_or(c),
        '\u{208A}' | '\u{207A}' => '+',
        '\u{208B}' | '\u{207B}' => '-',
        '\u{2099}' | '\u{207F}' => 'n',
        '\u{1D62}' | '\u{2071}' => 'i',
        _ => c,
    }
}

/// Several bases on one display line each carry the same subscript: every
/// subscript stays after its own base.
#[test]
fn test_each_base_keeps_its_own_subscript_on_a_display_line() {
    let line: &[Run] = &[
        ("u", 10.0, 0.0),
        ("i", 7.0, -2.0),
        ("(t) = f", 10.0, 0.0),
        ("i", 7.0, -2.0),
        ("(t) in W", 10.0, 0.0),
        ("i", 7.0, -2.0),
        ("(t)", 10.0, 0.0),
    ];
    assert_reads(&[line], "ui(t)=fi(t)inWi(t)");
}

/// Subscripts in a list of indexed terms stay inline with their bases, not on
/// a line of their own.
#[test]
fn test_the_subscripts_of_an_indexed_list_stay_inline() {
    let line: &[Run] = &[
        ("(b", 10.0, 0.0),
        ("1", 7.0, -2.5),
        (", . . . , b", 10.0, 0.0),
        ("n", 7.0, -2.5),
        (")", 10.0, 0.0),
    ];
    assert_reads(&[line], "(b1,...,bn)");
}

/// A superscript after a closing bar, then a base with a two-digit
/// subscript: the characters read in the order they are drawn.
#[test]
fn test_a_superscript_then_a_subscripted_base_keep_their_order() {
    let line: &[Run] = &[
        ("|P|", 10.0, 0.0),
        ("-1", 7.0, 4.0),
        ("P", 10.0, 0.0),
        ("12", 7.0, -2.0),
        (" = x", 10.0, 0.0),
    ];
    assert_reads(&[line], "|P|-1P12=x");
}

/// A subscript after a symbol that follows punctuation stays with that
/// symbol, and the sign after the subscript keeps its place.
#[test]
fn test_a_subscript_after_punctuation_stays_with_its_symbol() {
    let line: &[Run] = &[
        ("a, t", 10.0, 0.0),
        ("i2", 7.0, -2.0),
        (" + s", 10.0, 0.0),
        ("l-1", 7.0, -2.0),
        (" - s", 10.0, 0.0),
    ];
    assert_reads(&[line], "a,ti2+sl-1-s");
}

/// The spaces a line draws stay where it draws them on either side of a
/// subscript: none between a base and its subscript, one before and after
/// the sign that follows. Whitespace is collapsed here, not removed, so a
/// space moved from before the sign to after the subscript fails.
#[test]
fn test_the_spaces_around_a_subscript_stay_where_they_are_drawn() {
    let line: &[Run] = &[
        ("a, t", 10.0, 0.0),
        ("i2", 7.0, -2.0),
        (" + s", 10.0, 0.0),
        ("l-1", 7.0, -2.0),
        (" - s", 10.0, 0.0),
    ];
    let doc = PdfDocument::from_bytes(pdf(&[line])).expect("open");
    let collapse = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    let html = doc.to_html(0, &options).expect("html");
    for (name, text) in [
        ("text", collapse(&doc.extract_text(0).expect("text"))),
        ("markdown", collapse(&without_tags(&md.replace(['*', '_', '\\'], "")))),
        ("html", collapse(&without_tags(&html))),
    ] {
        assert!(
            text.contains("a, ti2 + sl-1 - s"),
            "{name}: expected the drawn spaces kept, got {text:?}"
        );
    }
}
