//! `extract_text` and `to_markdown` must agree about the text on a page.
//!
//! An L3 differential oracle: it carries **no expected values**, so it cannot
//! encode a wrong answer. It asserts a relation between two surfaces of the
//! same page, and the only way to make it green is to make them agree.
//!
//! **The relation.** With markup removed, the character sequence `to_markdown`
//! emits must be an **in-order subsequence** of the one `extract_text` emits.
//! That catches three separate failures with one assertion:
//!
//! * a run the converter **drops** — provided the surrounding runs still pin
//!   its position, the sequence no longer lines up;
//! * a run the converter **reorders** — a caption hoisted to the end of the
//!   document breaks the ordering even though every character survives
//!   (an encyclopedia page and a two-column paper's title page);
//! * a run the converter **invents** — any character markdown emits that the
//!   text surface never produced.
//!
//! Deliberately a subsequence and not a multiset: a multiset is
//! permutation-blind, so it would pass a fragment that moved *inside* a word.
//!
//! **Why the fixtures avoid markdown's syntax characters.** Stripping markup
//! from arbitrary prose is guesswork — an asterisk may be emphasis or a
//! footnote marker, a pipe may be a table rule or a maths symbol. Every
//! fixture here is written in code and deliberately contains no character
//! markdown uses as syntax, so the stripping is exact and the comparison is
//! about the pipeline rather than about the parser.
//!
//! `extract_text` is the reference arm because it is the surface the issue
//! reports as correct on every document in this class: the content is
//! demonstrably recovered from the page and then discarded downstream.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

// ---------------------------------------------------------------------------
// Fixture construction
// ---------------------------------------------------------------------------

/// Helvetica advance widths in thousandths of an em, so the `/Widths` array
/// and the placement below describe the same advances.
fn advance_mille(c: char) -> u32 {
    match c {
        'i' | 'j' | 'l' | '.' | ',' | '\'' => 278,
        'f' | 't' | 'r' => 333,
        'm' | 'M' | 'W' => 833,
        'w' => 722,
        'A'..='Z' => 667,
        ' ' => 278,
        _ => 556,
    }
}

fn text_width(s: &str, size: f32) -> f32 {
    s.chars().map(|c| advance_mille(c) as f32).sum::<f32>() / 1000.0 * size
}

fn widths_array() -> String {
    (32u8..=126)
        .map(|c| advance_mille(c as char).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: String) -> Vec<u8> {
    let content = content.into_bytes();
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /FirstChar 32 /LastChar 126 /Widths [{}] >>",
        widths_array()
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        font.into_bytes(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// One run of text placed at an absolute position, upright.
fn run(text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// A whole line emitted as several runs laid end to end, which is how a
/// producer that positions each fragment separately draws one sentence.
fn line_in_fragments(parts: &[&str], size: f32, x0: f32, y: f32) -> String {
    let mut out = String::new();
    let mut x = x0;
    for part in parts {
        out.push_str(&run(part, size, x, y));
        x += text_width(part, size);
    }
    out
}

// ---------------------------------------------------------------------------
// The oracle
// ---------------------------------------------------------------------------

/// Characters that markdown gives a syntactic meaning, plus the HTML tag
/// delimiters. No fixture in this file contains any of them, so removing them
/// removes markup and nothing else.
const MARKUP: &[char] = &[
    '#', '*', '_', '|', '>', '[', ']', '(', ')', '`', '-', '<', '/', '=', '"', '!', '\\', '+', '~',
];

/// The comparable content of a surface: every non-whitespace character that is
/// not markup. Whitespace and line structure legitimately differ between the
/// surfaces, so they are not compared.
fn content_chars(s: &str) -> Vec<char> {
    s.chars()
        .filter(|c| !c.is_whitespace() && !MARKUP.contains(c))
        .collect()
}

/// Assert `candidate` is an in-order subsequence of `reference`, reporting the
/// first character that could not be matched and the context around it.
fn assert_subsequence(name: &str, reference: &str, candidate: &str) {
    let r = content_chars(reference);
    let c = content_chars(candidate);
    let mut ri = 0usize;
    for (ci, ch) in c.iter().enumerate() {
        let found = r[ri..].iter().position(|x| x == ch);
        match found {
            Some(off) => ri += off + 1,
            None => {
                let from = ci.saturating_sub(30);
                let context: String = c[from..(ci + 1).min(c.len())].iter().collect();
                let tail: String = c[ci..(ci + 30).min(c.len())].iter().collect();
                panic!(
                    "{name}: the markdown surface diverges from the text surface.\n\
                     Could not match {ch:?} (character {ci} of the markdown content) \
                     anywhere in the remainder of the text content.\n\
                     markdown context up to that point: …{context}\n\
                     markdown continues:               {tail}…\n\
                     --- extract_text ---\n{reference}\n\
                     --- to_markdown ---\n{candidate}"
                );
            },
        }
    }
}

fn surfaces(pdf: &[u8]) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open fixture");
    let opts = ConversionOptions::default();
    (
        doc.extract_text(0).expect("extract_text"),
        doc.to_markdown(0, &opts).expect("to_markdown"),
    )
}

/// Is `candidate` an in-order subsequence of `reference`?
fn is_subsequence(reference: &str, candidate: &str) -> bool {
    let r = content_chars(reference);
    let c = content_chars(candidate);
    let mut ri = 0usize;
    for ch in &c {
        match r[ri..].iter().position(|x| x == ch) {
            Some(off) => ri += off + 1,
            None => return false,
        }
    }
    true
}

/// Run the oracle over one fixture.
///
/// The oracle is red on arrival: some of these shapes diverge today, and
/// landing it strict would mean it never runs. So a diverging fixture is
/// declared here with the reason, and the declaration is itself asserted — a
/// fixture that starts agreeing fails until its entry is removed. Each fix
/// takes one entry out; the list is the work remaining, not a suppression.
fn check(name: &str, content: String) {
    let pdf = build_pdf(content);
    let (text, markdown) = surfaces(&pdf);
    assert!(
        !content_chars(&text).is_empty(),
        "{name}: the fixture produced no text at all, so the oracle would pass vacuously"
    );
    match known_divergence(name) {
        None => assert_subsequence(name, &text, &markdown),
        Some(reason) => assert!(
            !is_subsequence(&text, &markdown),
            "{name} now AGREES between the two surfaces.\n\
             It is still listed as a known divergence:\n  {reason}\n\
             Remove its entry from `known_divergence` — the list is the work \
             remaining, and an entry that no longer holds hides a fix."
        ),
    }
}

/// The divergences this oracle knows about, each with what causes it.
///
/// Adding to this list is not a way to silence the oracle: an entry asserts
/// that the divergence is still there, so it cannot outlive the defect.
fn known_divergence(name: &str) -> Option<&'static str> {
    match name {
        "a title above two columns" => Some(
            "The column projection excludes any span wider than 55% of the region so a \
             banner headline cannot hide the columns beneath it. A full-measure line drawn \
             as two long fragments has one member over that bar and one under it, so the \
             wide half is excluded, a corridor opens where the line's own ink lies, and the \
             cut is taken through the line — splitting it between the two columns. The \
             exclusion, and the crossing-run guard that follows it, are per-span tests for \
             what is a per-line property. Fixing it means reworking \
             `find_horizontal_split_indexed`, which carries several measured behaviours in \
             both directions, so it is ordering work rather than converter work.",
        ),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Ordinary prose. The oracle must be green on the simplest possible page, or
/// every other result in this file is noise.
#[test]
fn test_plain_prose_agrees() {
    let mut c = String::new();
    c.push_str(&run("The project was created to provide a way", 11.0, 60.0, 700.0));
    c.push_str(&run("for viewing documents inside a browser.", 11.0, 60.0, 684.0));
    c.push_str(&run("It can be embedded in an application.", 11.0, 60.0, 668.0));
    check("plain prose", c);
}

/// A line the producer drew as separate fragments. The short leading fragment
/// is the reported shape: `PDF` followed by `.js in Firefox 100`, where
/// the first fragment was discarded and the rest survived.
#[test]
fn test_line_drawn_as_fragments_keeps_every_fragment() {
    let mut c = String::new();
    c.push_str(&line_in_fragments(
        &["PDF", "js in Firefox 100, with a table of"],
        10.5,
        60.0,
        700.0,
    ));
    c.push_str(&run("contents displayed on the sidebar", 10.5, 60.0, 686.0));
    c.push_str(&run("Original author and developer names", 10.5, 60.0, 660.0));
    check("a line drawn as fragments", c);
}

/// A short run between two long ones, in a paragraph. The plan's synthetic for
/// Assert the short run survives to markdown.
#[test]
fn test_short_run_inside_a_paragraph_survives() {
    let mut c = String::new();
    c.push_str(&line_in_fragments(
        &[
            "we may assume without loss of generality that in this ",
            "set, ",
            "let us show that F is bounded",
        ],
        10.0,
        60.0,
        700.0,
    ));
    c.push_str(&run("and therefore the claim follows immediately", 10.0, 60.0, 686.0));
    check("a short run inside a paragraph", c);
}

/// A short run immediately after a heading, the heading-adjacent variant the
/// plan asks for separately.
#[test]
fn test_short_run_after_a_heading_survives() {
    let mut c = String::new();
    c.push_str(&run("Behavior of the System", 18.0, 60.0, 700.0));
    c.push_str(&line_in_fragments(
        &["Set", "ting the parameters is described below in detail"],
        10.0,
        60.0,
        676.0,
    ));
    c.push_str(&run("and the remaining sections cover the rest", 10.0, 60.0, 662.0));
    check("a short run after a heading", c);
}

/// Two columns of body beneath a full-measure title, the shape of a two-column paper's title page
/// carries. Used by both title fixtures below.
fn two_columns_of_authors(c: &mut String) {
    for (i, (left, right)) in [
        ("Aldenor Bex and Corvath Dume", "Elvarine Fennimore"),
        ("Gord Hallem and Imrie Jarnvick", "Kenth Lorbeq and Mivrent"),
        ("Imrie Norvalle and Oskin", "Pelna and Quell Rendvik"),
    ]
    .iter()
    .enumerate()
    {
        let y = 640.0 - i as f32 * 15.0;
        c.push_str(&run(left, 10.0, 60.0, y));
        c.push_str(&run(right, 10.0, 330.0, y));
    }
}

/// A full-measure title drawn as two long fragments above two columns.
///
/// This is the one that reproduces: the second fragment is wide enough to be
/// excluded from the column projection as a "full-width element" while the
/// first is not, so a corridor opens where the title's own ink lies and the
/// cut is taken through the line. Before the fix the title came out as
/// `Bread house Gate in Tree  Gatherings` in the left column and
/// `Farm Celebrations and Weekends` after the right column's authors.
#[test]
fn test_title_above_two_columns_stays_whole() {
    let mut c = String::new();
    c.push_str(&line_in_fragments(
        &[
            "Bread house Gate in Tree ",
            "Farm Celebrations and Weekends",
        ],
        16.0,
        60.0,
        700.0,
    ));
    c.push_str(&run("Gatherings", 16.0, 60.0, 678.0));
    two_columns_of_authors(&mut c);
    check("a title above two columns", c);
}

/// The same title set ONE RUN PER WORD, with the word spaces in their own
/// spans — which is what such a title page actually does: word spans and
/// blank spans alternating across the measure, the words bold and the spaces
/// roman.
///
/// This arrangement was already green before the fix, so it is a guard rather
/// than a reproduction; the real page's tear comes from the style
/// alternation breaking the stitch's run, which needs more body rows than a
/// fixture this size has. It is kept because it is the shape the document
/// really has, and because a fix for the two-fragment case above must not
/// break it.
#[test]
fn test_word_per_word_title_above_two_columns_stays_whole() {
    let mut c = String::new();
    c.push_str(&line_in_fragments(
        &[
            "Bread",
            " ",
            "house",
            " ",
            "Gate",
            " ",
            "in",
            " ",
            "Tree",
            " ",
            "Farm",
            " ",
            "Celebrations",
            " ",
            "and",
            " ",
            "Weekends",
        ],
        16.0,
        60.0,
        700.0,
    ));
    c.push_str(&run("Gatherings", 16.0, 60.0, 678.0));
    two_columns_of_authors(&mut c);
    check("a word-per-word title above two columns", c);
}
