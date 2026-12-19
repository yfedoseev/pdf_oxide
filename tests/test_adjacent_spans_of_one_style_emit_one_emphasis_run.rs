//! One run of bold text is one `**…**`, however many spans it is drawn in.
//!
//! A typesetter that emits one run per word puts the word spaces in spans of
//! their own. Those spans carry no glyph, so they have no weight to show — but
//! the markdown emitter asked `is_bold` about them, and its Conservative mode
//! answers `false` for anything without a visible character, *"only apply bold
//! to content-bearing text"*. The style therefore changed at every space, and
//! the emitter closed and reopened the markers around every single word:
//!
//! ```text
//! **small boats** **drift** **past** **the** **quiet** **harbour**
//! ```
//!
//! On a page set this way the markers run into the hundreds. No reference
//! produces anything comparable, and the markdown is unreadable.
//!
//! The answer for a blank span is neither `true` nor `false` — it is that the
//! question does not apply. A span with no glyphs is transparent to emphasis:
//! it neither opens a run nor closes one.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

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

/// `/F1` is bold, `/F2` is roman.
fn build_pdf(content: String) -> Vec<u8> {
    let content = content.into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold \
             /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            widths_array()
        )
        .into_bytes(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            widths_array()
        )
        .into_bytes(),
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

fn run(font: &str, text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /{font} {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// Lay `words` out one run per word, with each word space its own run in
/// `space_font`.
fn word_per_run(c: &mut String, words: &[&str], word_font: &str, space_font: &str, y: f32) {
    let mut x = 60.0f32;
    for (i, w) in words.iter().enumerate() {
        c.push_str(&run(word_font, w, 11.0, x, y));
        x += text_width(w, 11.0);
        if i + 1 < words.len() {
            c.push_str(&run(space_font, " ", 11.0, x, y));
            x += text_width(" ", 11.0);
        }
    }
}

const BOLD_LINE: [&str; 8] = [
    "small", "boats", "drift", "past", "the", "quiet", "harbour", "today",
];

fn markdown(pdf: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open fixture");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("to_markdown")
}

/// The word spaces are set in the bold face too, so nothing but the
/// whitespace test can be closing the run.
#[test]
fn test_bold_line_drawn_one_run_per_word_emits_one_emphasis_run() {
    let mut c = String::new();
    word_per_run(&mut c, &BOLD_LINE, "F1", "F1", 700.0);
    let md = markdown(&build_pdf(c));
    assert_eq!(
        md.matches("**").count(),
        2,
        "one bold line is one emphasis run, got {} markers in:\n{md}",
        md.matches("**").count()
    );
    assert!(
        md.contains(&format!("**{}**", BOLD_LINE.join(" "))),
        "the whole line must sit inside one run:\n{md}"
    );
}

/// The same line with the word spaces taken from the roman face, which is
/// what a real typesetter does — the span's own weight must not matter,
/// because it draws nothing.
#[test]
fn test_roman_word_space_does_not_break_a_bold_run() {
    let mut c = String::new();
    word_per_run(&mut c, &BOLD_LINE, "F1", "F2", 700.0);
    let md = markdown(&build_pdf(c));
    assert_eq!(
        md.matches("**").count(),
        2,
        "a blank span has no weight to show, got {} markers in:\n{md}",
        md.matches("**").count()
    );
}

/// The counter-case: a genuine bold word inside plain prose still gets its
/// own run. Making blanks transparent must not make everything one run.
#[test]
fn test_bold_word_inside_plain_prose_still_emits_its_own_run() {
    let mut c = String::new();
    let mut x = 60.0f32;
    for (font, word) in [
        ("F2", "the"),
        ("F2", "committee"),
        ("F1", "rejected"),
        ("F2", "the"),
        ("F2", "proposal"),
        ("F2", "entirely"),
    ] {
        c.push_str(&run(font, word, 11.0, x, 700.0));
        x += text_width(word, 11.0);
        c.push_str(&run("F2", " ", 11.0, x, 700.0));
        x += text_width(" ", 11.0);
    }
    let md = markdown(&build_pdf(c));
    assert!(md.contains("**rejected**"), "a genuine bold word must keep its own run:\n{md}");
    assert_eq!(
        md.matches("**").count(),
        2,
        "exactly one run, got {} markers in:\n{md}",
        md.matches("**").count()
    );
}

/// A closing marker may not have whitespace before it — `**bold **` is not
/// emphasis in CommonMark. This is the failure a naive "spaces are bold too"
/// fix would introduce.
#[test]
fn test_no_emphasis_run_ends_on_whitespace() {
    let mut c = String::new();
    word_per_run(&mut c, &BOLD_LINE, "F1", "F1", 700.0);
    // Plain prose after the bold line, on the next line down.
    c.push_str(&run("F2", "and the ordinary body text follows", 11.0, 60.0, 686.0));
    let md = markdown(&build_pdf(c));
    assert!(
        !md.contains(" **") || !md.contains("** "),
        "sanity: the fixture must produce both a run and following prose:\n{md}"
    );
    assert!(
        !md.contains(" **\n") && !md.contains("  **"),
        "an emphasis run closed on whitespace:\n{md}"
    );
    for (i, _) in md.match_indices("**") {
        let before = md[..i].chars().next_back();
        if let Some(ch) = before {
            assert!(
                !(ch == ' ' && md[..i].trim_end().ends_with(|c: char| c.is_alphanumeric())),
                "a closing marker preceded by a space in:\n{md}"
            );
        }
    }
}
