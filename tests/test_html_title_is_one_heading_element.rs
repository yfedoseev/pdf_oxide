//! A display title is one heading, however many runs the producer drew it in.
//!
//! A typesetter that emits one run per word gives a title no internal
//! structure at all: `Lanterns`, ` `, `Along`, ` `, `Quiet`, … are
//! separate show-strings on one baseline. ISO 32000-1:2008 §9.4.4 applies each
//! glyph's displacement along the writing axis, so a line is one unbroken
//! interval whatever it is cut into, and nothing in the file says these are
//! seven headings.
//!
//! The HTML emitter groups *contiguous* same-level spans, which is correct.
//! What broke it is that the words were not contiguous: on a two-column page
//! the column partition bucketed them by their own left edges and scattered
//! them through the stream, so each was promoted to a heading of its own with
//! nothing adjacent sharing its level.
//!
//! Before, such a title came out as five `<h2>` elements, one per word,
//! among the many headings of the page.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn advance_mille(c: char) -> u32 {
    match c {
        'i' | 'j' | 'l' | '.' | ',' | ':' | '\'' => 278,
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

const TITLE_WORDS: [&str; 5] = ["Lanterns", "Along", "Quiet", "Harbour", "Walls"];

/// The title, one run per word, with the word spaces in their own runs — and
/// the words bold while the spaces are roman, which is what the source does.
fn page(title_size: f32) -> String {
    let mut c = String::new();
    let mut x = 60.0f32;
    for (i, w) in TITLE_WORDS.iter().enumerate() {
        c.push_str(&run("F1", w, title_size, x, 700.0));
        x += text_width(w, title_size);
        if i + 1 < TITLE_WORDS.len() {
            c.push_str(&run("F2", " ", title_size, x, 700.0));
            x += text_width(" ", title_size);
        }
    }
    // Two columns of body beneath it, enough lines to read as multi-column.
    for i in 0..14 {
        let y = 660.0 - i as f32 * 12.0;
        c.push_str(&run("F2", "the body of the paper continues here", 10.0, 60.0, y));
        c.push_str(&run("F2", "and the second column runs alongside", 10.0, 330.0, y - 4.0));
    }
    c
}

fn html(pdf: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open fixture");
    doc.to_html(0, &ConversionOptions::default())
        .expect("to_html")
}

/// Count heading elements, at any level.
fn heading_count(html: &str) -> usize {
    (1..=6)
        .map(|n| html.matches(&format!("<h{n}")).count())
        .sum()
}

/// The title is one element, and it carries all five words.
#[test]
fn test_word_per_word_title_is_one_heading() {
    let out = html(&build_pdf(page(18.0)));
    let joined = TITLE_WORDS.join(" ");
    assert!(out.contains(&joined), "the title's words must read as one phrase, got:\n{out}");
    assert_eq!(
        heading_count(&out),
        1,
        "one title is one heading element, got {} in:\n{out}",
        heading_count(&out)
    );
}

/// No empty paragraph is emitted between the pieces of what used to be
/// several headings — the artefact that accompanied the atomised title.
#[test]
fn test_no_empty_paragraph_is_emitted_around_the_title() {
    let out = html(&build_pdf(page(18.0)));
    assert!(!out.contains("<p></p>"), "an empty paragraph survived in:\n{out}");
}

/// The counter-case: two genuine headings at different sizes stay two, so the
/// rule cannot degenerate into "never split a heading".
#[test]
fn test_two_genuine_headings_stay_two() {
    let mut c = page(18.0);
    // A second, smaller heading below the title and above the body.
    c.push_str(&run("F1", "Abstract", 13.0, 60.0, 676.0));
    let out = html(&build_pdf(c));
    assert_eq!(
        heading_count(&out),
        2,
        "a title and a section heading are two elements, got {} in:\n{out}",
        heading_count(&out)
    );
}
