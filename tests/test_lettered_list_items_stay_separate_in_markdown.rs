//! Items marked `a)` / `b)` / `c)` are not CommonMark list markers, so each
//! must start its own block or the renderer runs them into one paragraph; an
//! abbreviation followed by a full stop is no marker at all.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// `lines`: (x, y, font size, bold, text).
fn pdf(lines: &[(f32, f32, f32, bool, &str)]) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, size, bold, text) in lines {
        let f = if *bold { "F2" } else { "F1" };
        c.push_str(&format!("BT /{f} {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn md(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

fn html(lines: &[(f32, f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_html(0, &ConversionOptions::default()).expect("html")
}

type Line = (f32, f32, f32, bool, &'static str);

fn page() -> Vec<Line> {
    vec![
        (72.0, 720.0, 10.0, false, "The options are the following ones:"),
        (72.0, 707.0, 10.0, false, "a\\) the first option on the list"),
        (72.0, 694.0, 10.0, false, "b\\) the second option on the list"),
        (72.0, 681.0, 10.0, false, "c\\) the third option on the list"),
    ]
}

#[test]
fn test_each_lettered_item_is_a_block_of_its_own() {
    let out = md(&page());
    for item in ["a) the first", "b) the second", "c) the third"] {
        let at = out
            .find(item)
            .unwrap_or_else(|| panic!("{item} missing: {out:?}"));
        let before = &out[..at];
        assert!(
            before.ends_with("\n\n") || before.ends_with("  \n") || before.ends_with("\\\n"),
            "{item} starts a block: {out:?}"
        );
    }
}

#[test]
fn test_each_lettered_item_is_a_paragraph_of_its_own_in_html() {
    let out = html(&page());
    for item in ["a) the first", "b) the second", "c) the third"] {
        assert!(out.contains(&format!("<p>{item}")), "{item} is a paragraph: {out}");
    }
}

/// A wrapped line that opens with an initial (`J. Smith`) continues its
/// paragraph; only a marker closed by a parenthesis opens an item.
#[test]
fn test_a_wrapped_line_opening_with_an_initial_stays_in_its_paragraph() {
    let out = html(&[
        (
            72.0,
            720.0,
            10.0,
            false,
            "The report was written by the committee together with",
        ),
        (72.0, 708.0, 10.0, false, "J. Smith and others who joined it late in the year."),
    ]);
    assert!(out.contains("together with J. Smith"), "one paragraph: {out}");
}

/// Notes lettered `A.` / `B.` each follow a line that ended a sentence, so
/// each opens its own paragraph.
#[test]
fn test_lettered_entries_after_a_finished_sentence_stay_separate_in_html() {
    let out = html(&[
        (72.0, 720.0, 10.0, false, "NOTES: A. CL includes probe capacitance."),
        (72.0, 708.0, 10.0, false, "B. Phase relationships were chosen arbitrarily."),
        (72.0, 696.0, 10.0, false, "C. For clock inputs the duty cycle is 50%."),
    ]);
    for needle in ["B. Phase", "C. For clock"] {
        assert!(out.contains(&format!("<p>{needle}")), "{needle} opens its own paragraph: {out}");
    }
}

/// A line that ends on a lone initial (`E.`) has not ended its sentence, so
/// a following line that opens on another initial stays in the paragraph.
#[test]
fn test_a_line_ending_on_an_initial_does_not_open_a_new_paragraph_in_html() {
    let out = html(&[
        (72.0, 720.0, 10.0, false, "H. Ren, F. Pientka, S. Hart, B. Scharf, E."),
        (
            72.0,
            708.0,
            10.0,
            false,
            "M. Hankiewicz, and A. Yacoby, Topological superconductivity.",
        ),
    ]);
    assert!(out.contains("E. M. Hankiewicz"), "one paragraph: {out}");
}
