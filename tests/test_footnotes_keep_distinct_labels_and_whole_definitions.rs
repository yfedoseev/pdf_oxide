//! Every footnote gets a label of its own, and a definition holds all of its
//! lines.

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

type Line = (f32, f32, f32, bool, &'static str);

fn page() -> Vec<Line> {
    vec![
        (72.0, 720.0, 11.0, false, "The report shows a clear gain"),
        (220.0, 726.0, 7.0, false, "1"),
        (72.0, 706.0, 11.0, false, "in the scores of the pupils and a small loss"),
        (296.0, 712.0, 7.0, false, "*"),
        (72.0, 692.0, 11.0, false, "in the figures for the schools of the district."),
        (
            72.0,
            678.0,
            11.0,
            false,
            "The study followed the same pupils over three years and",
        ),
        (
            72.0,
            664.0,
            11.0,
            false,
            "compared their results with those of a control group of",
        ),
        (
            72.0,
            650.0,
            11.0,
            false,
            "pupils from schools that did not take part in the study.",
        ),
        (
            72.0,
            636.0,
            11.0,
            false,
            "The groups were matched on age, sex and the results that",
        ),
        (
            72.0,
            622.0,
            11.0,
            false,
            "the pupils had in the first year of the study as a whole.",
        ),
        (
            72.0,
            120.0,
            8.0,
            false,
            "1 The first note is long enough that it has to wrap over",
        ),
        (80.0, 110.0, 8.0, false, "a second line of the page."),
        (72.0, 98.0, 8.0, false, "* The second note is short."),
    ]
}

#[test]
fn test_a_symbol_footnote_does_not_share_a_numbered_footnotes_label() {
    let out = md(&page());
    assert!(out.matches("[^1]:").count() <= 1, "one definition per label: {out}");
    let labels: Vec<&str> = out.lines().filter(|l| l.starts_with("[^")).collect();
    assert_eq!(labels.len(), 2, "two definitions: {out}");
}

#[test]
fn test_a_wrapped_footnote_definition_keeps_its_second_line() {
    let out = md(&page());
    let def = out
        .lines()
        .find(|l| l.starts_with("[^") && l.contains("first note"))
        .unwrap_or("");
    assert!(def.contains("a second line of the page"), "whole definition: {out}");
}

/// A line far below the last note is not its continuation.
#[test]
fn test_a_footer_line_far_below_a_note_is_not_part_of_the_definition() {
    let mut lines = page();
    lines.push((72.0, 60.0, 8.0, false, "Page 3 of the report"));
    let out = md(&lines);
    let def = out.lines().find(|l| l.starts_with("[^s1]")).unwrap_or("");
    assert!(!def.contains("Page 3"), "{out}");
}

/// Text of the other column set a line pitch under a note is not part of it.
#[test]
fn test_text_of_the_other_column_under_a_note_is_not_part_of_the_definition() {
    let mut lines: Vec<Line> = page()
        .into_iter()
        .filter(|l| !l.4.starts_with('*') && l.4 != "*")
        .collect();
    lines.push((330.0, 100.0, 8.0, false, "Permission to make copies of this work is granted."));
    let out = md(&lines);
    let def = out.lines().find(|l| l.starts_with("[^1]:")).unwrap_or("");
    assert!(def.contains("a second line of the page"), "{out}");
    assert!(!def.contains("Permission"), "{out}");
    assert!(out.contains("Permission to make copies"), "kept in the body: {out}");
}
