//! Monospace code keeps its text exactly: a fence longer than any backtick run
//! in it, the indent each line is drawn at, and the blank lines between its
//! lines; both surfaces mark it as code.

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

/// `(x, y, mono, text)`: Helvetica 10 pt, or Courier 10 pt (6 pt a character).
fn pdf(lines: &[(f32, f32, bool, &str)]) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, mono, text) in lines {
        let f = if *mono { "F2" } else { "F1" };
        c.push_str(&format!("BT /{f} 10 Tf {x} {y} Td ({text}) Tj ET\n"));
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
    ])
}

fn md(lines: &[(f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("md")
}

fn html(lines: &[(f32, f32, bool, &str)]) -> String {
    let doc = PdfDocument::from_bytes(pdf(lines)).expect("open");
    doc.to_html(0, &ConversionOptions::default()).expect("html")
}

#[test]
fn test_a_fence_is_longer_than_a_backtick_run_in_the_code() {
    let out = md(&[
        (72.0, 720.0, false, "The script is run as follows:"),
        (72.0, 700.0, true, "echo start"),
        (72.0, 688.0, true, "```"),
        (72.0, 676.0, true, "echo end"),
    ]);
    assert!(out.contains("````\necho start\n```\necho end\n````"), "{out}");
}

#[test]
fn test_code_keeps_the_indent_each_line_is_drawn_at() {
    let out = md(&[
        (72.0, 720.0, false, "The function is the following one:"),
        (72.0, 700.0, true, "if ready:"),
        (96.0, 688.0, true, "return value"),
    ]);
    assert!(out.contains("if ready:\n    return value"), "four columns of indent: {out:?}");
}

#[test]
fn test_code_keeps_a_blank_line_between_its_lines() {
    let out = md(&[
        (72.0, 720.0, false, "The two steps of the script are these:"),
        (72.0, 700.0, true, "first = 1"),
        (72.0, 688.0, true, "second = 2"),
        (72.0, 664.0, true, "third = 3"),
    ]);
    assert!(out.contains("second = 2\n\nthird = 3"), "blank line kept: {out}");
}

#[test]
fn test_html_marks_monospace_lines_as_code() {
    let out = html(&[
        (72.0, 720.0, false, "The script is run as follows:"),
        (72.0, 700.0, true, "echo start"),
        (72.0, 688.0, true, "echo end"),
    ]);
    assert!(out.contains("<pre><code>") && out.contains("echo start\necho end"), "{out}");
}

/// A monospace word inside a line of prose is part of the prose.
#[test]
fn test_a_monospace_word_in_a_line_of_prose_is_not_a_code_block() {
    let lines = [
        (72.0, 720.0, false, "To begin the run the command"),
        (231.0, 720.0, true, "start"),
        (265.0, 720.0, false, "from the shell and wait for it."),
    ];
    let h = html(&lines);
    assert!(!h.contains("<pre>"), "{h}");
    let m = md(&lines);
    assert!(!m.contains("```"), "{m}");
}

/// A page-sized gap between two lines of code is not that many blank lines,
/// and a run drawn far to the right is not that many spaces of indent.
#[test]
fn test_a_huge_gap_in_code_does_not_make_a_huge_output() {
    let lines = [
        (72.0, 780.0, true, "first = 1"),
        (72.0, 12.0, true, "second = 2"),
        (5000.0, 12.0, true, "third = 3"),
    ];
    let (m, h) = (md(&lines), html(&lines));
    assert!(m.len() < 2000 && h.len() < 2000, "bounded output: {} {}", m.len(), h.len());
    assert!(m.matches("\n\n").count() <= 8 && h.matches("\n\n").count() <= 8, "{m:?} {h:?}");
}

/// A title set large in a monospace face is a heading, not code.
#[test]
fn test_a_large_monospace_title_is_a_heading_not_code() {
    let mut c = String::new();
    c.push_str("BT /F2 24 Tf 72 720 Td (Release Notes) Tj ET\n");
    for (i, l) in [
        "The notes below describe the changes made in the release and they",
        "are listed in the order in which the changes were made to the code,",
        "with the most recent change last, so that a reader can follow them.",
    ]
    .iter()
    .enumerate()
    {
        c.push_str(&format!("BT /F1 10 Tf 72 {} Td ({l}) Tj ET\n", 690 - 12 * i));
    }
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>".to_vec(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let h = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let m = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(h.contains("<h1>Release Notes</h1>") && !h.contains("<pre>"), "{h}");
    assert!(m.lines().any(|l| l.starts_with("# Release Notes")), "{m}");
}
