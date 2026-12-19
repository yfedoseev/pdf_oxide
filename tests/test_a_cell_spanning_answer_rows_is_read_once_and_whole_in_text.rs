//! A ruled survey table whose question cell spans the three answer rows
//! beside it — the row rules between the answers are drawn across the answer
//! columns only — is read in text with the question's lines together and
//! once: no answer row comes between two of its lines, and no line of it is
//! repeated. The question's lines stand at heights of their own, between the
//! answers' rows, so dealing them to rows by position interleaves them.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A run of text: font (`F1` regular, `F2` bold), size, x, y, text.
type Run = (&'static str, f32, f32, f32, String);

fn pdf(runs: &[Run], ops: &str) -> Vec<u8> {
    let mut c = ops.to_string();
    for (font, size, x, y, text) in runs {
        c.push_str(&format!("BT /{font} {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn surfaces(bytes: Vec<u8>) -> (String, String, String) {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let opts = ConversionOptions::default();
    (
        doc.extract_text(0).expect("text"),
        doc.to_markdown(0, &opts).expect("markdown"),
        doc.to_html(0, &opts).expect("html"),
    )
}

/// The cells of each Markdown table row, trimmed; the separator row left out.
fn md_rows(md: &str) -> Vec<Vec<String>> {
    md.lines()
        .filter(|l| l.starts_with('|') && !l.contains("---"))
        .map(|l| {
            l.trim()
                .trim_matches('|')
                .split('|')
                .map(|c| c.trim().replace("**", ""))
                .collect()
        })
        .collect()
}

const QUESTION: [&str; 5] = [
    "What are the",
    "main obstacles",
    "that limit your",
    "daily practice",
    "after classes?",
];

fn page() -> Vec<u8> {
    let mut ops = String::from("0.5 w\n");
    for (y, x0) in [
        (680, 60),
        (650, 60),
        (620, 230),
        (590, 230),
        (545, 60),
        (520, 60),
    ] {
        ops.push_str(&format!("{x0} {y} m 550 {y} l S\n"));
    }
    for x in [60, 230, 330, 420, 550] {
        ops.push_str(&format!("{x} 520 m {x} 680 l S\n"));
    }
    ops.push_str("130 545 m 130 680 l S\n");
    let mut runs: Vec<Run> = vec![
        (
            "F1",
            11.0,
            60.0,
            700.0,
            "Table 1: Responses of the group to the main factors named in the survey.".into(),
        ),
        ("F1", 11.0, 85.0, 662.0, "No.".into()),
        ("F1", 11.0, 150.0, 662.0, "Questions".into()),
        ("F1", 11.0, 255.0, 662.0, "Variables".into()),
        ("F1", 11.0, 345.0, 668.0, "Number of".into()),
        ("F1", 11.0, 350.0, 656.0, "responses".into()),
        ("F1", 11.0, 455.0, 662.0, "Share".into()),
        ("F1", 11.0, 92.0, 597.0, "1".into()),
    ];
    for (k, line) in QUESTION.iter().enumerate() {
        runs.push(("F1", 11.0, 136.0, 625.0 - 14.0 * k as f32, (*line).into()));
    }
    for (x, y, t) in [
        (238.0, 632.0, "Lack of partner"),
        (370.0, 632.0, "11"),
        (460.0, 632.0, "36.66 %"),
        (238.0, 602.0, "Lack of time"),
        (372.0, 602.0, "8"),
        (460.0, 602.0, "26.66 %"),
        (255.0, 578.0, "Lack of"),
        (240.0, 566.0, "a quiet place"),
        (250.0, 554.0, "to study"),
        (370.0, 566.0, "11"),
        (460.0, 566.0, "36.66 %"),
        (70.0, 530.0, "Total"),
        (370.0, 530.0, "30"),
        (465.0, 530.0, "100%"),
        (
            60.0,
            495.0,
            "The answers show that the lack of a partner and of a quiet place to study were",
        ),
        (60.0, 481.0, "the hardest part of the work the students did at home."),
    ] {
        runs.push(("F1", 11.0, x, y, t.into()));
    }
    pdf(&runs, &ops)
}

#[test]
fn test_a_question_spanning_answer_rows_is_read_together_and_once_in_text() {
    let (text, _, _) = surfaces(page());
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let at: Vec<usize> = QUESTION
        .iter()
        .map(|q| {
            let hits: Vec<usize> = (0..lines.len()).filter(|&i| lines[i].contains(q)).collect();
            assert_eq!(hits.len(), 1, "{q:?} is read once: {text}");
            hits[0]
        })
        .collect();
    assert!(at.windows(2).all(|w| w[1] > w[0]), "the question's lines in order: {text}");
    for answer in ["Lack of partner", "Lack of time", "a quiet place"] {
        let i = lines
            .iter()
            .position(|l| l.contains(answer))
            .unwrap_or_else(|| panic!("{answer}: {text}"));
        assert!(
            i < at[0] || i > at[4],
            "{answer} does not come between the question's lines: {text}"
        );
    }
}

#[test]
fn test_a_question_spanning_answer_rows_is_one_cell_in_markdown() {
    let (_, md, _) = surfaces(page());
    let cells: Vec<String> = md_rows(&md).into_iter().flatten().collect();
    let joined = QUESTION.join(" ");
    assert_eq!(
        cells.iter().filter(|c| c.contains(&joined)).count(),
        1,
        "the question is one cell, once: {md}"
    );
    assert!(
        !md.lines()
            .any(|l| !l.starts_with('|') && l.contains("main obstacles") && !l.contains("hardest")),
        "{md}"
    );
}
