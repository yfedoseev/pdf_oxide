//! A ruled table on a two-column prose page is still emitted as a table by
//! `to_markdown` and `to_html`.
//!
//! The converters suppress the *text-only* spatial table fallback when the
//! page reads as two-column prose, so that two short-lined columns are not
//! re-gridded into a table row by row. The gate switched every table off,
//! ruled ones included. As long as the column detectors declined journal
//! pages that carried a full-measure table, nothing showed; once they began
//! recognising such pages (which they should), a seven-column clinical table
//! whose every row was whole in the previous release's `.md` came out as
//! its cells scattered over loose lines — labels in one place, values ten
//! lines on, the `|` grid gone. `extract_text`, which never took the gate,
//! kept every row.
//!
//! A table found from its rules is a table whatever the prose around it does
//! (ISO 32000-1:2008 §14.8.4.3.4 makes the row the reading unit); only the
//! line-less fallback is what a prose page must not feed.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const SIZE: f32 = 9.0;
const LEAD: f32 = 11.0;
const MEASURE: f32 = 230.0;
const LEFT_X: f32 = 60.0;
const RIGHT_X: f32 = 322.0;

fn line(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// Forty lines of body per column, ragged right as unjustified prose is,
/// each line a short sentence that fits the 230 pt measure at 9 pt.
fn column_text(seed: usize) -> Vec<String> {
    let verbs = [
        "measured", "compared", "recorded", "adjusted", "reported", "observed", "pooled",
    ];
    let nouns = [
        "the fasting sample",
        "each cohort",
        "the second visit",
        "both groups",
        "the baseline",
        "the follow-up",
        "the pilot arm",
    ];
    let tails = ["at dawn.", "twice.", "in winter.", "blind.", "on site."];
    (0..40)
        .map(|i| {
            format!(
                "Values were {} in {} {}",
                verbs[(i * 3 + seed) % verbs.len()],
                nouns[(i * 5 + seed * 2) % nouns.len()],
                tails[(i * 7 + seed) % tails.len()]
            )
        })
        .collect()
}

/// A ruled 3x2 table across both columns. Its one column rule stands in the
/// gutter, so no cell straddles the corridor the column detector measures.
fn ruled_table(top: f32) -> String {
    let xs = [LEFT_X, 300.0, RIGHT_X + MEASURE];
    let row = 14.0;
    let rows = 3;
    let mut s = String::new();
    s += "0.5 w\n";
    for x in xs {
        s += &format!("{x:.2} {:.2} m {x:.2} {top:.2} l S\n", top - row * rows as f32);
    }
    for r in 0..=rows {
        let y = top - row * r as f32;
        s += &format!("{:.2} {y:.2} m {:.2} {y:.2} l S\n", xs[0], xs[2]);
    }
    let cell = |x: f32, y: f32, t: &str| {
        format!("BT /F1 8 Tf 1 0 0 1 {:.2} {:.2} Tm ({t}) Tj ET\n", x + 4.0, y + 4.0)
    };
    let data = [
        [
            "Marker, all subjects, fasting sample at the second visit",
            "Cohort A versus cohort B, mean and standard deviation",
        ],
        [
            "Total cholesterol (mg/dl), fasting, all four groups pooled",
            "175.18 +/- 45.78 versus 174.06 +/- 51.09 and 171.78 +/- 49.75",
        ],
        [
            "Serum creatinine (mg/dl), fasting, all four groups pooled",
            "1.05 +/- 0.49 versus 0.99 +/- 0.32 and 0.98 +/- 0.36",
        ],
    ];
    for (r, cells) in data.iter().enumerate() {
        let y = top - row * (r as f32 + 1.0);
        for (c, t) in cells.iter().enumerate() {
            s += &cell(xs[c], y, t);
        }
    }
    s
}

fn two_column_page_with_a_ruled_table() -> Vec<u8> {
    let mut content = String::new();
    let top = 740.0;
    for (i, t) in column_text(0).iter().enumerate() {
        content += &line(LEFT_X, top - i as f32 * LEAD, t);
    }
    for (i, t) in column_text(3).iter().enumerate() {
        content += &line(RIGHT_X, top - i as f32 * LEAD, t);
    }
    // The table sits below both columns (740 - 40*11 = 300), full measure.
    content += &ruled_table(260.0);
    build_page(&content)
}

fn a_row_is_whole(surface: &str, cells: [&str; 4]) -> bool {
    surface.lines().any(|l| cells.iter().all(|c| l.contains(c)))
}

#[test]
fn test_markdown_keeps_the_ruled_table_beside_two_column_prose() {
    let doc = PdfDocument::from_bytes(two_column_page_with_a_ruled_table()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let row = [
        "Total cholesterol (mg/dl)",
        "175.18 +/- 45.78",
        "174.06 +/- 51.09",
        "171.78 +/- 49.75",
    ];
    assert!(
        a_row_is_whole(&md, row) && md.contains("|---"),
        "the ruled table's row is one markdown table row on a two-column page:\n{md}"
    );
}

#[test]
fn test_html_keeps_the_ruled_table_beside_two_column_prose() {
    let doc = PdfDocument::from_bytes(two_column_page_with_a_ruled_table()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("<table") && html.contains("174.06"),
        "the ruled table is a <table> on a two-column page:\n{html}"
    );
}

#[test]
fn test_premise_the_page_is_read_as_two_column_prose() {
    // The gate this pins is only reached when the page reads as two-column
    // prose: the columns must come out column-major in markdown.
    let doc = PdfDocument::from_bytes(two_column_page_with_a_ruled_table()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let left: Vec<String> = column_text(0);
    let at = |s: &str| {
        md.find(s)
            .unwrap_or_else(|| panic!("{s:?} missing from:\n{md}"))
    };
    assert!(
        at(&left[39]) < at(&column_text(3)[0]),
        "the whole left column precedes the right column:\n{md}"
    );
}

/// Minimal single-content-stream page writer.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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
