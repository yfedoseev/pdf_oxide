//! A two-column page whose right column ends early under a full-measure
//! table still reads down each column in `extract_text`.
//!
//! The last page of an appendix: a ruled table with its caption runs the full
//! measure at the top, both columns start beneath it, the left column runs to
//! the foot of the page and the right column stops less than halfway down —
//! the section simply ended there. A wrapped word closes the right column:
//!
//! ```text
//! The split is a set of multiple-choice   | Fig. A.1 and Fig. A.2 provide
//! questions written to probe ...          | additional visualisa-
//! ...                                    | tions comparing our methods.
//! ```
//!
//! With table extraction on — which `extract_text` enables — the table's
//! cells leave the flow before the reading order is decided, and the column
//! detectors then measured the right column as the few lines that remain: a
//! block less than half the left column's height, the shape of a side
//! caption beside a body, which they rightly refuse to cut a page for. The
//! page fell to the row-aware sort and read straight across the gutter, so
//! `visualisa-` was followed by a line of the left column and `tions` came
//! three lines later; `visualisations` could never be rejoined. With table
//! extraction off the same page read column-major, and so did `to_markdown`.
//!
//! The detectors are geometric, and the cells are ink on the page whether or
//! not the flow re-emits them. The order must be decided on the page's
//! geometry (ISO 32000-1:2008 §14.8.2.3 — a multiple-column layout proceeds
//! from column to column), not on what is left after the table pass.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Helvetica advance widths at 1000 units/em for the glyphs used here.
fn advance(c: char) -> f32 {
    match c {
        'a' | 'c' | 'e' | 'g' | 'n' | 'o' | 'p' | 'q' | 's' | 'u' | 'v' | 'x' | 'y' | 'z' => 556.0,
        'b' | 'd' | 'h' | 'k' => 556.0,
        'f' | 'r' | 't' => 278.0,
        'i' | 'j' | 'l' => 222.0,
        'm' => 833.0,
        'w' => 722.0,
        'A' | 'B' | 'E' | 'P' | 'R' | 'S' | 'T' | 'V' | 'Q' => 667.0,
        'C' | 'D' | 'H' | 'N' | 'U' | 'M' | 'O' | 'G' => 722.0,
        'I' | 'F' | 'L' => 556.0,
        '0'..='9' => 556.0,
        '(' | ')' | '-' | '.' | ',' | ' ' | ':' | '/' => 278.0,
        _ => 556.0,
    }
}

fn width_of(s: &str, size: f32) -> f32 {
    s.chars().map(|c| advance(c) / 1000.0 * size).sum()
}

const SIZE: f32 = 10.0;
const LEAD: f32 = 12.0;
const MEASURE: f32 = 220.0;
const LEFT_X: f32 = 70.0;
const RIGHT_X: f32 = 306.0;

/// A justified line set as one show string, the way the left column's
/// producer writes it.
fn line(x: f32, y: f32, text: &str) -> String {
    let spaces = text.matches(' ').count().max(1) as f32;
    let tw = ((MEASURE - width_of(text, SIZE)) / spaces).max(0.0);
    format!("BT /F1 {SIZE} Tf {tw:.3} Tw 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// A justified line set one word per show string with its own `Tm`, the way
/// the right column's producer writes it: the same ink, more runs.
fn word_line(x: f32, y: f32, text: &str) -> String {
    let words: Vec<&str> = text.split(' ').collect();
    let ink: f32 = words.iter().map(|w| width_of(w, SIZE)).sum();
    let gap = (MEASURE - ink) / (words.len() - 1).max(1) as f32;
    let mut s = String::new();
    let mut cx = x;
    for w in &words {
        s += &format!("BT /F1 {SIZE} Tf 1 0 0 1 {cx:.2} {y:.2} Tm ({w}) Tj ET\n");
        cx += width_of(w, SIZE) + gap;
    }
    s
}

const LEFT: &[&str] = &[
    "C Benchmark Details",
    "In Tab. A.3, we score the ranking model on",
    "the held-out split of the benchmark, a set of",
    "multiple-choice questions written to probe two",
    "things: whether a caption names what is shown,",
    "and whether it carries the plot forward. The",
    "split is motivated by the two jobs a caption",
    "does for a listener: (i) letting them picture",
    "the scene, and (ii) letting them follow the",
    "story without seeing it. Each question offers",
    "four candidates and exactly one is correct.",
    "Results. The dense baseline scores highest on",
    "the first job by describing everything in view.",
    "Its captions are, however, several sentences",
    "long and ignore the timing budget, which makes",
    "them unusable for live narration. The ranking",
    "model instead emits one sentence per shot that",
    "fits the available gap while keeping most of",
    "the first-job accuracy, second only to the",
    "dense baseline. Given the timing constraint and",
    "a strong first-job score, the ranking model is",
    "the more practical choice for narration.",
];

const RIGHT: &[&str] = &[
    "D Additional Qualitative Results",
    "Fig. A.1 and Fig. A.2 provide additional visualisa-",
    "tions comparing our and existing methods. The",
    "generated captions are shown beside the",
    "reference for every clip of the evaluation set,",
    "with the timestamps of the source video and the",
    "speaker names resolved from the cast list.",
    "Failure cases are collected in the final figure.",
];

/// The full-measure ruled table above both columns: a caption on the gutter
/// and six numeric columns of cells on both sides of it.
fn table(top: f32) -> String {
    let xs = [
        LEFT_X,
        150.0,
        210.0,
        270.0,
        330.0,
        390.0,
        450.0,
        RIGHT_X + MEASURE,
    ];
    let row = 12.0;
    let rows = 11;
    let mut s = String::new();
    let caption = "Table A.3: Scores of every method on the held-out split, old and new metrics.";
    let cx = (xs[0] + xs[7]) * 0.5 - width_of(caption, 8.0) * 0.5;
    s += &format!(
        "BT /F1 8 Tf 1 0 0 1 {cx:.2} {:.2} Tm ({caption}) Tj ET\n",
        top - row * rows as f32 - 12.0
    );
    s += "0.5 w\n";
    for x in xs {
        s += &format!("{x:.2} {:.2} m {x:.2} {top:.2} l S\n", top - row * rows as f32);
    }
    for r in 0..=rows {
        let y = top - row * r as f32;
        s += &format!("{:.2} {y:.2} m {:.2} {y:.2} l S\n", xs[0], xs[7]);
    }
    let cell = |x: f32, y: f32, t: &str| {
        format!("BT /F1 8 Tf 1 0 0 1 {:.2} {:.2} Tm ({t}) Tj ET\n", x + 4.0, y + 3.0)
    };
    let heads = ["Method", "C", "LLMe", "CC", "Ratio", "CC", "Ratio"];
    for (c, h) in heads.iter().enumerate() {
        s += &cell(xs[c], top - row, h);
    }
    let names = [
        "Dialog only",
        "Baseline-A",
        "Baseline-B",
        "Baseline-C",
        "Dense",
        "Retrieval-1",
        "Retrieval-2",
        "Sequence",
        "Contrastive",
        "Ranking (ours)",
    ];
    for (r, name) in names.iter().enumerate() {
        let y = top - row * (r as f32 + 2.0);
        s += &cell(xs[0], y, name);
        for c in 1..7 {
            let v = format!("{}.{}", 10 + r * 7 + c * 3, (r + c) % 10);
            s += &cell(xs[c], y, &v);
        }
    }
    s
}

fn appendix_page() -> Vec<u8> {
    let mut content = String::new();
    content += &table(760.0);
    let top = 596.0;
    for (i, t) in LEFT.iter().enumerate() {
        content += &line(LEFT_X, top - i as f32 * LEAD, t);
    }
    for (i, t) in RIGHT.iter().enumerate() {
        content += &word_line(RIGHT_X, top - i as f32 * LEAD, t);
    }
    build_page(&content)
}

fn rejoined(text: &str) -> String {
    text.lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .replace("-\n", "")
        .replace('\n', " ")
}

#[test]
fn test_right_column_wrap_is_whole_when_tables_are_extracted() {
    let doc = PdfDocument::from_bytes(appendix_page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let joined = rejoined(&text);
    assert!(
        joined.contains("additional visualisations comparing our and existing methods"),
        "the short right column is read down its own column, not across the gutter \
         into the left column. Got:\n{text}"
    );
    assert!(
        joined.contains("letting them follow the story without seeing it"),
        "the left column reads down as well. Got:\n{text}"
    );
}

#[test]
fn test_premise_the_page_reads_column_major_with_tables_off() {
    // With no table pass there is nothing to remove from the flow, and the
    // detectors see the whole page. If this fails the fixture does not model
    // the defect and the test above proves nothing.
    let doc = PdfDocument::from_bytes(appendix_page()).expect("open");
    let opts = ConversionOptions {
        extract_tables: false,
        ..Default::default()
    };
    let text = doc.extract_text_with_options(0, &opts).expect("text");
    assert!(
        rejoined(&text).contains("additional visualisations comparing our and existing methods"),
        "premise: tables off reads column-major. Got:\n{text}"
    );
}

#[test]
fn test_table_cells_are_still_emitted_once() {
    let doc = PdfDocument::from_bytes(appendix_page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert_eq!(
        text.matches("Baseline-C").count(),
        1,
        "the table renders its cells exactly once:\n{text}"
    );
    assert!(text.contains("Dialog only"), "the table is on the page:\n{text}");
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
