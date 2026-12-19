//! A table whose group headers each span two columns beneath them, with the
//! row labels at the far left and no rules, is read row by row: each row's
//! label, then its values in order. The group headers are no row of values
//! and the title above the table is no row at all.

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

const LABELS: [&str; 5] = [
    "Alpha sample",
    "Beta sample",
    "Gamma sample",
    "Delta sample",
    "Epsilon sample",
];
const GROUPS: [&str; 3] = ["First group", "Second group", "Third group"];

/// A title, a row of group headers each centred over two columns, a row of
/// column headers, then five rows of a label and two values per group.
fn page(groups: usize) -> Vec<u8> {
    let xs = [200.0, 250.0, 320.0, 370.0, 440.0, 490.0];
    let mut runs: Vec<Run> =
        vec![("F2", 11.0, 72.0, 730.0, "Table 2. Measured values by group".into())];
    runs.push(("F1", 9.0, 72.0, 686.0, "Item".into()));
    for g in 0..groups {
        runs.push(("F1", 9.0, xs[2 * g] + 8.0, 700.0, GROUPS[g].into()));
        runs.push(("F1", 9.0, xs[2 * g], 686.0, "Low".into()));
        runs.push(("F1", 9.0, xs[2 * g + 1], 686.0, "High".into()));
    }
    for (i, label) in LABELS.iter().enumerate() {
        let y = 670.0 - 14.0 * i as f32;
        runs.push(("F1", 9.0, 72.0, y, (*label).into()));
        for (j, x) in xs.iter().take(2 * groups).enumerate() {
            runs.push(("F1", 9.0, *x, y, value(i, j)));
        }
    }
    pdf(&runs, "")
}

fn value(row: usize, col: usize) -> String {
    format!("{}.{col}", (row + 1) * 10 + col)
}

/// Each row's label followed by its values, in order, within one line.
fn reads_rows_across(out: &str, groups: usize) -> Result<(), String> {
    for (i, label) in LABELS.iter().enumerate() {
        let want: Vec<String> = std::iter::once(label.to_string())
            .chain((0..2 * groups).map(|j| value(i, j)))
            .collect();
        let line = out
            .lines()
            .find(|l| l.contains(label))
            .ok_or_else(|| format!("no line holds {label}"))?;
        let mut at = 0;
        for w in &want {
            match line[at..].find(w.as_str()) {
                Some(k) => at += k + w.len(),
                None => return Err(format!("{label}'s line lacks {w} in order: {line:?}")),
            }
        }
    }
    Ok(())
}

#[test]
fn test_text_reads_a_table_under_spanning_headers_row_by_row() {
    for groups in [2, 3] {
        let (text, _, _) = surfaces(page(groups));
        reads_rows_across(&text, groups).unwrap_or_else(|e| panic!("{e}\n{text}"));
    }
}

#[test]
fn test_the_title_over_a_table_with_spanning_headers_is_no_row_of_it() {
    let (_, md, _) = surfaces(page(3));
    reads_rows_across(&md, 3).unwrap_or_else(|e| panic!("{e}\n{md}"));
    let rows = md_rows(&md);
    assert!(
        !rows.iter().flatten().any(|c| c.contains("Measured")),
        "the title is outside the table: {md}"
    );
    assert!(
        md.lines()
            .any(|l| l.contains("Table 2. Measured values by group")),
        "the title is whole: {md}"
    );
}
