//! A results table set with rules only: a top rule, a rule under
//! the head, a rule between groups and a bottom rule, no vertical rule. A few
//! rows are highlighted, each a run of filled boxes edge to edge, one per
//! column, whose sides give the grid its columns. One group of rows lies
//! between two highlighted rows, with a group label in the stub alone over
//! its first rows and another under a rule drawn across the table in the
//! middle of the group. The rule is a stroked line (ISO 32000-1:2008 §8.5.3)
//! the page set between two of the group's rows, leaving room around it; the
//! lines of the group are rows of the table (§14.8.4.3.4), one model and its
//! ten scores each, not one block.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;
const LEFT: f32 = 72.9;
const RIGHT: f32 = 522.4;
const STUB: f32 = 160.0;

/// The left edge of every column, then the right edge of the last.
fn column_edges() -> Vec<f32> {
    let w = (RIGHT - STUB) / 10.0;
    let mut xs = vec![LEFT];
    xs.extend((0..=10).map(|k| STUB + w * k as f32));
    xs
}

fn scores(k: usize) -> Vec<String> {
    (0..10)
        .map(|c| format!("{}.{}", 20 + (k * 7 + c * 3) % 60, (k + c) % 10))
        .collect()
}

/// The rows of the group between the highlighted rows, by the centre of
/// their line (from the top of the page): label lines, then model rows.
const GROUP: [(f32, &str, bool); 9] = [
    (160.8, "Tuned runs", false),
    (170.9, "Corvel small", true),
    (180.8, "Corvel large", true),
    (194.8, "Plain runs", false),
    (204.9, "Marlow base", true),
    (214.8, "Marlow wide", true),
    (224.8, "Marlow deep", true),
    (234.7, "Tessan base", true),
    (244.6, "Tessan wide", true),
];

fn page() -> Vec<u8> {
    let xs = column_edges();
    let mut c = String::new();
    // Highlighted rows: one filled box per column, edge to edge.
    c.push_str("1 1 0.8 rg\n");
    for (top, bottom) in [(132.0f32, 142.0f32), (142.0, 151.9), (249.7, 259.6)] {
        for w in xs.windows(2) {
            c.push_str(&format!("{} {} {} {} re f\n", w[0], H - bottom, w[1] - w[0], bottom - top));
        }
    }
    // The rules, across the table.
    c.push_str("0 G\n");
    for (y, width) in [
        (71.2f32, 0.8f32),
        (97.9, 0.5),
        (99.7, 0.5),
        (153.5, 0.5),
        (187.5, 0.5),
        (261.4, 0.8),
    ] {
        c.push_str(&format!("{width} w {LEFT} {y} m {RIGHT} {y} l S\n", y = H - y));
    }
    c.push_str("0 g BT /F1 8 Tf\n");
    let line = |c: &mut String, centre: f32, stub: &str, cells: &[String]| {
        let base = H - centre - 2.8;
        c.push_str(&format!("1 0 0 1 {} {base} Tm ({stub}) Tj\n", LEFT + 2.0));
        for (k, t) in cells.iter().enumerate() {
            c.push_str(&format!("1 0 0 1 {} {base} Tm ({t}) Tj\n", xs[k + 1] + 8.0));
        }
    };
    let head: Vec<String> = (1..=10).map(|k| format!("Set{k}")).collect();
    line(&mut c, 88.0, "Model", &head);
    for (k, (centre, name)) in [
        (106.0f32, "Brisk one"),
        (116.0, "Brisk two"),
        (126.0, "Brisk three"),
        (137.0, "Ours small"),
        (147.0, "Ours large"),
    ]
    .iter()
    .enumerate()
    {
        line(&mut c, *centre, name, &scores(k));
    }
    for (k, (centre, name, model)) in GROUP.iter().enumerate() {
        let cells = if *model { scores(10 + k) } else { Vec::new() };
        line(&mut c, *centre, name, &cells);
    }
    line(&mut c, 254.6, "Ours tuned", &scores(30));
    c.push_str("ET");
    pdf(c.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f\r\n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", offsets.len())
            .as_bytes(),
    );
    out
}

#[test]
fn test_a_rules_only_row_group_parted_by_a_rule_keeps_its_rows() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| {
            r.cells
                .iter()
                .map(|c| c.text.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect()
        })
        .collect();
    for (k, (_, name, model)) in GROUP.iter().enumerate() {
        if !model {
            continue;
        }
        let mut want = vec![name.to_string()];
        want.extend(scores(10 + k));
        assert!(rows.contains(&want), "a row reads {want:?}: {rows:?}");
    }
}
