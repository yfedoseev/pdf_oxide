//! A results table with its columns shaded cell by cell: each row's cell of
//! a shaded column is a filled box of its own, and the boxes' edges are the
//! only line between the rows inside a group; the rules run across the
//! table above and below the group only. An unshaded column between two
//! shaded ones holds two figures a row, set on the rows' baselines. Each
//! row keeps its own figures: the unshaded column's figures of the second
//! row are not read into the first. Invented labels and figures.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The groups of rows, each ruled off from the next; rows top first.
const GROUPS: &[&[&str]] = &[
    &["Alpha one", "Alpha two"],
    &["Beta one", "Beta two", "Beta three"],
    &["Gamma one", "Gamma two"],
];
/// The shaded columns: (x, width).
const SHADED: [(f32, f32); 3] = [(228.1, 25.4), (312.4, 25.2), (386.5, 25.0)];
/// Where each column of figures starts: a shaded column, two unshaded
/// figures, and so on.
const FIG_X: [f32; 8] = [233.4, 264.0, 293.2, 317.1, 342.4, 366.7, 392.0, 421.6];
const TOP: f32 = 650.0;
const PITCH: f32 = 9.5;

/// The figure of row `n` (from 1) in column `k`: the column, then the row.
fn figure(k: usize, n: usize) -> String {
    format!("{k}{n}.{k}")
}

/// The rows, top first: (label, bottom of the row's cells).
fn rows() -> Vec<(&'static str, f32, usize, usize)> {
    let mut out = Vec::new();
    let mut y = TOP;
    for (g, group) in GROUPS.iter().enumerate() {
        for (r, label) in group.iter().enumerate() {
            y -= PITCH;
            out.push((*label, y, g, r));
        }
    }
    out
}

fn page() -> Vec<u8> {
    let rows = rows();
    let bottom = TOP - PITCH * rows.len() as f32;
    let mut c = String::from("0.78 0.91 1 rg\n");
    // A box of shading per cell of the shaded columns, and one over the
    // header.
    for (_, y, _, _) in &rows {
        for (x, w) in SHADED {
            c.push_str(&format!("{x} {y:.2} {w} {PITCH} re f\n"));
        }
    }
    for (x, w) in SHADED {
        c.push_str(&format!("{x} {:.2} {w} 38 re f\n", TOP + 0.2));
    }
    // Rules: over the header, between the groups, under the table; down
    // the shaded columns' left sides.
    c.push_str("0 G 0.4 w\n");
    let mut rules = vec![TOP + 40.0, TOP, bottom];
    let mut y = TOP;
    for group in GROUPS {
        y -= PITCH * group.len() as f32;
        rules.push(y);
    }
    for r in rules {
        c.push_str(&format!("73.5 {r:.2} m 538.5 {r:.2} l S\n"));
    }
    for x in [227.9f32, 312.2, 386.3] {
        c.push_str(&format!("{x} {bottom:.2} m {x} {:.2} l S\n", TOP + 40.0));
    }
    c.push_str("0 g BT /F1 7.9 Tf\n");
    c.push_str(&format!("1 0 0 1 131.4 {} Tm (Task) Tj\n", TOP + 15.0));
    for (k, x) in FIG_X.iter().enumerate() {
        c.push_str(&format!("1 0 0 1 {x} {} Tm (M{k}) Tj\n", TOP + 15.0));
    }
    for (n, (label, y, g, r)) in rows.iter().enumerate() {
        let base = y + 2.4;
        if *r == 0 {
            c.push_str(&format!("1 0 0 1 78.3 {:.2} Tm (Group {g}) Tj\n", base - 4.0));
        }
        c.push_str(&format!("1 0 0 1 131.4 {base:.2} Tm ({label}) Tj\n"));
        for (k, x) in FIG_X.iter().enumerate() {
            c.push_str(&format!("1 0 0 1 {x} {base:.2} Tm ({}) Tj\n", figure(k, n + 1)));
        }
    }
    c.push_str("ET\n");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_figures_of_an_unshaded_column_between_shaded_ones_stay_in_their_rows() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let table: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    // Each row is a line of the table holding its own figures in order,
    // and no other row's.
    for (n, (label, _, _, _)) in rows().iter().enumerate() {
        let line = table
            .iter()
            .find(|l| l.contains(label))
            .unwrap_or_else(|| panic!("{label} is a row of the table:\n{md}"));
        let mut at = 0;
        for k in 0..FIG_X.len() {
            let f = figure(k, n + 1);
            let found = line[at..].find(&f);
            assert!(found.is_some(), "{label}'s {f} is in its row, in order:\n{md}");
            at += found.unwrap() + f.len();
        }
        for m in (1..=rows().len()).filter(|&m| m != n + 1) {
            assert!(!line.contains(&figure(1, m)), "{label}'s row holds row {m}'s figure:\n{md}");
        }
    }
    // No figure is read twice.
    for n in 1..=rows().len() {
        let f = figure(1, n);
        assert_eq!(md.matches(&f).count(), 1, "{f} is read once:\n{md}");
    }
}
