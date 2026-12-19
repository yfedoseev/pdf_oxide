//! A results table set with booktabs rules: a top rule, a rule under the
//! header and a bottom rule across the whole table, a full rule between
//! the two groups of its first column, and partial rules between the
//! models of the second group that start at the first column rule. Short
//! vertical rules divide the three label columns on every line, each
//! stopping a little short of the rules above and below, and five figure
//! columns stand to the right of the last one, set apart by white space
//! alone. The page's prose under the table runs in two columns.
//!
//! The figures are cells of their own (the gutters between them hold on
//! every line, as the columns of an unruled table do), the first column's
//! group labels are the table's, and the header row heads it. Invented
//! text and figures.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const X_RULE: (f32, f32) = (100.43, 494.79);
const V_RULES: [f32; 3] = [161.29, 219.79, 284.31];
const FIGURE_X: [f32; 5] = [292.50, 333.41, 378.75, 424.03, 464.87];
const HEAD_X: [f32; 5] = [290.49, 328.39, 372.30, 419.07, 462.86];

fn figure(row: usize, k: usize) -> String {
    format!("0.{}", 1000 + (row * 1237 + k * 2711) % 9000)
}

/// The body lines: (group label, model, kind, baseline) and the rule under
/// each line, if any, as (y, starts at the first column rule).
fn body() -> Vec<(&'static str, &'static str, &'static str, f32, Option<(f32, bool)>)> {
    vec![
        ("Plainform", "Alpha-NC", "Plain", 675.8, None),
        ("", "", "Mixed", 666.3, None),
        ("", "", "All", 656.9, Some((650.26, false))),
        ("Canonform", "Alpha-NC", "Plain", 642.2, None),
        ("", "", "Mixed", 632.7, None),
        ("", "", "All", 623.3, Some((616.76, true))),
        ("", "Beta-NC", "Plain", 608.8, None),
        ("", "", "Mixed", 599.3, None),
        ("", "", "All", 589.9, Some((583.36, true))),
        ("", "Gamma", "Plain", 575.4, None),
        ("", "", "Mixed", 565.9, None),
        ("", "", "All", 556.5, Some((549.86, false))),
    ]
}

/// A line of five figures as its typesetter sets it: one `TJ` array, the
/// figures a kern of two ems and more apart. Each figure is six glyphs of
/// Times-Roman at 7.97 pt, 21.92 pt wide.
fn figures_line(baseline: f32, figure: impl Fn(usize) -> String) -> String {
    let mut arr = format!("({})", figure(0));
    for k in 1..5 {
        let gap = FIGURE_X[k] - FIGURE_X[k - 1] - 21.92;
        arr.push_str(&format!(" {:.0} ({})", -gap / 7.97 * 1000.0, figure(k)));
    }
    format!("BT /F1 7.97 Tf {:.2} {baseline:.2} Td [{arr}] TJ ET\n", FIGURE_X[0])
}

fn page() -> Vec<u8> {
    let run = |font: &str, size: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
    };
    let hrule =
        |y: f32, x0: f32, w: f32| format!("{w} w {x0:.2} {y:.2} m {:.2} {y:.2} l S\n", X_RULE.1);
    // A line's column rules, 9.46 pt tall, standing from 4.57 pt under its
    // baseline: 2 pt and more short of the rules above and below.
    let vrules = |baseline: f32| {
        V_RULES
            .iter()
            .map(|x| {
                format!("0.4 w {x:.2} {:.2} m {x:.2} {:.2} l S\n", baseline - 4.57, baseline + 4.89)
            })
            .collect::<String>()
    };
    let mut c = String::new();
    c.push_str(&run(
        "F1",
        8.97,
        142.13,
        714.3,
        "Table 4. Scores of four invented methods on three kinds of page.",
    ));
    c.push_str(&hrule(698.68, X_RULE.0, 0.8));
    let head = 690.48;
    c.push_str(&run("F2", 7.97, 106.41, head, "Test Data"));
    c.push_str(&run("F2", 7.97, 167.46, head, "Model"));
    c.push_str(&run("F2", 7.97, 225.96, head, "Kind of page"));
    // The figure heads in one text object, each a word and a subscript
    // set smaller and lower.
    c.push_str(&format!("BT /F2 7.97 Tf {:.2} {head:.2} Td", HEAD_X[0]));
    for k in 0..5 {
        if k > 0 {
            c.push_str(&format!(" /F2 7.97 Tf {:.3} 1.373 Td", HEAD_X[k] - HEAD_X[k - 1] - 11.96));
        }
        c.push_str(&format!(
            " [(Sco)] TJ /F2 5.98 Tf 11.96 -1.373 Td [({})] TJ",
            ['A', 'B', 'C', 'D', 'E'][k]
        ));
    }
    c.push_str(" ET\n");
    c.push_str(&vrules(head));
    c.push_str(&hrule(683.86, X_RULE.0, 0.5));
    for (r, (group, model, kind, y, rule)) in body().into_iter().enumerate() {
        if !group.is_empty() {
            c.push_str(&run("F1", 7.97, 106.41, y, group));
        }
        if !model.is_empty() {
            c.push_str(&run("F1", 7.97, 167.46, y, model));
        }
        c.push_str(&run("F1", 7.97, 225.96, y, kind));
        c.push_str(&figures_line(y, |k| figure(r, k)));
        c.push_str(&vrules(y));
        if let Some((ry, partial)) = rule {
            let (x0, w) = if partial {
                (161.48, 0.3)
            } else {
                (X_RULE.0, 0.5)
            };
            c.push_str(&hrule(ry, x0, w));
        }
    }
    // Two columns of running text under the table.
    for k in 0..14 {
        let y = 520.0 - 11.96 * k as f32;
        c.push_str(&run(
            "F1",
            9.96,
            49.78,
            y,
            &format!("left column prose line {k} of running text sits here"),
        ));
        c.push_str(&run(
            "F1",
            9.96,
            308.86,
            y,
            &format!("right column prose line {k} of running text sits here"),
        ));
    }
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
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
fn test_figures_set_apart_by_space_in_a_ruled_column_are_their_own_cells() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let table: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    for r in [0, 4, 11] {
        let (a, b) = (figure(r, 0), figure(r, 1));
        assert!(!md.contains(&format!("{a} {b}")), "two figures in one cell: {md}");
        assert!(
            table.iter().any(|l| l.contains(&format!("| {a} | {b} |"))),
            "each figure its own cell: {md}"
        );
    }
    let first = table.first().copied().unwrap_or_default();
    assert!(
        first.contains("Test Data") && first.contains("ScoA") && first.contains("ScoE"),
        "the header row heads the table: {md}"
    );
    for group in ["Plainform", "Canonform"] {
        assert!(table.iter().any(|l| l.contains(group)), "{group} is the table's: {md}");
    }
}
