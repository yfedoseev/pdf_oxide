//! A property chart sets one column per product grade: the grade names head
//! the columns a little over a word space apart, some broken over two lines,
//! and the rows of values sit on alternating shaded bands, some rows holding
//! values for the last grades only. Markdown keeps one column per grade:
//! each name whole in its own header cell, each value under its grade, the
//! empty cells kept, and the note under the chart outside the table.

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

const NAMES: [&str; 10] = [
    "SP 4483 A 42 P",
    "SP 4488 A 45 PU",
    "4493 A 46 P",
    "4493 A 43 P",
    "4403 A 43",
    "4408 A 46 U",
    "4408 A 43 W",
    "4413 A 43",
    "4418 A 43 W",
    "4418 A 43",
];

fn rows() -> Vec<Vec<&'static str>> {
    vec![
        vec!["83", "87", "93", "96", "04", "07", "08", "13", "16", "10"],
        vec!["", "", "", "", "", "", "", "", "", "69"],
        vec![
            "4.31", "4.31", "4.39", "4.30", "4.31", "4.32", "4.47", "4.44", "4.49", "4.45",
        ],
        vec!["55", "55", "50", "59", "63", "74", "73", "78", "73", "78"],
        vec![
            "4333", "133", "183", "283", "183", "033", "033", "983", "033", "933",
        ],
        vec![
            "3.9", "", "4.3", "4.3", "4.8", "4.8", "5", "5", "5.8", "5.8",
        ],
        vec!["", "", "", "", "", "", "483", "533", "593", "893"],
        vec!["63", "63", "73", "73", "78", "73", "73", "88", "83", "03"],
        vec!["71", "", "58", "58", "53", "53", "53", "58", "53", "58"],
        vec!["", "", "", "", "53", "", "51", "63", "63", "65"],
    ]
}

fn page() -> Vec<u8> {
    let xs: Vec<f32> = (0..10).map(|i| 36.0 + 46.6 * i as f32).collect();
    let top = 640.0;
    let mut ops = format!("0.5 w 36 {0} m 500 {0} l S\n", top - 16.0);
    let mut runs: Vec<Run> = vec![("F2", 16.0, 36.0, 720.0, "Product range of the grades".into())];
    for (x, name) in xs.iter().zip(NAMES) {
        // The first two names are set over two lines, bottom-aligned with the rest.
        match name
            .strip_suffix(" 42 P")
            .map(|h| (h, "42 P"))
            .or_else(|| name.strip_suffix(" 45 PU").map(|h| (h, "45 PU")))
        {
            Some((head, tail)) => {
                runs.push(("F2", 7.0, *x, top + 9.0, head.into()));
                runs.push(("F2", 7.0, *x, top, tail.into()));
            },
            None => runs.push(("F2", 7.0, *x, top, name.into())),
        }
    }
    for (i, values) in rows().iter().enumerate() {
        let y = top - 28.0 - 11.0 * i as f32;
        if i % 2 == 0 {
            ops.push_str(&format!("0.9 g 36 {} 464 11 re f 0 g\n", y - 3.0));
        }
        for (x, v) in xs.iter().zip(values) {
            if !v.is_empty() {
                runs.push(("F1", 7.0, *x, y, (*v).into()));
            }
        }
    }
    runs.push((
        "F1",
        8.0,
        36.0,
        top - 168.0,
        "For more detailed information, please refer to the product information.".into(),
    ));
    pdf(&runs, &ops)
}

/// The header rows of the chart's Markdown table — those above the first
/// row of values — read down each column: a name broken over two lines is
/// one column's two header cells.
fn header_names(md: &str) -> Vec<String> {
    let table = md_rows(md);
    let first_values = table
        .iter()
        .position(|r| r.first().is_some_and(|c| c == rows()[0][0]))
        .unwrap_or_else(|| panic!("a row of values: {md}"));
    let width = table[first_values].len();
    (0..width)
        .map(|c| {
            table[..first_values]
                .iter()
                .filter_map(|r| r.get(c))
                .filter(|t| !t.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

#[test]
fn test_each_grade_name_heads_a_column_of_its_own() {
    let (_, md, _) = surfaces(page());
    assert_eq!(
        header_names(&md),
        NAMES.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
        "{md}"
    );
}

#[test]
fn test_each_value_stands_under_its_grade_with_empty_cells_kept() {
    let (_, md, _) = surfaces(page());
    let names = header_names(&md);
    let table = md_rows(&md);
    let col = |name: &str| {
        names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{name}: {md}"))
    };
    for values in rows() {
        let row = table
            .iter()
            .find(|r| {
                values
                    .iter()
                    .zip(NAMES)
                    .filter(|(v, _)| !v.is_empty())
                    .all(|(v, n)| r.get(col(n)) == Some(&v.to_string()))
            })
            .unwrap_or_else(|| panic!("a row holding {values:?} under their grades: {md}"));
        for (v, n) in values.iter().zip(NAMES) {
            if v.is_empty() {
                assert_eq!(row[col(n)], "", "{n} is empty in {values:?}: {md}");
            }
        }
    }
}

#[test]
fn test_the_note_under_a_property_chart_is_no_row_of_it() {
    let (_, md, _) = surfaces(page());
    assert!(
        !md_rows(&md)
            .iter()
            .flatten()
            .any(|c| c.contains("detailed")),
        "{md}"
    );
    assert!(
        md.contains("For more detailed information, please refer to the product information."),
        "{md}"
    );
}
