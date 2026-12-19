//! Tables set one above another — two ruled on all four sides, one ruled only
//! under its header and between its rows with two column dividers and no
//! frame, a paragraph, and a ruled table that continues — are found as the
//! tables they are, each with its own cells, on every surface.
//!
//! The rules of the page are one family of horizontal lines, and the partly
//! ruled table's dividers stand between the ends of the ruled tables'
//! neighbouring rules: a table is as tall as the dividers it holds, and the
//! page between two tables is not a table's rows (ISO 32000-1:2008 §14.8.4.3.4
//! makes the row the element that holds its cells).

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// Left edge, baseline, font (1 Helvetica-Bold caption, 2 Times-Bold header,
/// 3 Times-Roman body), size and text.
const TEXTS: &[(f32, f32, u8, f32, &str)] = &[
    (56.8, 760.1, 1, 16.0, "Table 1"),
    (59.5, 736.3, 2, 12.0, "T1 Heading 1"),
    (220.2, 736.3, 2, 12.0, "T1 Heading 2"),
    (380.8, 736.3, 2, 12.0, "T1 Heading 3"),
    (59.5, 716.5, 3, 12.0, "tr1c1"),
    (220.2, 716.5, 3, 12.0, "tr1c2"),
    (380.8, 716.5, 3, 12.0, "tr1c3"),
    (59.5, 696.7, 3, 12.0, "tr2c1"),
    (220.2, 696.7, 3, 12.0, "tr2c2"),
    (380.8, 696.7, 3, 12.0, "tr2c3"),
    (56.8, 665.8, 1, 16.0, "Table 2"),
    (59.5, 642.4, 2, 12.0, "T2 Heading 1"),
    (220.2, 642.4, 2, 12.0, "T2 Heading 2"),
    (380.8, 642.4, 2, 12.0, "T2 Heading 3"),
    (59.5, 622.6, 3, 12.0, "t2r1c1"),
    (220.2, 622.6, 3, 12.0, "t2r1c2"),
    (380.8, 622.6, 3, 12.0, "t2r1c3"),
    (59.5, 602.8, 3, 12.0, "t2r2c1"),
    (220.2, 602.8, 3, 12.0, "t2r2c2"),
    (380.8, 602.8, 3, 12.0, "t2r2c3"),
    (56.8, 572.4, 1, 16.0, "Table 3"),
    (59.5, 548.6, 2, 12.0, "T3 Heading 1"),
    (220.2, 548.6, 2, 12.0, "T3 Heading 2"),
    (380.8, 548.6, 2, 12.0, "T3 Heading 3"),
    (59.5, 528.8, 3, 12.0, "t3r1c1"),
    (220.2, 528.8, 3, 12.0, "t3r1c2"),
    (380.8, 528.8, 3, 12.0, "t3r1c3"),
    (59.5, 509.0, 3, 12.0, "t3r2c1"),
    (220.2, 509.0, 3, 12.0, "t3r2c2"),
    (380.8, 509.0, 3, 12.0, "t3r2c3"),
    (56.8, 478.1, 3, 12.0, "Intervening paragraph, followed by table continuation."),
    (59.5, 447.3, 3, 12.0, "t3r3c1"),
    (220.2, 447.3, 3, 12.0, "t3r3c2"),
    (380.8, 447.3, 3, 12.0, "t3r3c3"),
    (59.5, 427.5, 3, 12.0, "t3r4c1"),
    (220.2, 427.5, 3, 12.0, "t3r4c2"),
    (380.8, 427.5, 3, 12.0, "t3r4c3"),
];

/// Rules as (x1, y1, x2, y2): drawn after the text, as a word processor does.
const RULES: &[(f32, f32, f32, f32)] = &[
    (56.5, 750.4, 538.9, 750.4),
    (56.5, 730.6, 538.9, 730.6),
    (56.5, 710.8, 538.9, 710.8),
    (56.5, 691.0, 538.9, 691.0),
    (56.7, 750.7, 56.7, 690.8),
    (217.3, 750.7, 217.3, 690.8),
    (378.0, 750.7, 378.0, 690.8),
    (538.6, 750.7, 538.6, 690.8),
    (56.7, 636.8, 538.6, 636.8),
    (56.7, 617.0, 538.6, 617.0),
    (217.3, 656.4, 217.3, 597.5),
    (378.0, 656.4, 378.0, 597.5),
    (56.5, 562.7, 538.9, 562.7),
    (56.5, 542.9, 538.9, 542.9),
    (56.5, 523.1, 538.9, 523.1),
    (56.5, 503.3, 538.9, 503.3),
    (56.7, 563.0, 56.7, 503.1),
    (217.3, 563.0, 217.3, 503.1),
    (378.0, 563.0, 378.0, 503.1),
    (538.6, 563.0, 538.6, 503.1),
    (56.5, 461.4, 538.9, 461.4),
    (56.5, 441.6, 538.9, 441.6),
    (56.5, 421.8, 538.9, 421.8),
    (56.7, 461.7, 56.7, 421.6),
    (217.3, 461.7, 217.3, 421.6),
    (378.0, 461.7, 378.0, 421.6),
    (538.6, 461.7, 538.6, 421.6),
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (x, y, font, size, text) in TEXTS {
        content.push_str(&format!("BT {x} {y} Td /F{font} {size} Tf ({text}) Tj ET\n"));
    }
    content.push_str("0 0 0 RG 0.5 w\n");
    for (x1, y1, x2, y2) in RULES {
        content.push_str(&format!("{x1} {y1} m {x2} {y2} l S\n"));
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 9];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off[..8]);
    buf
}

fn cells(table: &pdf_oxide::structure::Table) -> Vec<Vec<&str>> {
    table
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect()
}

#[test]
fn test_a_partly_ruled_table_between_ruled_tables_is_found_with_its_own_cells() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    let found: Vec<Vec<Vec<&str>>> = tables.iter().map(cells).collect();
    let table = |n: usize, rows: &[[&str; 3]]| -> Vec<Vec<String>> {
        let mut out = vec![vec![
            format!("T{n} Heading 1"),
            format!("T{n} Heading 2"),
            format!("T{n} Heading 3"),
        ]];
        for (i, _) in rows.iter().enumerate() {
            out.push((1..=3).map(|c| format!("t{n}r{}c{c}", i + 1)).collect());
        }
        out
    };
    let own = |t: Vec<Vec<String>>| -> Vec<Vec<String>> { t };
    let expected = vec![
        {
            let mut t = table(1, &[["", "", ""], ["", "", ""]]);
            t[1..]
                .iter_mut()
                .enumerate()
                .for_each(|(i, r)| *r = (1..=3).map(|c| format!("tr{}c{c}", i + 1)).collect());
            own(t)
        },
        table(2, &[["", "", ""], ["", "", ""]]),
        table(3, &[["", "", ""], ["", "", ""]]),
        (3..=4)
            .map(|r| (1..=3).map(|c| format!("t3r{r}c{c}")).collect())
            .collect(),
    ];
    let found: Vec<Vec<Vec<String>>> = found
        .iter()
        .map(|t| {
            t.iter()
                .map(|r| r.iter().map(|c| c.to_string()).collect())
                .collect()
        })
        .collect();
    assert_eq!(found, expected);
}

#[test]
fn test_stacked_ruled_and_partly_ruled_tables_are_each_a_table_in_markdown_and_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    assert_eq!(md.matches("|---|---|---|").count(), 4, "{md}");
    assert!(md.contains("| T2 Heading 1 | T2 Heading 2 | T2 Heading 3 |"), "{md}");
    assert!(md.contains("Intervening paragraph, followed by table continuation.\n"), "{md}");
    assert!(!md.contains("| Intervening"), "{md}");
    let html = doc.to_html(0, &opts).unwrap();
    assert_eq!(html.matches("<table").count(), 4, "{html}");
}
