//! A ruled table whose header has two levels, group names ruled over the
//! columns they span, and nothing over the row labels: the header is part of
//! the table's grid (ISO 32000-1 §14.8.4.3.4, §14.8.5.7 `ColSpan`), however
//! its open corner is drawn.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /XObject << /I 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length 1 >>\nstream\n@\nendstream"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("a well-formed page")
}

fn text(x: f32, y: f32, s: &str) -> String {
    format!("BT /F1 9 Tf {x} {y} Td ({s}) Tj ET\n")
}

fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> String {
    format!("{x0} {y0} m {x1} {y1} l S\n")
}

fn tables(doc: &PdfDocument) -> Vec<Vec<Vec<String>>> {
    let tables = doc.extract_tables(0).expect("tables");
    tables
        .iter()
        .map(|t| {
            t.rows
                .iter()
                .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
                .collect()
        })
        .collect()
}

const X: [f32; 8] = [60.0, 150.0, 215.0, 280.0, 345.0, 410.0, 475.0, 540.0];

/// Seven columns under a header of two rows, the first two header cells
/// blank; `corner` draws the rules around the blank corner.
fn readings(corner: bool) -> PdfDocument {
    let left = if corner { X[0] } else { X[2] };
    let mut content = "0.5 w\n".to_string();
    content += &line(left, 640.0, X[7], 640.0);
    content += &line(X[2], 624.0, X[7], 624.0);
    for k in 2..=7 {
        let y = 640.0 - 16.0 * k as f32;
        content += &line(X[0], y, X[7], y);
    }
    for (i, x) in X.into_iter().enumerate() {
        let top = match i {
            0 | 1 if !corner => 608.0,
            3 | 5 | 6 => 624.0,
            _ => 640.0,
        };
        content += &line(x, 528.0, x, top);
    }
    content += &text(265.0, 628.0, "North");
    content += &text(430.0, 628.0, "South");
    for (i, name) in ["Low", "High", "Mean", "Low", "High"].iter().enumerate() {
        content += &text(X[i + 2] + 6.0, 612.0, name);
    }
    for row in 0..5 {
        let y = 596.0 - 16.0 * row as f32;
        content += &text(X[0] + 5.0, y, &format!("Site {}", row + 1));
        content += &text(X[1] + 5.0, y, "wet");
        for (i, x) in X[2..7].iter().enumerate() {
            content += &text(x + 5.0, y, &format!("{row}.{i}"));
        }
    }
    page(&content)
}

#[test]
fn test_the_table_is_found_with_its_seven_columns() {
    for corner in [false, true] {
        let found = tables(&readings(corner));
        assert_eq!(found.len(), 1, "corner {corner}: {found:?}");
        let last = found[0].last().expect("a row");
        assert_eq!(last, &["Site 5", "wet", "4.0", "4.1", "4.2", "4.3", "4.4"], "corner {corner}");
        let head: Vec<&String> = found[0].iter().take(2).flatten().collect();
        for name in ["North", "South", "Mean"] {
            assert!(head.iter().any(|c| *c == name), "corner {corner}: {found:?}");
        }
    }
}

/// A table with no outer sides, its dividers drawn a row at a time: the last
/// group's name and the first of its columns' stand at the open side, in no
/// box of the header, and are in the table all the same.
#[test]
fn test_the_group_at_an_open_side_keeps_all_its_names() {
    let mut content = "0.4 w\n".to_string();
    for y in [661.2, 647.3, 623.8, 551.7, 538.0] {
        content += &line(74.7, y, 537.3, y);
    }
    let xs: Vec<f32> = (0..8).map(|i| 151.3 + 48.27 * i as f32).collect();
    for x in [xs[0], xs[4]] {
        content += &line(x, 648.9, x, 658.6);
    }
    for x in [xs[0], xs[2], xs[4], xs[6]] {
        content += &line(x, 635.1, x, 644.8);
    }
    // The dividers of a row stop short of the rules, as under booktabs.
    let rows = [611.6, 601.9, 592.2, 582.5, 572.8, 563.1, 553.4, 539.6];
    for x in &xs {
        for y in rows.iter().chain([&625.4]) {
            content += &line(*x, *y, *x, y + 9.7);
        }
    }
    content += &text(79.6, 651.8, "Sets");
    content += &text(79.6, 633.2, "Method");
    content += &text(230.0, 651.8, "First");
    content += &text(420.0, 651.8, "Second");
    for (i, group) in ["Fixed", "Moving", "Damped", "Driven"].iter().enumerate() {
        let x = xs[2 * i];
        content += &text(x + 34.0, 638.0, group);
        content += &text(x + 6.5, 628.3, "Mean");
        content += &text(x + 54.0, 628.3, "Worst");
    }
    for (row, y) in rows.iter().enumerate() {
        content += &text(79.6, y + 3.0, &format!("Way {row}"));
        for (i, x) in xs.iter().enumerate() {
            content += &text(x + 8.0, y + 3.0, &format!("{row}{i}.5"));
        }
    }
    let doc = page(&content);
    let found = tables(&doc);
    let cells: Vec<&str> = found
        .iter()
        .flatten()
        .flatten()
        .map(String::as_str)
        .collect();
    let count = |word: &str| cells.iter().map(|c| c.matches(word).count()).sum::<usize>();
    assert_eq!((count("Mean"), count("Worst")), (4, 4), "{found:?}");
    let read = doc.extract_text(0).expect("text");
    let at = |word: &str| read.rfind(word).expect("read");
    assert!(at("Mean") < at("Way 0"), "{read}");
}

/// Names over two label columns, in the corner whose rules are left out: each
/// is over its own column.
#[test]
fn test_names_in_an_undrawn_corner_are_over_their_own_columns() {
    let mut content = "0.5 w\n".to_string();
    content += &line(X[2], 640.0, X[7], 640.0);
    for k in 0..6 {
        let y = 608.0 - 16.0 * k as f32;
        content += &line(X[0], y, X[7], y);
    }
    for (i, x) in X.into_iter().enumerate() {
        let top = if matches!(i, 2 | 4 | 7) { 640.0 } else { 608.0 };
        content += &line(x, 528.0, x, top);
    }
    content += &text(X[0] + 5.0, 620.0, "Region");
    content += &text(X[1] + 5.0, 620.0, "Season");
    content += &text(265.0, 620.0, "North");
    content += &text(430.0, 620.0, "South");
    for row in 0..5 {
        let y = 596.0 - 16.0 * row as f32;
        content += &text(X[0] + 5.0, y, &format!("Site {}", row + 1));
        content += &text(X[1] + 5.0, y, "wet");
        for (i, x) in X[2..7].iter().enumerate() {
            content += &text(x + 5.0, y, &format!("{row}.{i}"));
        }
    }
    // A frame around the table changes nothing.
    let (l, r) = (X[0] - 12.0, X[7] + 12.0);
    let framed = content.clone()
        + &line(l, 652.0, r, 652.0)
        + &line(l, 500.0, r, 500.0)
        + &line(l, 500.0, l, 652.0)
        + &line(r, 500.0, r, 652.0);
    for content in [content, framed] {
        let found = tables(&page(&content));
        let head = ["Region", "Season", "North", "South"];
        assert!(found.iter().any(|t| t[0] == head && t.len() == 6), "{found:?}");
    }
}
