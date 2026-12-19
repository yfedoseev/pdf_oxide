//! A box ruled on every side holding two labelled cells, under a heading
//! set in the gap below a four-column ruled grid of signature lines, is a
//! table of its own: one row of two cells. It is neither dropped for having
//! fewer cells than a larger grid nor padded onto the grid above it.
//! (ISO 32000-1:2008 §14.8.4.3.4: a table is rows of cells; a closed box
//! with a drawn divider is a row of two.)

use pdf_oxide::document::PdfDocument;

const TOP: f32 = 842.0;

/// A stroked rectangle given from the top of the page.
fn rect(c: &mut String, x0: f32, y0: f32, x1: f32, y1: f32, w: f32) {
    c.push_str(&format!("{w} w {x0} {} {} {} re S\n", TOP - y1, x1 - x0, y1 - y0));
}

fn text(c: &mut String, x: f32, y: f32, t: &str) {
    c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 {x} {} Tm ({t}) Tj ET\n", TOP - y - 7.0));
}

fn page() -> Vec<u8> {
    let mut c = String::from("0 G\n");
    let cols = [36.0, 234.0, 306.0, 504.0, 576.0];
    for (y0, y1) in [(420.0, 444.0), (444.0, 468.0)] {
        for w in cols.windows(2) {
            rect(&mut c, w[0], y0, w[1], y1, 0.48);
        }
        for (k, w) in cols.windows(2).enumerate() {
            text(&mut c, w[0] + 3.0, y0 + 1.0, if k % 2 == 0 { "QUILLMARK" } else { "DATED" });
        }
    }
    text(
        &mut c,
        133.0,
        472.0,
        "PART 2 (TO BE FILLED IN BY THE HOLDER OR THE LEDGER HOUSE)",
    );
    rect(&mut c, 35.6, 491.4, 576.6, 540.4, 0.96);
    rect(&mut c, 35.9, 491.7, 306.3, 540.2, 0.48);
    rect(&mut c, 305.9, 491.7, 576.3, 540.2, 0.48);
    text(&mut c, 39.7, 492.5, "VELLUM OFFICE NAME");
    text(&mut c, 309.7, 492.5, "VELLUM OFFICE SEAT");
    pdf(c.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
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
fn test_a_box_of_two_labelled_cells_under_a_grid_is_its_own_row_of_two() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows = |t: &pdf_oxide::structure::table_extractor::Table| -> Vec<Vec<String>> {
        t.rows
            .iter()
            .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
            .collect()
    };
    let boxed = tables
        .iter()
        .find(|t| rows(t).iter().flatten().any(|c| c == "VELLUM OFFICE NAME"))
        .unwrap_or_else(|| panic!("a table holds the box: {tables:?}"));
    assert_eq!(
        rows(boxed),
        vec![vec![
            "VELLUM OFFICE NAME".to_string(),
            "VELLUM OFFICE SEAT".to_string()
        ]],
        "{tables:?}"
    );
    assert!(
        !tables
            .iter()
            .flat_map(rows)
            .flatten()
            .any(|c| c.contains("PART 2")),
        "the heading is no cell: {tables:?}"
    );
}

/// The grid above keeps its four columns, a table apart from the box.
#[test]
fn test_the_grid_above_the_box_stays_a_table_of_four_columns() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let grid = tables
        .iter()
        .find(|t| {
            t.rows
                .iter()
                .any(|r| r.cells.iter().any(|c| c.text.contains("QUILLMARK")))
        })
        .unwrap_or_else(|| panic!("a table holds the grid: {tables:?}"));
    assert_eq!(grid.col_count, 4, "{tables:?}");
    assert!(
        !grid
            .rows
            .iter()
            .any(|r| r.cells.iter().any(|c| c.text.contains("VELLUM"))),
        "{tables:?}"
    );
}
