//! A tagged form: its Table element's one row holds a header cell over each
//! column, each cell marking only a blank run the form sets for an entry,
//! while the column labels drawn in the grid's head boxes are tagged as
//! paragraphs outside the table. The table carries none of the page's
//! text, so it does not stand for the grid drawn on the page: the grid is
//! read, its head row holding the labels.

use pdf_oxide::document::PdfDocument;

const H: f32 = 792.0;
/// The grid's column edges and row rules (from the page top).
const XS: [f32; 5] = [100.0, 200.0, 300.0, 400.0, 500.0];
const YS: [f32; 4] = [100.0, 130.0, 145.0, 160.0];
const LABELS: [&str; 4] = [
    "(a) Harbour",
    "(b) Date in",
    "(c) Date out",
    "(d) Days held",
];

fn content(with_text_table: bool) -> String {
    let mut c = String::from("0 G 0.5 w\n");
    for y in YS {
        c.push_str(&format!("{} {} m {} {} l S\n", XS[0], H - y, XS[4], H - y));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", H - YS[0], H - YS[3]));
    }
    c.push_str("0 g BT /F1 8 Tf\n");
    // The labels, tagged as paragraphs: MCIDs 0-3.
    for (k, t) in LABELS.iter().enumerate() {
        c.push_str(&format!(
            "/P << /MCID {k} >> BDC 1 0 0 1 {} {} Tm ({t}) Tj EMC\n",
            XS[k] + 4.0,
            H - 112.0
        ));
    }
    // The table's header cells: blank runs, MCIDs 4-7.
    for k in 0..4 {
        c.push_str(&format!(
            "/TH << /MCID {} >> BDC 1 0 0 1 {} {} Tm (   ) Tj EMC\n",
            4 + k,
            XS[k] + 4.0,
            H - 126.0
        ));
    }
    // A second Table element, below the grid, whose cells hold text:
    // MCIDs 8-9.
    if with_text_table {
        for (k, t) in ["Ember", "Flint"].iter().enumerate() {
            c.push_str(&format!(
                "/TD << /MCID {} >> BDC 1 0 0 1 {} {} Tm ({t}) Tj EMC\n",
                8 + k,
                100.0 + 100.0 * k as f32,
                H - 300.0
            ));
        }
    }
    c.push_str("ET");
    c
}

fn pdf(with_text_table: bool) -> Vec<u8> {
    let content = content(with_text_table);
    let second = if with_text_table { " 18 0 R" } else { "" };
    // 1 catalog, 2 pages, 3 page, 4 content, 5 font, 6 struct root,
    // 7 document, 8 table, 9 row, 10-13 header cells, 14-17 paragraphs.
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".into(),
        "<< /Type /StructTreeRoot /K [7 0 R] >>".into(),
        format!(
            "<< /Type /StructElem /S /Document /P 6 0 R /K [14 0 R 15 0 R 16 0 R 17 0 R 8 0 R{second}] >>"
        ),
        "<< /Type /StructElem /S /Table /P 7 0 R /Pg 3 0 R /K [9 0 R] >>".into(),
        "<< /Type /StructElem /S /TR /P 8 0 R /Pg 3 0 R /K [10 0 R 11 0 R 12 0 R 13 0 R] >>".into(),
    ];
    for k in 0..4 {
        objects.push(format!("<< /Type /StructElem /S /TH /P 9 0 R /Pg 3 0 R /K {} >>", 4 + k));
    }
    for k in 0..4 {
        objects.push(format!("<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K {k} >>"));
    }
    // 18 the second table, 19 its row, 20-21 its cells.
    if with_text_table {
        objects.push("<< /Type /StructElem /S /Table /P 7 0 R /Pg 3 0 R /K [19 0 R] >>".into());
        objects
            .push("<< /Type /StructElem /S /TR /P 18 0 R /Pg 3 0 R /K [20 0 R 21 0 R] >>".into());
        for k in 0..2 {
            objects
                .push(format!("<< /Type /StructElem /S /TD /P 19 0 R /Pg 3 0 R /K {} >>", 8 + k));
        }
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = vec![0usize];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", n + 1).as_bytes());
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
fn test_a_tagged_table_of_blank_cells_leaves_the_drawn_grid_to_be_read() {
    let doc = PdfDocument::from_bytes(pdf(false)).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let cells: Vec<String> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .flat_map(|r| r.cells.iter())
        .map(|c| c.text.trim().to_string())
        .collect();
    for label in LABELS {
        assert!(cells.iter().any(|c| c == label), "a cell reads {label:?}: {cells:?}");
    }
}

/// Beside a Table element whose cells hold text, the blank one does not
/// turn the page to its drawn grid: the tables are read from the structure,
/// as before.
#[test]
fn test_a_tagged_table_of_blank_cells_beside_one_with_text_keeps_the_structure() {
    let doc = PdfDocument::from_bytes(pdf(true)).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    let rows: Vec<Vec<String>> = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .map(|r| r.cells.iter().map(|c| c.text.trim().to_string()).collect())
        .collect();
    assert!(
        rows.contains(&vec!["Ember".to_string(), "Flint".to_string()]),
        "the tagged table with text: {rows:?}"
    );
    assert!(
        rows.contains(&vec![String::new(); 4]),
        "the blank Table element is kept beside it: {rows:?}"
    );
}
