//! The table API reads a tagged table as the page surfaces do.
//!
//! A tagged table's structure (ISO 32000-1 §14.8.4.3.4) says which cells
//! there are, and a cell's `/ColSpan` attribute (§14.8.5.7, Table 349) how
//! many columns it covers. HTML and Markdown read a tagged table from the
//! structure tree; `extract_tables` ran only the spatial detector and
//! returned its guess at the drawn grid, so a header cell spanning two
//! columns came back as two cells, or as one cell of one column.
//! The page holds a tagged table: a header `TH` with `/ColSpan 2` over three
//! rows of two `TD`s, the grid ruled, with no divider in the header row.
//! Expected: `extract_tables` gives the header row one cell of colspan 2,
//! as `to_html` writes `colspan="2"`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const ROWS: [[&str; 2]; 3] = [["North", "12"], ["South", "34"], ["East", "56"]];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    // The grid: an outer box, row rules, and the column rule below the header.
    c.push_str("72 600 m 272 600 l 272 700 l 72 700 l h S\n");
    for y in [675, 650, 625] {
        c.push_str(&format!("72 {y} m 272 {y} l S\n"));
    }
    c.push_str("172 600 m 172 675 l S\n");
    // The header, MCID 0, centred over both columns.
    c.push_str("/TH << /MCID 0 >> BDC BT /F1 10 Tf 140 683 Td (Region) Tj ET EMC\n");
    for (r, row) in ROWS.iter().enumerate() {
        let y = 658 - 25 * r;
        for (col, text) in row.iter().enumerate() {
            let mcid = 1 + r * 2 + col;
            let x = 76 + 100 * col;
            c.push_str(&format!(
                "/TD << /MCID {mcid} >> BDC BT /F1 10 Tf {x} {y} Td ({text}) Tj ET EMC\n"
            ));
        }
    }
    // Structure: Table > TR(TH colspan 2), TR(TD TD) x 3.
    // Objects: 1 catalog, 2 pages, 3 page, 4 content, 5 font, 6 root,
    // 7 table, 8 parent tree, 9 header row, 10 header cell, 11.. body rows and cells.
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R >>".to_string(),
    ];
    let mut row_refs = vec!["9 0 R".to_string()];
    let mut parent_tree = vec!["10 0 R".to_string()];
    let mut body = Vec::new();
    let mut next = 11;
    for _ in ROWS {
        let row_id = next;
        let cells = [next + 1, next + 2];
        row_refs.push(format!("{row_id} 0 R"));
        body.push(format!(
            "<< /Type /StructElem /S /TR /P 7 0 R /K [{} 0 R {} 0 R] >>",
            cells[0], cells[1]
        ));
        for &cell in &cells {
            let mcid = parent_tree.len();
            parent_tree.push(format!("{cell} 0 R"));
            body.push(format!(
                "<< /Type /StructElem /S /TD /P {row_id} 0 R /Pg 3 0 R /K [{mcid}] >>"
            ));
        }
        next += 3;
    }
    objects.push(format!(
        "<< /Type /StructElem /S /Table /P 6 0 R /K [{}] >>",
        row_refs.join(" ")
    ));
    objects.push(format!("<< /Nums [0 [{}]] >>", parent_tree.join(" ")));
    objects.push("<< /Type /StructElem /S /TR /P 7 0 R /K [10 0 R] >>".to_string());
    objects.push(
        "<< /Type /StructElem /S /TH /P 9 0 R /Pg 3 0 R /K [0] \
         /A << /O /Table /ColSpan 2 >> >>"
            .to_string(),
    );
    objects.extend(body);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_the_tagged_header_cell_spans_two_columns_in_the_table_api() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    assert_eq!(tables.len(), 1, "{tables:?}");
    let header = &tables[0].rows[0];
    assert_eq!(header.cells.len(), 1, "the header row is one cell: {header:?}");
    assert_eq!(header.cells[0].colspan, 2, "{header:?}");
    assert_eq!(tables[0].rows.len(), 4, "a header and three rows: {:?}", tables[0].rows);
}

#[test]
fn test_the_html_and_the_table_api_agree_on_the_tagged_span() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(html.contains("colspan=\"2\""), "html: {html}");
    let tables = doc.extract_tables(0).expect("tables");
    let spans: Vec<u32> = tables[0].rows[0].cells.iter().map(|c| c.colspan).collect();
    assert_eq!(spans, [2], "html and extract_tables disagree on the header's span");
}
