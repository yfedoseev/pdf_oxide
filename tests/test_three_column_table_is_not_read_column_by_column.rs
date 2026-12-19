//! A three-column *table* reads across its rows; a three-column *newspaper*
//! reads down its columns. The difference is measurable, and this file is the
//! counter-example that keeps the multi-column reorder honest.
//!
//! ISO 32000-1:2008 leaves reading order for an untagged page unspecified —
//! §14.8.2.3.1 (`docs/spec/pdf.md`:37219) puts page content order on "the
//! conforming writer", not the reader — so both answers come from geometry. Getting one right at the
//! cost of the other is not progress: a table read column-major turns
//! `Widget 12 red / Gadget 7 blue` into `Widget Gadget / 12 7 / red blue`,
//! which is worse than the row-major reading of a newspaper it would fix.
//!
//! **The discriminator is text density, not block count.** an earlier report relaxed the
//! multi-region gate's dominance test from a *pair* of side-by-side blocks to
//! the side-by-side *family*, because a newspaper's seven substantial blocks
//! hold 84% of its spans while no pair holds a third. The guard that keeps a
//! grid out is the per-block bar that was left untouched — `char_density >=
//! 12.0`, characters per line within a block. A prose column runs 40 to 60 of
//! them. A table column of short cells runs 4 to 8, because short cells are
//! what make it a table.
//!
//! So this file asserts the case the relaxed rule could have broken, and the
//! newspaper case lives in
//! `tests/test_three_column_page_reads_column_by_column.rs`. Neither is
//! meaningful without the other.

use pdf_oxide::document::PdfDocument;

/// A page laid out as a three-column table: many rows of short cells, aligned
/// in columns, exactly the shape that must NOT be read column-major.
fn three_column_table() -> Vec<u8> {
    let mut content = String::new();
    content.push_str("BT /F1 9 Tf 40 720 Td (Item) Tj ET\n");
    content.push_str("BT /F1 9 Tf 230 720 Td (Count) Tj ET\n");
    content.push_str("BT /F1 9 Tf 420 720 Td (Colour) Tj ET\n");
    // Twenty rows of short values — the cells are what make the columns
    // text-sparse, which is what tells a table from a column of prose.
    for row in 0..20 {
        let y = 700 - row * 12;
        content.push_str(&format!("BT /F1 9 Tf 40 {y} Td (Item{row:02}) Tj ET\n"));
        content.push_str(&format!("BT /F1 9 Tf 230 {y} Td ({}) Tj ET\n", row * 3 + 1));
        content.push_str(&format!(
            "BT /F1 9 Tf 420 {y} Td ({}) Tj ET\n",
            ["red", "blue", "green"][row % 3]
        ));
    }
    build(content.into_bytes())
}

fn build(content: Vec<u8>) -> Vec<u8> {
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 760] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(&content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_table_row_stays_on_one_line() {
    let doc = PdfDocument::from_bytes(three_column_table()).expect("open fixture");
    let text = squash(&doc.extract_text(0).expect("extract_text"));

    // Row 5 is `Item05  16  green` — count `5 * 3 + 1`, colour index `5 % 3`.
    // Read row-major those three stay together; read column-major every `Item`
    // would precede every count and the row would be unrecoverable.
    //
    // (The first version of this test asserted `blue` here and `green` on the
    // next row, having computed the fixture's own values wrongly. It failed
    // identically before and after the change under test, which is what said
    // the fixture was at fault rather than the code — the same trap as the
    // 14-line fixture in `test_three_column_page_reads_column_by_column`.)
    assert!(
        text.contains("Item05 16 green"),
        "a table row must be read across, keeping its cells together — got:\n{text}"
    );
    assert!(text.contains("Item06 19 red"), "and so must the next row — got:\n{text}");
}

#[test]
fn test_first_column_is_not_emitted_before_the_second_begins() {
    // The direct statement of the failure mode: column-major reading of a
    // table puts every `Item` before every count. This is what a dominance
    // rule measured over the side-by-side family would cause if the per-block
    // density bar were ever dropped along with it.
    let doc = PdfDocument::from_bytes(three_column_table()).expect("open fixture");
    let text = squash(&doc.extract_text(0).expect("extract_text"));
    let last_item = text.find("Item19").expect("last row's first cell present");
    let first_count = text.find(" 1 ").expect("first row's count present");
    assert!(
        first_count < last_item,
        "the first row's count must appear before the last row's label; if the whole \
         first column is emitted first, the table is destroyed — got:\n{text}"
    );
}

#[test]
fn test_every_cell_survives() {
    // Conservation, so neither assertion above can be satisfied by a reading
    // that simply lost a column.
    let doc = PdfDocument::from_bytes(three_column_table()).expect("open fixture");
    let text = doc.extract_text(0).expect("extract_text");
    for row in 0..20 {
        let item = format!("Item{row:02}");
        assert!(text.contains(&item), "{item} was lost from the table.\n{text}");
    }
    for header in ["Item", "Count", "Colour"] {
        assert!(text.contains(header), "the {header} header was lost.\n{text}");
    }
}
