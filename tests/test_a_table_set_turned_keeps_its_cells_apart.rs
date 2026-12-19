//! A small table set turned a quarter on a page of upright text, its cells
//! on its turned rows a few points apart, keeps its cells apart: the cells of
//! one turned row are not one line's pieces to be joined. Cells that start at
//! the same places along three rows or more are a table's columns.

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 12 Tf 72 740 Td (Tide table for the three harbour piers, set across the page below.) Tj ET\n\
         BT /F1 10 Tf 72 716 Td (Each row gives a pier, its berth and the depth of water at low tide.) Tj ET\n\
         BT /F1 10 Tf 72 300 Td (The table is turned so that it fits the width of the page.) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 300 400 Tm (Pier) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 300 431 Tm (Berth) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 300 462 Tm (Depth) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 312 400 Tm (North) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 312 431 Tm (East) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 312 462 Tm (Seven) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 324 400 Tm (South) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 324 431 Tm (West) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 324 462 Tm (Five) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 336 400 Tm (River) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 336 431 Tm (Inner) Tj ET\n\
         BT /F1 9 Tf 0 1 -1 0 336 462 Tm (Four) Tj ET\n",
    )
}

#[test]
fn test_a_table_set_turned_keeps_its_cells_apart() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(
        text.contains("Berth East West Inner"),
        "a turned table's cells were joined: {text}"
    );
    assert!(
        text.contains("Pier North South River"),
        "a turned table's cells were joined: {text}"
    );
}
