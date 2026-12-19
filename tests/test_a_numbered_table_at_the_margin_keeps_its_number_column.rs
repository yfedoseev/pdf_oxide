//! A ruled table at the left margin whose first column numbers its rows keeps
//! that column with its rows in Markdown and HTML. The converters take a
//! margin stamp and a watermark off the page before they look for its
//! columns; a column of row numbers inside a table is neither, and is read
//! with the table (guard).

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 14 Tf 72 740 Td (Parts used in the harbour crane) Tj ET\n\
         BT /F1 10 Tf 72 716 Td (Each part is listed with its number, its name and the place where it is kept.) Tj ET\n\
         0.5 w 30 690 m 560 690 l S\n\
         0.5 w 30 672 m 560 672 l S\n\
         0.5 w 30 654 m 560 654 l S\n\
         0.5 w 30 636 m 560 636 l S\n\
         0.5 w 30 618 m 560 618 l S\n\
         0.5 w 30 600 m 560 600 l S\n\
         0.5 w 30 582 m 560 582 l S\n\
         0.5 w 30 564 m 560 564 l S\n\
         0.5 w 30 546 m 560 546 l S\n\
         0.5 w 30 690 m 30 546 l S\n\
         0.5 w 60 690 m 60 546 l S\n\
         0.5 w 260 690 m 260 546 l S\n\
         0.5 w 420 690 m 420 546 l S\n\
         0.5 w 560 690 m 560 546 l S\n\
         BT /F1 10 Tf 36 677 Td (1) Tj ET\n\
         BT /F1 10 Tf 66 677 Td (Main hoist rope) Tj ET\n\
         BT /F1 10 Tf 266 677 Td (North shed) Tj ET\n\
         BT /F1 10 Tf 426 677 Td (3 kg) Tj ET\n\
         BT /F1 10 Tf 36 659 Td (2) Tj ET\n\
         BT /F1 10 Tf 66 659 Td (Slewing ring) Tj ET\n\
         BT /F1 10 Tf 266 659 Td (Dock store) Tj ET\n\
         BT /F1 10 Tf 426 659 Td (6 kg) Tj ET\n\
         BT /F1 10 Tf 36 641 Td (3) Tj ET\n\
         BT /F1 10 Tf 66 641 Td (Boom pivot pin) Tj ET\n\
         BT /F1 10 Tf 266 641 Td (Pier office) Tj ET\n\
         BT /F1 10 Tf 426 641 Td (9 kg) Tj ET\n\
         BT /F1 10 Tf 36 623 Td (4) Tj ET\n\
         BT /F1 10 Tf 66 623 Td (Counterweight block) Tj ET\n\
         BT /F1 10 Tf 266 623 Td (Yard bay two) Tj ET\n\
         BT /F1 10 Tf 426 623 Td (12 kg) Tj ET\n\
         BT /F1 10 Tf 36 605 Td (5) Tj ET\n\
         BT /F1 10 Tf 66 605 Td (Brake drum) Tj ET\n\
         BT /F1 10 Tf 266 605 Td (North shed) Tj ET\n\
         BT /F1 10 Tf 426 605 Td (15 kg) Tj ET\n\
         BT /F1 10 Tf 36 587 Td (6) Tj ET\n\
         BT /F1 10 Tf 66 587 Td (Hook block) Tj ET\n\
         BT /F1 10 Tf 266 587 Td (Dock store) Tj ET\n\
         BT /F1 10 Tf 426 587 Td (18 kg) Tj ET\n\
         BT /F1 10 Tf 36 569 Td (7) Tj ET\n\
         BT /F1 10 Tf 66 569 Td (Trolley wheel) Tj ET\n\
         BT /F1 10 Tf 266 569 Td (Pier office) Tj ET\n\
         BT /F1 10 Tf 426 569 Td (21 kg) Tj ET\n\
         BT /F1 10 Tf 36 551 Td (8) Tj ET\n\
         BT /F1 10 Tf 66 551 Td (Cab window) Tj ET\n\
         BT /F1 10 Tf 266 551 Td (Yard bay two) Tj ET\n\
         BT /F1 10 Tf 426 551 Td (24 kg) Tj ET\n\
         BT /F1 10 Tf 72 500 Td (The list is checked by the harbour master at the start of every month.) Tj ET\n",
    )
}

#[test]
fn test_a_numbered_table_at_the_margin_keeps_its_number_column() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("| 6 | Hook block |"), "the row number left its row: {md}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let six = html.find(">6<").expect("row number lost");
    let hook = html.find("Hook block").expect("row lost");
    assert!(
        six < hook && !html[six..hook].contains("</tr>"),
        "the row number left its row: {html}"
    );
}
