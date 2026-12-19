//! Cells tagged out of the order they stand in along a row are kept apart in
//! the text.
//!
//! A tagged report lists each row's cells in its header's order, while the
//! page draws one of them at the far right of the row. Text read in
//! structure order (ISO 32000-1:2008 §14.8.2.3: the structure tree is the
//! reading order) then reads that cell, and next a cell standing far to its
//! left on the same line. The two were written with nothing between them:
//! `Layoff Permanent09/02/2015`.
//! The page: three rows of four tagged cells — a date, a kind, a second
//! date, a place — the kind drawn at the right end of the row.
//! Expected: in the text, the kind and the date after it are two words.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const ROWS: [(&str, &str, &str, &str); 3] = [
    ("06/30/2015", "Layoff Permanent", "09/02/2015", "Riverside"),
    ("07/01/2015", "Closure Permanent", "09/30/2016", "Lakeview"),
    ("07/02/2015", "Layoff Temporary", "08/07/2015", "Hillcrest"),
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    // Each row: date at 30, second date at 100, place at 200, kind at 450 —
    // tagged in the order date, kind, second date, place.
    for (r, (a, kind, b, place)) in ROWS.iter().enumerate() {
        let y = 700 - 14 * r;
        let m = 4 * r;
        content.push_str(&format!(
            "/TD <</MCID {}>> BDC BT /F1 9 Tf 1 0 0 1 30 {y} Tm ({a}) Tj ET EMC\n\
             /TD <</MCID {}>> BDC BT /F1 9 Tf 1 0 0 1 450 {y} Tm ({kind}) Tj ET EMC\n\
             /TD <</MCID {}>> BDC BT /F1 9 Tf 1 0 0 1 100 {y} Tm ({b}) Tj ET EMC\n\
             /TD <</MCID {}>> BDC BT /F1 9 Tf 1 0 0 1 200 {y} Tm ({place}) Tj ET EMC\n",
            m,
            m + 1,
            m + 2,
            m + 3
        ));
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 40];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, "<< /Type /StructTreeRoot /K [10 0 R] >>");
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /StructElem /S /Table /P 9 0 R /Pg 3 0 R /K [11 0 R 12 0 R 13 0 R] >>",
    );
    // Rows 11..13, cells 14..25 in tag order.
    for r in 0..3 {
        let cells: Vec<String> = (0..4).map(|c| format!("{} 0 R", 14 + 4 * r + c)).collect();
        obj(
            &mut buf,
            &mut off,
            11 + r,
            &format!("<< /Type /StructElem /S /TR /P 10 0 R /Pg 3 0 R /K [{}] >>", cells.join(" ")),
        );
        for c in 0..4 {
            obj(
                &mut buf,
                &mut off,
                14 + 4 * r + c,
                &format!(
                    "<< /Type /StructElem /S /TD /P {} 0 R /Pg 3 0 R /K {} >>",
                    11 + r,
                    4 * r + c
                ),
            );
        }
    }
    write_xref(&mut buf, &off[..26]);
    buf
}

#[test]
fn test_cells_tagged_out_of_their_drawn_order_are_kept_apart_in_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    for (_, kind, date, _) in ROWS {
        let last = kind.rsplit(' ').next().expect("a word");
        assert!(!text.contains(&format!("{last}{date}")), "`{kind}` glued to `{date}`: {text}");
        assert!(text.contains(date) && text.contains(kind), "{text}");
    }
}
