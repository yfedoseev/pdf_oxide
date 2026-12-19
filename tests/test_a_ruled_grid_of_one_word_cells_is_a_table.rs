//! A fully ruled grid whose value cells hold one word each in lower case —
//! `yes` / `no` marks beside the row labels — is a table. Every cell is
//! closed by drawn rules; one-word values are the grid's data, not the pieces
//! of sentences a prose paragraph leaves when it is split into cells.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const XS: [f32; 5] = [72.0, 172.0, 202.0, 232.0, 262.0];
const YS: [f32; 7] = [635.0, 620.0, 605.0, 590.0, 575.0, 560.0, 545.0];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for y in YS {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[4]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", YS[0], YS[6]));
    }
    c.push_str("BT /F1 8 Tf 76 624 Td (Method) Tj ET\n");
    for (i, h) in ["Fast", "Safe", "Open"].iter().enumerate() {
        c.push_str(&format!("BT /F1 8 Tf {} 624 Td ({h}) Tj ET\n", XS[i + 1] + 3.0));
    }
    for k in 0..5 {
        let y = 609.0 - 15.0 * k as f32;
        c.push_str(&format!("BT /F1 8 Tf 76 {y} Td (Method {k}) Tj ET\n"));
        for i in 0..3 {
            let v = if (k + i) % 2 == 0 { "yes" } else { "no" };
            c.push_str(&format!("BT /F1 8 Tf {} {y} Td ({v}) Tj ET\n", XS[i + 1] + 3.0));
        }
    }
    one_page(&c)
}

#[test]
fn test_a_ruled_grid_of_one_word_values_is_one_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table");
    assert_eq!(tables[0].rows.len(), 6);
    let first: Vec<&str> = tables[0].rows[1]
        .cells
        .iter()
        .map(|c| c.text.trim())
        .collect();
    assert_eq!(first, ["Method 0", "yes", "no", "yes"]);
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(md.contains("| Method 0 | yes | no | yes |"), "{md}");
}
