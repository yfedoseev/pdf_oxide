//! A region that surrounds a table `extract_tables` finds holds that table
//! for `extract_tables_in_rect`, whichever two opposite corners build the
//! region, and a region elsewhere on the page holds none.
//!
//! The region is in page space, the space of the tables' bounding boxes:
//! origin at the lower left, y increasing upwards (ISO 32000-1:2008 §8.3.2.3).

mod common;

use common::one_page;
use pdf_oxide::geometry::Rect;
use pdf_oxide::PdfDocument;

/// A ruled 3 x 3 table, x from 54 to 522, y from 690 to 750.
fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for y in [750, 730, 710, 690] {
        c.push_str(&format!("54 {y} m 522 {y} l S\n"));
    }
    for x in [54, 210, 366, 522] {
        c.push_str(&format!("{x} 750 m {x} 690 l S\n"));
    }
    for (r, y) in [738, 718, 698].iter().enumerate() {
        for (col, x) in [58, 214, 370].iter().enumerate() {
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td (r{r}c{col}) Tj ET\n"));
        }
    }
    one_page(&c)
}

#[test]
fn test_a_rect_around_a_table_finds_it_in_either_corner_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let all = doc.extract_tables(0).unwrap();
    assert_eq!(all.len(), 1, "extract_tables finds the table");
    let bbox = all[0].bbox.expect("a bounding box");
    for around in [
        Rect::from_points(53.0, 755.0, 539.0, 685.0),
        Rect::from_points(539.0, 685.0, 53.0, 755.0),
        Rect::from_points(53.0, 685.0, 539.0, 755.0),
    ] {
        assert!(around.contains_rect(&bbox), "{around:?} surrounds {bbox:?}");
        let in_rect = doc.extract_tables_in_rect(0, around).unwrap();
        assert_eq!(in_rect.len(), 1, "{around:?}");
    }
}

#[test]
fn test_a_rect_elsewhere_on_the_page_holds_no_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let below = Rect::from_points(53.0, 300.0, 539.0, 200.0);
    assert!(doc.extract_tables_in_rect(0, below).unwrap().is_empty());
}

#[test]
fn test_a_rect_names_its_upper_and_lower_edges_in_page_space() {
    let rect = Rect::from_points(53.0, 755.0, 539.0, 690.0);
    assert!(rect.y_min() < rect.y_max());
    assert_eq!((rect.y_min(), rect.y_max()), (690.0, 755.0));
}
