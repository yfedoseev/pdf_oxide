//! Runs of ideographs standing in separate columns of one row, tens of points
//! apart on a baseline, are not joined into one string of text: ideographs
//! have no space to carry the gap, so the gap must.
//!
//! Page: a borderless three-column list in one Type0 font at 10 pt, columns at
//! x=121, x=270 and x=404, five rows 16 pt apart, each cell a short phrase.
//! Expected from `extract_text`: no cell is glued to the cell beside it, in
//! row order (the end of one cell and the start of the next never adjoin).
//!
//! ISO 32000-1:2008 §9.4.4 (runs are placed by their own position, and the
//! text between them is whatever the page shows), §9.10 (text extraction
//! reports what is on the page; a gap of many em is a separation in every
//! script).

mod common;

use common::scripts::{type0_page, Placed};
use pdf_oxide::PdfDocument;

const ROWS: [[&str; 3]; 5] = [
    ["表现形式", "可以加快开发", "人员修改"],
    ["设计原则", "降低模块耦合", "统一接口"],
    ["使用场景", "适用于大型项目", "团队协作"],
    ["主要优点", "易于扩展维护", "代码复用"],
    ["注意事项", "避免过度设计", "保持简洁"],
];

fn page() -> Vec<u8> {
    let mut runs = Vec::new();
    for (k, row) in ROWS.iter().enumerate() {
        let y = 700.0 - 16.0 * k as f32;
        for (x, text) in [121.0, 270.0, 404.0].iter().zip(row) {
            runs.push(Placed {
                x: *x,
                y,
                size: 10.0,
                text: (*text).to_string(),
            });
        }
    }
    type0_page(&runs, false)
}

#[test]
fn test_cells_of_ideographs_far_apart_on_a_baseline_are_not_glued_in_the_text() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let text = doc.extract_text(0).unwrap();
    for row in ROWS {
        for pair in row.windows(2) {
            let last = pair[0].chars().last().unwrap();
            let first = pair[1].chars().next().unwrap();
            let glued = format!("{last}{first}");
            assert!(!text.contains(&glued), "{glued:?} joins two cells: {text}");
        }
    }
}
