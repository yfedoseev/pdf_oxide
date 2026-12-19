//! Ordering a page's blocks costs time close to proportional to the blocks,
//! not to their pairs.
//!
//! Block ordering compared every pair of blocks to build its precedence
//! graph, and re-sorted its whole ready list each time it released a block,
//! so a page of B blocks cost O(B²) comparisons and O(B² log B) sorting.
//!
//! Two shapes: many short blocks in two columns, and two columns of
//! four-line paragraphs, which reach the precedence sort. The work is counted,
//! not timed: the pairs of blocks examined. Blocks of one column stacked one
//! under the next are ordered by the edge from each to the one below it, the
//! edges to the blocks further down being implied, so eight times the blocks
//! examine about eight times the pairs, where a test of every pair in a
//! column examined sixty-four times.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// `blocks` blocks of `lines` lines in two columns, a paragraph gap between
/// blocks, lines of a column's measure: a page read by its blocks side by
/// side, which the precedence sort orders.
fn page(blocks: usize, lines: usize) -> Vec<u8> {
    let per_column = blocks.div_ceil(2);
    let block_height = 10.0 * lines as f64 + 14.0;
    let height = 60.0 + block_height * per_column as f64;
    let mut content = String::new();
    for b in 0..blocks {
        let (column, row) = (b / per_column, b % per_column);
        let x = if column == 0 { 72.0 } else { 330.0 };
        for l in 0..lines {
            let y = height - 40.0 - block_height * row as f64 - 10.0 * l as f64;
            content.push_str(&format!(
                "BT /F1 8 Tf {x} {y} Td (paragraph {b} line {l} of the column) Tj ET\n"
            ));
        }
    }
    common::sized_page(&content, (640.0, height), "", "", &[])
}

fn cost(blocks: usize, lines: usize) -> usize {
    let doc = PdfDocument::from_bytes(page(blocks, lines)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let spent = pdf_oxide::work::count(pdf_oxide::work::Work::BlockPairs);
    let last = format!("paragraph {} line {} of the column", blocks - 1, lines - 1);
    assert!(
        text.contains("paragraph 0 line 0 of the column") && text.contains(&last),
        "{text:.200}"
    );
    spent
}

#[test]
fn test_eight_times_the_blocks_are_ordered_with_about_eight_times_the_pairs() {
    // Four-line paragraphs: the shape that reaches the precedence sort (a
    // column of one-line blocks is read without it).
    let (small, large) = (cost(200, 4), cost(1_600, 4));
    assert!(small > 0, "the pairs examined are counted");
    assert!(
        large <= 11 * small,
        "200 blocks examined {small} pairs, 1,600 examined {large}: {:.1}x",
        large as f64 / small as f64
    );
}
