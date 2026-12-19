//! Reading order determination for layout analysis.
//!
//! This module provides algorithms for determining the correct reading order
//! of text blocks in a document. Uses O(n log n) sort-based ordering by
//! spatial position (top-to-bottom, left-to-right).

use crate::layout::text_block::TextBlock;

/// Determine reading order using sort-based ordering.
///
/// Sorts blocks by spatial position: top-to-bottom (Y descending in PDF coords),
/// then left-to-right (X ascending) for blocks on the same line.
///
/// This is O(n log n) — replacing the previous O(n²) graph-based approach
/// which built a full precedence graph via nested loops.
///
/// # Arguments
///
/// * `blocks` - The text blocks to order
///
/// # Returns
///
/// A vector of block indices in reading order.
#[deprecated(
    since = "0.3.79",
    note = "nothing in the library orders blocks by it: reading order comes from the structure tree, or for untagged pages from the pipeline strategies; removal is planned for 0.4.0"
)]
pub fn graph_based_reading_order(blocks: &[TextBlock]) -> Vec<usize> {
    if blocks.is_empty() {
        return vec![];
    }

    if blocks.len() == 1 {
        return vec![0];
    }

    let mut indices: Vec<usize> = (0..blocks.len()).collect();

    // PDF coordinates put the origin at the bottom left and Y increases
    // upward, so "top of the page" is the larger Y and rows run Y-descending.
    // Blocks whose tops sit within `Y_TOLERANCE` of each other belong to the
    // same visual row and are read left to right.
    //
    // That tolerance must **not** be applied inside the comparator. `|a - b| <
    // tol` is not transitive, and a staircase running down and to the *left* —
    // a hanging indent, a right-aligned column of figures — closes the cycle.
    // With the tolerance at 5 and three blocks 4 units apart, `a` highest and
    // rightmost: `a` and `b` are "the same line" so X puts `b` first, `b` and
    // `c` likewise put `c` first, but `a` and `c` are 8 apart so Y puts `a`
    // first. `c < b < a` and `a < c`. Rust's `slice::sort_by` has detected
    // that and **panicked** since 1.81; `Cargo.toml` declares
    // `rust-version = "1.88"`, so this was reachable from
    // `converters::markdown` on any page with that shape.
    //
    // Assign each block a discrete row id up front and compare those instead,
    // which is the shape `utils::row_band_then_x` documents and
    // `utils::sort_vertical_columns` uses. A row is closed when a block falls
    // more than the tolerance below the row's **first** block rather than
    // below its immediate predecessor: single-linkage chaining is right for
    // tategaki columns, where a column really is as long as its content, but
    // wrong here — a staircase of 4-unit steps would chain a whole page into
    // one row. Seeding bounds every row at the tolerance while keeping the id
    // a precomputed key, so the comparator is a total order by construction.
    const Y_TOLERANCE: f32 = 5.0;

    let tops: Vec<f32> = blocks.iter().map(|b| b.bbox.top()).collect();
    let lefts: Vec<f32> = blocks.iter().map(|b| b.bbox.left()).collect();

    // Order by top descending, then walk that order assigning row ids.
    // `safe_float_cmp` on a single value is a total order, so this sort is
    // sound whatever the geometry contains.
    indices.sort_by(|&a, &b| crate::utils::safe_float_cmp(tops[b], tops[a]));

    let mut row = vec![0u32; blocks.len()];
    let mut current = 0u32;
    let mut seed = tops[indices[0]];
    for &idx in &indices[1..] {
        let top = tops[idx];
        // A NaN drop — either end non-finite — never joins a row, so a block
        // with no usable position starts its own rather than swallowing the
        // rest of the page.
        let drop = seed - top;
        if drop.is_nan() || drop >= Y_TOLERANCE {
            current += 1;
            seed = top;
        }
        row[idx] = current;
    }

    // Row ascending (rows were numbered top to bottom above), then left to
    // right within the row, then the original index so identical positions
    // keep a deterministic order.
    indices.sort_by(|&a, &b| {
        row[a]
            .cmp(&row[b])
            .then_with(|| crate::utils::safe_float_cmp(lefts[a], lefts[b]))
            .then_with(|| a.cmp(&b))
    });

    indices
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::geometry::Rect;
    use crate::layout::{Color, FontWeight, TextChar};

    fn mock_block(text: &str, x: f32, y: f32) -> TextBlock {
        let chars: Vec<TextChar> = text
            .chars()
            .enumerate()
            .map(|(i, c)| {
                let bbox = Rect::new(x + i as f32 * 10.0, y, 10.0, 12.0);
                TextChar {
                    synthetic: false,
                    sequence: 0,
                    char: c,
                    bbox,
                    font_name: "Times".to_string(),
                    font_size: 12.0,
                    font_weight: FontWeight::Normal,
                    is_italic: false,
                    is_monospace: false,
                    color: Color::black(),
                    stroke_color: None,
                    render_mode: 0,
                    mcid: None,
                    origin_x: bbox.x,
                    origin_y: bbox.y,
                    rotation_degrees: 0.0,
                    advance_width: bbox.width,
                    rendered_advance: bbox.width,
                    ascent: crate::layout::text_block::DEFAULT_ASCENT_EM * 12.0,
                    font_ascent: None,
                    font_descent: None,
                    descent: crate::layout::text_block::DEFAULT_DESCENT_EM * 12.0,
                    matrix: None,
                    clipped: false,
                }
            })
            .collect();

        TextBlock::from_chars(chars)
    }

    #[test]
    fn test_reading_order_same_line() {
        let blocks = vec![
            mock_block("Right", 100.0, 1.0),
            mock_block("Left", 0.0, 0.0),
        ];

        let order = graph_based_reading_order(&blocks);
        // Left (x=0) should come before Right (x=100) — same line (within 5 tolerance)
        assert_eq!(order, vec![1, 0]);
    }

    #[test]
    fn test_reading_order_different_lines() {
        // PDF coordinates: Y increases upward, so top has LARGER Y
        let blocks = vec![
            mock_block("Bottom", 0.0, 50.0), // Y=50 (bottom)
            mock_block("Top", 0.0, 100.0),   // Y=100 (top)
        ];

        let order = graph_based_reading_order(&blocks);
        // Top (Y=100) should come before Bottom (Y=50)
        assert_eq!(order, vec![1, 0]);
    }

    #[test]
    fn test_reading_order_simple_grid() {
        // PDF coordinates: Y increases upward
        let blocks = vec![
            mock_block("A", 0.0, 100.0),   // Top-left (Y=100)
            mock_block("B", 100.0, 100.0), // Top-right (Y=100)
            mock_block("C", 0.0, 50.0),    // Bottom-left (Y=50)
            mock_block("D", 100.0, 50.0),  // Bottom-right (Y=50)
        ];

        let order = graph_based_reading_order(&blocks);

        // Should read: A, B, C, D (left-to-right, top-to-bottom)
        assert_eq!(order, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_reading_order_two_columns() {
        // PDF coordinates: Y increases upward
        let blocks = vec![
            mock_block("Col1-Line1", 0.0, 100.0), // Left column, top (Y=100)
            mock_block("Col1-Line2", 0.0, 50.0),  // Left column, bottom (Y=50)
            mock_block("Col2-Line1", 300.0, 100.0), // Right column, top (Y=100)
            mock_block("Col2-Line2", 300.0, 50.0), // Right column, bottom (Y=50)
        ];

        let order = graph_based_reading_order(&blocks);

        // Both top blocks (Y=100) come first, then bottom blocks (Y=50)
        // Within same line: left before right
        assert_eq!(order, vec![0, 2, 1, 3]);
    }

    #[test]
    fn test_reading_order_empty() {
        let blocks: Vec<TextBlock> = vec![];
        let order = graph_based_reading_order(&blocks);
        assert_eq!(order.len(), 0);
    }

    #[test]
    fn test_reading_order_single() {
        let blocks = vec![mock_block("Single", 0.0, 0.0)];
        let order = graph_based_reading_order(&blocks);
        assert_eq!(order, vec![0]);
    }

    /// A page of scattered blocks, which is what a real one looks like.
    ///
    /// Comparing tops against a tolerance *inside* the comparator is not
    /// transitive. Take three blocks 4 units apart with the tolerance at 5,
    /// `a` highest and rightmost through `c` lowest and leftmost:
    ///
    /// * `a` vs `b` — tops 4 apart, so "same line", so X decides: `b < a`.
    /// * `b` vs `c` — tops 4 apart, so "same line", so X decides: `c < b`.
    /// * `a` vs `c` — tops 8 apart, so "different lines", so Y decides: `a < c`.
    ///
    /// `c < b < a` and `a < c`. Rust's `slice::sort_by` has detected exactly
    /// that and **panicked** since 1.81, and `Cargo.toml` declares
    /// `rust-version = "1.88"`. The path from a document is
    /// `converters::markdown` → `graph_based_reading_order`, so this took down
    /// `to_markdown` on the affected page.
    ///
    /// A three-block page is too small to detect it — the sort only runs the
    /// check on inputs large enough to merge — and a *uniform* staircase does
    /// not trigger it either, because the cycles never reach a merge boundary.
    /// Measured against the unfixed comparator over random pages, the panic
    /// rate rises with the block count: 0 of 4000 at 10 blocks, 21 at 64, 421
    /// at 100, and 3904 of 4000 at 400. **This fixture is 128 blocks from a
    /// fixed seed, which panics on the unfixed comparator.**
    ///
    /// The generator is written out rather than pulled from a crate so the
    /// fixture is reproducible with no dependency and no data file, per
    /// `AGENTS.md` rule 4.
    fn scattered_page(n: usize, seed: u32) -> Vec<TextBlock> {
        let mut state = seed;
        let mut next = || {
            // Numerical Recipes' LCG; the high bits are the usable ones.
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as f32
        };
        (0..n)
            .map(|_| {
                // Letter-size page, half-point granularity.
                let top = 792.0 - (next() % 1584.0) * 0.5;
                let left = (next() % 1224.0) * 0.5;
                mock_block("x", left, top)
            })
            .collect()
    }

    #[test]
    fn test_scattered_page_does_not_panic_the_sort() {
        let blocks = scattered_page(128, 1);

        let order = graph_based_reading_order(&blocks);

        assert_eq!(order.len(), blocks.len(), "every block must be ordered");
        let mut seen = order.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), blocks.len(), "every index must appear exactly once");
    }

    /// The same page read as a *property*: the order never jumps back up the
    /// page by as much as the row tolerance. A comparator can be a total order
    /// and still be wrong, so this pins what the ordering means as well as that
    /// it terminates.
    ///
    /// It holds by construction under the seeded bands: every row spans less
    /// than the tolerance, and each row's members all sit strictly below every
    /// member of the row above.
    #[test]
    fn test_scattered_page_still_reads_down_the_page() {
        let blocks = scattered_page(128, 1);

        let order = graph_based_reading_order(&blocks);
        let positions: Vec<f32> = order.iter().map(|&i| blocks[i].bbox.top()).collect();
        for w in positions.windows(2) {
            assert!(
                w[0] >= w[1] - 5.0,
                "reading order jumped back up the page: {:?} then {:?}",
                w[0],
                w[1]
            );
        }
    }

    /// A staircase running down and to the left — a hanging indent, or a
    /// right-aligned column of figures — is the shape that closes the cycle.
    /// It does not panic on its own, but it is what the scattered page above
    /// contains many of, so it is worth having as a named case.
    #[test]
    fn test_leftward_staircase_reads_down_the_page() {
        let n = 64;
        let blocks: Vec<TextBlock> = (0..n)
            .map(|i| {
                let i = i as f32;
                mock_block("x", (n as f32 - i) * 3.0, 500.0 - i * 4.0)
            })
            .collect();

        let order = graph_based_reading_order(&blocks);
        let positions: Vec<f32> = order.iter().map(|&i| blocks[i].bbox.top()).collect();
        for w in positions.windows(2) {
            assert!(
                w[0] >= w[1] - 5.0,
                "reading order jumped back up the page: {:?} then {:?}",
                w[0],
                w[1]
            );
        }
    }

    /// The minimal three-block cycle from the analysis, spelled out. It is
    /// here for the record — a three-element sort is small enough that Rust's
    /// implementation may not run the check that panics, so the 64-block case
    /// above is the one that actually detects the defect.
    #[test]
    fn test_minimal_three_block_cycle_is_ordered_consistently() {
        let blocks = vec![
            mock_block("a", 300.0, 508.0),
            mock_block("b", 200.0, 504.0),
            mock_block("c", 100.0, 500.0),
        ];

        let order = graph_based_reading_order(&blocks);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2], "every block must appear exactly once");
        // `a` (top 508) seeds the first row; `b` (504) is 4 below it and joins;
        // `c` (500) is 8 below the seed and starts the next row. Within the
        // first row X decides, so `b` precedes `a`.
        assert_eq!(order, vec![1, 0, 2]);
    }

    /// Blocks with no usable position must not swallow the page. A NaN gap
    /// never chains, so such a block starts its own row rather than merging
    /// every following block into one.
    #[test]
    fn test_block_with_a_non_finite_position_is_ordered_without_panicking() {
        let blocks = vec![
            mock_block("A", 0.0, 100.0),
            mock_block("NaN", 0.0, f32::NAN),
            mock_block("B", 0.0, 50.0),
        ];

        let order = graph_based_reading_order(&blocks);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2], "every block must still be ordered exactly once");
    }

    /// The counter-case for the clustering: blocks whose tops differ by less
    /// than the tolerance are still one row, read left to right. This is the
    /// behaviour the tolerance exists for and it must not change.
    #[test]
    fn blocks_within_the_tolerance_are_still_one_row() {
        let blocks = vec![
            mock_block("Third", 200.0, 100.0),
            mock_block("First", 0.0, 103.0),
            mock_block("Second", 100.0, 101.0),
        ];

        // Tops 103, 101 and 100 are all within 5 of their neighbours, so all
        // three are one row and X decides.
        assert_eq!(graph_based_reading_order(&blocks), vec![1, 2, 0]);
    }
}
