//! Tategaki (vertical writing) reading-order strategy.
//!
//! Right-to-left across columns, top-to-bottom within each column —
//! the layout convention for vertical Chinese, Japanese, and Korean
//! text. Spans whose horizontal X centers cluster together belong to
//! the same column.
//!
//! This strategy is dispatched by [`crate::pipeline::TextPipeline::process`]
//! when the per-span `wmode` tag indicates a vertical-majority page. The four
//! horizontal LTR strategies (Simple, Geometric, XYCut, StructureTree)
//! are left unchanged; tategaki always wins when the page is vertical.

use crate::error::Result;
use crate::layout::TextSpan;
use crate::pipeline::{OrderedTextSpan, ReadingOrderInfo};

use super::{ReadingOrderContext, ReadingOrderStrategy};

/// Right-to-left, top-to-bottom reading order for vertical writing
/// (CJK tategaki).
///
/// Delegates to `crate::utils::sort_vertical_columns`: spans are
/// clustered into columns by X-center proximity (single-linkage, median
/// span width as the tolerance), then ordered rightmost column first,
/// top-to-bottom within each column.
pub struct TategakiStrategy;

impl ReadingOrderStrategy for TategakiStrategy {
    fn apply(
        &self,
        spans: Vec<TextSpan>,
        _context: &ReadingOrderContext,
    ) -> Result<Vec<OrderedTextSpan>> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        let left_to_right = crate::utils::vertical_columns_run_left_to_right(
            spans
                .iter()
                .filter(|s| s.wmode == 1)
                .map(|s| s.text.as_str()),
        );
        let sorted = crate::utils::sort_vertical_columns(spans, |s| &s.bbox, left_to_right);

        Ok(sorted
            .into_iter()
            .enumerate()
            .map(|(order, span)| {
                OrderedTextSpan::with_info(span, order, ReadingOrderInfo::simple())
            })
            .collect())
    }

    fn name(&self) -> &'static str {
        "TategakiStrategy"
    }
}

#[cfg(test)]
#[path = "_tests/tategaki__tests.rs"]
mod tests;
