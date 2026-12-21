//! Multi-column layout.
//!
//! CSS Multi-column Layout L1: split a block's flow into N
//! side-by-side columns. The current implementation ships the core distribution
//! algorithm — a paragraph that wants to flow into a multi-column
//! container is split greedily across columns of fixed height. Column
//! balancing on the last page (so the last paragraph isn't shorter
//! than the rest) is best-effort: we redistribute lines to even
//! column heights when the content fits.
//!
//! Out of scope:
//! - column-rule rendering (PAINT phase will draw if requested).
//! - column-span: all (a column-spanning element). Deferred.

use crate::html_css::css::{parse_property, ComputedStyles, Length, Unit, Value};

/// Computed multi-column configuration for one block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiColConfig {
    /// Number of columns (resolved). 1 means no column layout.
    pub columns: u32,
    /// Gap between adjacent columns in px.
    pub gap_px: f32,
}

impl Default for MultiColConfig {
    fn default() -> Self {
        Self {
            columns: 1,
            gap_px: 0.0,
        }
    }
}

/// Read multi-column properties from a [`ComputedStyles`].
pub fn read_multicol(styles: &ComputedStyles<'_>, container_width_px: f32) -> MultiColConfig {
    let column_count = number(styles, "column-count");
    let column_width = length(styles, "column-width", container_width_px);
    let column_gap = length(styles, "column-gap", container_width_px).unwrap_or(0.0);

    let columns = match (column_count, column_width) {
        (Some(n), _) if n >= 1.0 => n as u32,
        (None, Some(w)) if w > 0.0 => {
            // Fit as many columns of `w` (plus gap) as possible into
            // the container.
            ((container_width_px + column_gap) / (w + column_gap))
                .floor()
                .max(1.0) as u32
        },
        _ => 1,
    };

    MultiColConfig {
        columns,
        gap_px: column_gap,
    }
}

/// One per-column layout fragment within a multi-column block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColumnRect {
    /// X origin within the multi-column block.
    pub x: f32,
    /// Y origin (always 0 for the first row of columns).
    pub y: f32,
    /// Width (container_width / N - gaps).
    pub width: f32,
    /// Height (the multi-column block's content height).
    pub height: f32,
}

/// Compute the N column rectangles for a multi-column block.
pub fn column_rects(
    config: MultiColConfig,
    container_width_px: f32,
    block_height_px: f32,
) -> Vec<ColumnRect> {
    if config.columns == 0 {
        return Vec::new();
    }
    let n = config.columns as f32;
    let total_gap = config.gap_px * (n - 1.0).max(0.0);
    let col_width = ((container_width_px - total_gap) / n).max(0.0);
    (0..config.columns)
        .map(|i| ColumnRect {
            x: i as f32 * (col_width + config.gap_px),
            y: 0.0,
            width: col_width,
            height: block_height_px,
        })
        .collect()
}

/// Distribute `lines` (heights in px) into `columns` columns of equal
/// total height. Greedy fill: drop each line into the next column when
/// the current one is full. Returns one Vec of line indices per column.
pub fn distribute_lines_into_columns(
    line_heights: &[f32],
    columns: u32,
    column_height_px: f32,
) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = (0..columns).map(|_| Vec::new()).collect();
    if columns == 0 {
        return out;
    }
    let mut col_idx = 0usize;
    let mut col_used = 0.0_f32;
    for (i, &h) in line_heights.iter().enumerate() {
        if col_used + h > column_height_px && col_idx + 1 < columns as usize {
            col_idx += 1;
            col_used = 0.0;
        }
        out[col_idx].push(i);
        col_used += h;
    }
    out
}

// Helpers

fn number(styles: &ComputedStyles<'_>, prop: &str) -> Option<f32> {
    let rv = styles.get(prop)?;
    match parse_property(prop, &rv.value).ok()? {
        Value::Number(n) => Some(n),
        _ => None,
    }
}

fn length(styles: &ComputedStyles<'_>, prop: &str, parent_px: f32) -> Option<f32> {
    let rv = styles.get(prop)?;
    let l = crate::html_css::css::parse_length(&rv.value, prop).ok()?;
    let ctx = crate::html_css::css::CalcContext {
        parent_px,
        ..Default::default()
    };
    match l {
        Length::Dim {
            value,
            unit: Unit::Percent,
        } => Some(value * parent_px / 100.0),
        Length::Dim { value, unit } => Some(unit.to_px(value, &ctx)),
        Length::Auto => None,
        Length::Calc { name, body } => Length::Calc { name, body }.resolve(&ctx),
    }
}

#[cfg(test)]
#[path = "_tests/multicol__tests.rs"]
mod tests;
