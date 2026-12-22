use super::*;

fn cell(min: f32, max: f32) -> CellHint {
    CellHint {
        min_px: min,
        max_px: max,
        colspan: 1,
    }
}
fn row(cells: Vec<CellHint>) -> RowHint {
    RowHint { cells }
}

#[test]
fn auto_layout_fits_at_max() {
    let rows = [row(vec![cell(20.0, 100.0), cell(30.0, 120.0)])];
    let row_refs: Vec<&RowHint> = rows.iter().collect();
    let w = compute_column_widths(&row_refs, 600.0, LayoutAlgorithm::Auto);
    // 100 + 120 = 220 <= 600, so widths are at max.
    assert_eq!(w, vec![100.0, 120.0]);
}

#[test]
fn auto_layout_squeezes_when_overconstrained() {
    let rows = [row(vec![cell(50.0, 400.0), cell(50.0, 400.0)])];
    let row_refs: Vec<&RowHint> = rows.iter().collect();
    let w = compute_column_widths(&row_refs, 500.0, LayoutAlgorithm::Auto);
    // total min = 100; total max = 800; available = 500.
    // extra = 400, span = 700. Each col gets 50 + 350 * (400/700) = 50 + 200 = 250.
    assert!((w[0] - 250.0).abs() < 0.5);
    assert!((w[1] - 250.0).abs() < 0.5);
}

#[test]
fn auto_layout_below_min_returns_min() {
    let rows = [row(vec![cell(200.0, 300.0), cell(200.0, 300.0)])];
    let row_refs: Vec<&RowHint> = rows.iter().collect();
    let w = compute_column_widths(&row_refs, 100.0, LayoutAlgorithm::Auto);
    // total min = 400 > 100 → return min widths (table overflows).
    assert_eq!(w, vec![200.0, 200.0]);
}

#[test]
fn fixed_layout_uses_first_row_then_normalizes() {
    let rows = [
        row(vec![cell(0.0, 100.0), cell(0.0, 200.0)]),
        row(vec![cell(0.0, 999.0), cell(0.0, 999.0)]), // ignored
    ];
    let row_refs: Vec<&RowHint> = rows.iter().collect();
    let w = compute_column_widths(&row_refs, 600.0, LayoutAlgorithm::Fixed);
    // First row dictates 1:2 ratio; normalised to 600 → 200, 400.
    assert!((w[0] - 200.0).abs() < 0.5);
    assert!((w[1] - 400.0).abs() < 0.5);
}

#[test]
fn rowgroup_kind_distinguishes() {
    assert_ne!(RowGroupKind::Header, RowGroupKind::Body);
    assert_ne!(RowGroupKind::Body, RowGroupKind::Footer);
}

#[test]
fn row_heights_take_max() {
    let h = compute_row_heights(&[vec![20.0, 30.0, 25.0], vec![40.0, 10.0]]);
    assert_eq!(h, vec![30.0, 40.0]);
}
