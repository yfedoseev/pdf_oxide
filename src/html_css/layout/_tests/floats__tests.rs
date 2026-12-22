use super::*;

fn ctx_with(left: Vec<(f32, f32, f32)>, right: Vec<(f32, f32, f32)>) -> FloatContext {
    let mut c = FloatContext::default();
    let mut id = 1u32;
    for (top, bot, w) in left {
        c.floats.push(FloatBox {
            box_id: id,
            side: FloatSide::Left,
            top_y: top,
            bottom_y: bot,
            width: w,
        });
        id += 1;
    }
    for (top, bot, w) in right {
        c.floats.push(FloatBox {
            box_id: id,
            side: FloatSide::Right,
            top_y: top,
            bottom_y: bot,
            width: w,
        });
        id += 1;
    }
    c
}

#[test]
fn no_floats_no_inset() {
    let c = FloatContext::default();
    assert_eq!(c.left_inset(0.0), 0.0);
    assert_eq!(c.right_inset(0.0), 0.0);
    assert_eq!(c.line_width(0.0, 600.0), 600.0);
}

#[test]
fn one_left_float_shrinks_line() {
    let c = ctx_with(vec![(0.0, 100.0, 80.0)], vec![]);
    assert_eq!(c.left_inset(50.0), 80.0);
    assert_eq!(c.line_width(50.0, 600.0), 520.0);
    // Below the float, line returns to full width.
    assert_eq!(c.line_width(101.0, 600.0), 600.0);
}

#[test]
fn left_and_right_floats_both_shrink() {
    let c = ctx_with(vec![(0.0, 100.0, 80.0)], vec![(0.0, 50.0, 60.0)]);
    assert_eq!(c.line_width(25.0, 600.0), 460.0);
    // Below the right float but still under left.
    assert_eq!(c.line_width(60.0, 600.0), 520.0);
}

#[test]
fn clear_left_jumps_to_bottom() {
    let c = ctx_with(vec![(0.0, 100.0, 80.0)], vec![]);
    assert_eq!(c.clear_y(50.0, Clear::Left), 100.0);
    // Already past it.
    assert_eq!(c.clear_y(101.0, Clear::Left), 101.0);
}

#[test]
fn clear_both_jumps_past_max() {
    let c = ctx_with(vec![(0.0, 80.0, 50.0)], vec![(0.0, 120.0, 40.0)]);
    assert_eq!(c.clear_y(0.0, Clear::Both), 120.0);
}
