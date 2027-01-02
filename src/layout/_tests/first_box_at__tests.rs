use super::*;

/// What a look at every box finds is found, for points on sides and corners, boxes that
/// lie over each other, boxes turned inside out and sides that are no numbers.
#[test]
fn test_the_first_box_that_holds_a_point_is_found() {
    let mut state = 11_u32;
    let mut next = |below: u32| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (state >> 16) % below
    };
    for (points, boxes) in [(0, 9), (9, 0), (3, 5), (90, 400), (400, 90), (301, 307)] {
        let mut place = || match next(60) {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -0.0,
            _ => next(40) as f32 - 10.0,
        };
        let points: Vec<(f32, f32)> = (0..points).map(|_| (place(), place())).collect();
        let boxes: Vec<Sides> = (0..boxes)
            .map(|_| Sides {
                left: place(),
                right: place(),
                bottom: place(),
                top: place(),
            })
            .collect();
        let looked_up: Vec<Option<usize>> = points
            .iter()
            .map(|&point| boxes.iter().position(|sides| sides.holds(point)))
            .collect();
        assert_eq!(first_box_at(&points, &boxes), looked_up);
    }
}

/// Very many points and boxes, each point in the last box alone.
#[test]
fn test_very_many_boxes_are_looked_through_in_linear_time() {
    const MANY: usize = 200_000;
    let points: Vec<(f32, f32)> = (0..MANY).map(|p| (p as f32, p as f32)).collect();
    let sides = |left, right| Sides {
        left,
        right,
        bottom: -1.0,
        top: 1e6,
    };
    let mut boxes = vec![sides(-9.0, -1.0); MANY];
    boxes.push(sides(0.0, 1e6));
    let start = crate::test_clock::thread_cpu();
    let found = first_box_at(&points, &boxes);
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    assert_eq!(found, vec![Some(MANY); MANY]);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
