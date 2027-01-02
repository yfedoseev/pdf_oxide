use super::*;

/// Boxes of many sizes and places around one, from a fixed sequence.
fn boxes(count: usize) -> Vec<Rect> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1 << 24) as f32
    };
    (0..count)
        .map(|_| {
            let scale = (next() * 12.0 - 6.0).exp2();
            Rect::new(
                100.0 + next() * scale,
                -50.0 + next() * scale,
                scale * (1.0 + next()),
                scale * (0.5 + next()),
            )
        })
        .collect()
}

#[test]
fn test_boxes_that_share_most_of_their_area_are_in_near_cells() {
    let boxes = boxes(1500);
    let mut pairs = 0;
    for a in &boxes {
        let near: Vec<OverlapCell> = OverlapCell::near(a, 0.0).collect();
        for b in &boxes {
            if overlap_share(a, b) >= OverlapCell::SHARE {
                pairs += 1;
                let cell = OverlapCell::of(b, -0.0).expect("a box that covers something");
                assert!(near.contains(&cell), "{a:?} {b:?}");
            }
        }
    }
    // Each with itself, and many with another.
    assert!(pairs > 2 * boxes.len(), "{pairs}");
}

#[test]
fn test_few_cells_are_near_a_box() {
    for bbox in boxes(1500) {
        let near = OverlapCell::near(&bbox, 0.0).count();
        assert!(near <= 64, "{near} near {bbox:?}");
    }
}

#[test]
fn test_a_box_that_covers_nothing_has_no_cell() {
    for bbox in [
        Rect::new(1.0, 1.0, 0.0, 5.0),
        Rect::new(1.0, 1.0, 5.0, 0.0),
        Rect::new(f32::NAN, 1.0, 5.0, 5.0),
        Rect::new(1.0, 1.0, f32::INFINITY, 5.0),
        // Too far out for its width to be told from nothing.
        Rect::new(1e30, 1.0, 5.0, 5.0),
    ] {
        assert_eq!(OverlapCell::of(&bbox, 0.0), None, "{bbox:?}");
        assert_eq!(OverlapCell::near(&bbox, 0.0).count(), 0, "{bbox:?}");
        assert_eq!(overlap_share(&bbox, &bbox), 0.0, "{bbox:?}");
    }
}

#[test]
fn test_the_case_of_a_letter_does_not_change_the_hash() {
    let hasher = std::hash::RandomState::new();
    let text = "A label of more than thirty-two letters, É";
    assert_eq!(
        hash_ignoring_ascii_case(&hasher, text),
        hash_ignoring_ascii_case(&hasher, &text.to_ascii_uppercase())
    );
}
