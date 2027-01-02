use super::*;

#[test]
fn test_a_run_extent_follows_its_matrix_not_an_upright_box() {
    let m = |a, b, c, d| Matrix {
        a,
        b,
        c,
        d,
        e: 0.0,
        f: 0.0,
    };
    // An origin at (100, 50), an advance of 200 and a size of 10.
    let run = Rect::new(100.0, 50.0, 200.0, 10.0);
    let at = |mat: Matrix| {
        let r = run_extent(&run, run_axes(&mat));
        [r.x, r.y, r.x + r.width, r.y + r.height]
    };
    let near =
        |got: [f32; 4], want: [f32; 4]| got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-3);
    // Upright: the box itself.
    assert!(near(at(m(2.0, 0.0, 0.0, 2.0)), [100.0, 50.0, 300.0, 60.0]));
    // A quarter, a half and three quarters round.
    assert!(near(at(m(0.0, 1.0, -1.0, 0.0)), [90.0, 50.0, 100.0, 250.0]));
    assert!(near(at(m(-1.0, 0.0, 0.0, -1.0)), [-100.0, 40.0, 100.0, 50.0]));
    assert!(near(at(m(0.0, -1.0, 1.0, 0.0)), [100.0, -150.0, 110.0, 50.0]));
    // Mirrored across the run: it rises the other way.
    assert!(near(at(m(1.0, 0.0, 0.0, -1.0)), [100.0, 40.0, 300.0, 50.0]));
    // Skewed: it rises along the leaning axis.
    let lean = 10.0 / 2.0f32.sqrt();
    assert!(near(at(m(1.0, 0.0, 1.0, 1.0)), [100.0, 50.0, 300.0 + lean, 50.0 + lean]));
    // A degenerate matrix falls back to the box.
    assert!(near(at(m(0.0, 0.0, 0.0, 0.0)), [100.0, 50.0, 300.0, 60.0]));
}

#[test]
fn test_a_clip_whose_path_was_read_from_its_middle_hides_nothing() {
    let mut ex = TextExtractor::new();
    // The end of a path whose `m` this reader never saw, then the clip.
    for op in [
        Operator::LineTo { x: 75.0, y: 938.0 },
        Operator::ClipNonZero,
        Operator::EndPath,
    ] {
        ex.execute_operator_public(op).unwrap();
    }
    assert!(ex.state_stack.current().text_clip.is_none());
    assert!(!ex.is_clipped(&Rect::new(700.0, 900.0, 10.0, 10.0)));
    // It is said, not passed over in silence.
    let ((), raised) =
        crate::extractors::warnings::recording_warnings(|| ex.report_clips_unfollowed());
    assert!(
        raised.iter().any(|(_, w)| w.category
            == crate::extractors::warnings::WarningCategory::ContentSkipped
            && w.message.contains("clipping path")),
        "{raised:?}"
    );
    // A path begun with `m` is followed as before.
    for op in [
        Operator::MoveTo { x: 0.0, y: 0.0 },
        Operator::LineTo { x: 100.0, y: 0.0 },
        Operator::LineTo { x: 100.0, y: 100.0 },
        Operator::ClosePath,
        Operator::ClipNonZero,
        Operator::EndPath,
    ] {
        ex.execute_operator_public(op).unwrap();
    }
    assert!(ex.is_clipped(&Rect::new(700.0, 900.0, 10.0, 10.0)));
}

#[test]
fn test_a_mark_is_hidden_when_its_box_lies_outside_the_clip_but_for_a_sliver() {
    let mut ex = TextExtractor::new();
    ex.execute_operator_public(Operator::Rectangle {
        x: 0.0,
        y: 0.0,
        width: 100.0,
        height: 100.0,
    })
    .unwrap();
    ex.execute_operator_public(Operator::ClipNonZero).unwrap();
    ex.execute_operator_public(Operator::EndPath).unwrap();
    // Wholly outside: hidden. Across the edge, its centre outside but a
    // fair share inside: kept.
    assert!(ex.is_clipped(&Rect::new(120.0, 10.0, 30.0, 10.0)));
    assert!(!ex.is_clipped(&Rect::new(90.0, 10.0, 40.0, 10.0)));
    // Within the edge tolerance, or a box of no width on the edge: kept.
    assert!(!ex.is_clipped(&Rect::new(100.5, 10.0, 4.0, 10.0)));
    assert!(!ex.is_clipped(&Rect::new(100.0, 10.0, 0.0, 10.0)));
    // A box given from its far corner is the same box.
    assert!(!ex.is_clipped(&Rect::new(130.0, 10.0, -40.0, 10.0)));
    // A box that only grazes the region, under a tenth of it inside,
    // is hidden.
    assert!(ex.is_clipped(&Rect::new(100.5, 10.0, 40.0, 10.0)));
    assert!(!ex.is_clipped(&Rect::new(95.0, 10.0, 40.0, 10.0)));
}

fn rects(ex: &mut TextExtractor<'_>, n: usize, x0: f32) {
    for i in 0..n {
        ex.execute_operator_public(Operator::Rectangle {
            x: x0 + i as f32 * 3.0,
            y: 0.0,
            width: 2.0,
            height: 2.0,
        })
        .unwrap();
    }
}

#[test]
fn test_a_clip_path_of_more_rectangles_than_are_followed_bounds_nothing() {
    let mut ex = TextExtractor::new();
    rects(&mut ex, 10_000, 0.0);
    assert!(ex.clip_path_rects.len() <= MAX_TEXT_CLIP_RECTS);
    ex.execute_operator_public(Operator::ClipNonZero).unwrap();
    ex.execute_operator_public(Operator::EndPath).unwrap();
    // Judged by its box alone, one rectangle.
    let region = ex.state_stack.current().text_clip.clone().expect("a clip");
    assert_eq!(region.len(), 1);
    assert!((region[0].width - (9_999.0 * 3.0 + 2.0)).abs() < 1.0, "{:?}", region[0]);
    assert!(ex.clip_path_rects.is_empty() && !ex.clip_path_other);
}

#[test]
fn test_nested_clips_of_many_rectangles_stay_within_the_bound() {
    let mut ex = TextExtractor::new();
    rects(&mut ex, MAX_TEXT_CLIP_RECTS, 0.0);
    ex.execute_operator_public(Operator::ClipNonZero).unwrap();
    ex.execute_operator_public(Operator::EndPath).unwrap();
    let first = ex.state_stack.current().text_clip.clone().expect("a clip");
    assert_eq!(first.len(), MAX_TEXT_CLIP_RECTS);
    // A second clip of rectangles each overlapping many of the first:
    // the intersections would outnumber the bound, so the first stands.
    for i in 0..MAX_TEXT_CLIP_RECTS {
        ex.execute_operator_public(Operator::Rectangle {
            x: i as f32 * 0.5,
            y: 0.0,
            width: 1000.0,
            height: 2.0,
        })
        .unwrap();
    }
    ex.execute_operator_public(Operator::ClipNonZero).unwrap();
    ex.execute_operator_public(Operator::EndPath).unwrap();
    let region = ex.state_stack.current().text_clip.clone().expect("a clip");
    assert!(region.len() <= MAX_TEXT_CLIP_RECTS, "{}", region.len());
    assert!(std::sync::Arc::ptr_eq(&region, &first));
}

/// §8.5.4: the clip is made of the path that the painting operator ends, not of what there was of
/// it at `W`, and holds from there on.
#[test]
fn test_a_clip_is_made_where_its_path_ends() {
    let area = |x, y, width, height| Operator::Rectangle {
        x,
        y,
        width,
        height,
    };
    let far = Rect::new(100.0, 100.0, 10.0, 10.0);
    let hides = |ops: &[Operator]| {
        let mut ex = TextExtractor::new();
        for op in ops {
            ex.execute_operator_public(op.clone()).unwrap();
        }
        ex.is_clipped(&far)
    };
    let (small, large) = (area(10.0, 10.0, 5.0, 5.0), area(0.0, 0.0, 200.0, 200.0));
    for clip in [Operator::ClipNonZero, Operator::ClipEvenOdd] {
        assert!(hides(&[small.clone(), clip.clone(), Operator::EndPath]));
        assert!(!hides(&[small.clone(), clip.clone()]), "before the path ends");
        assert!(!hides(&[
            small.clone(),
            clip.clone(),
            large.clone(),
            Operator::EndPath
        ]));
        // Without a path there is none yet.
        assert!(hides(&[
            clip.clone(),
            Operator::EndPath,
            small.clone(),
            Operator::Fill
        ]));
        assert!(!hides(&[
            small.clone(),
            Operator::Fill,
            clip.clone(),
            Operator::EndPath
        ]));
        // One asked for within `q` and `Q` is not asked for after them.
        assert!(!hides(&[
            Operator::SaveState,
            clip,
            Operator::EndPath,
            Operator::RestoreState,
            small.clone(),
            Operator::Fill
        ]));
    }
}
