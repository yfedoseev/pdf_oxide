use super::*;

/// The stack restores exactly what a stack copying the whole state on
/// every save restores, bit for bit: random saves (past the bound where
/// saves are counted, not kept), restores, restores to a depth, floors,
/// and edits of every part of the style (a soft mask included) and of
/// the position, with `-0.0` and NaN among the values.
#[test]
fn test_the_stack_restores_what_copying_every_state_would() {
    /// The stack as it was: every save a copy of the whole state.
    struct Copying {
        stack: Vec<GraphicsState>,
        floor: usize,
        unsaved: usize,
    }
    impl Copying {
        fn depth(&self) -> usize {
            self.stack.len() + self.unsaved
        }
        fn save(&mut self) {
            if self.stack.len() >= MAX_SAVE_DEPTH {
                self.unsaved += 1;
            } else {
                let top = self.stack.last().unwrap().clone();
                self.stack.push(top);
            }
        }
        fn restore(&mut self) {
            if self.depth() <= self.floor.max(1) {
                return;
            }
            if self.unsaved > 0 {
                self.unsaved -= 1;
            } else {
                self.stack.pop();
            }
        }
        fn restore_to_depth(&mut self, depth: usize) {
            let depth = depth.max(1);
            if depth <= self.stack.len() {
                self.stack.truncate(depth);
                self.unsaved = 0;
            } else {
                self.unsaved = self.unsaved.min(depth - self.stack.len());
            }
        }
    }
    let mut seed = 0x1d87_2b41_c5e9_0a63u64;
    let mut next = move |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let names = ["DeviceGray", "DeviceRGB", "CS0", "CS1"];
    let floats = [0.0f32, -0.0, 1.5, f32::NAN];
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    let inks = |v: &[(String, f32)]| {
        v.iter()
            .map(|(n, f)| (n.clone(), f.to_bits()))
            .collect::<Vec<_>>()
    };
    let same = |a: &GraphicsState, b: &GraphicsState| {
        a.font_name == b.font_name
            && a.fill_color_space == b.fill_color_space
            && a.stroke_color_space == b.stroke_color_space
            && a.rendering_intent == b.rendering_intent
            && a.blend_mode == b.blend_mode
            && bits(&a.dash_pattern.0) == bits(&b.dash_pattern.0)
            && a.dash_pattern.1.to_bits() == b.dash_pattern.1.to_bits()
            && inks(&a.fill_spot_inks) == inks(&b.fill_spot_inks)
            && inks(&a.stroke_spot_inks) == inks(&b.stroke_spot_inks)
            && a.fill_pattern_name == b.fill_pattern_name
            && a.stroke_pattern_name == b.stroke_pattern_name
            && format!("{:?}", a.smask) == format!("{:?}", b.smask)
            && [a.ctm.a, a.ctm.b, a.ctm.c, a.ctm.d, a.ctm.e, a.ctm.f].map(f32::to_bits)
                == [b.ctm.a, b.ctm.b, b.ctm.c, b.ctm.d, b.ctm.e, b.ctm.f].map(f32::to_bits)
            && a.font_size.to_bits() == b.font_size.to_bits()
    };
    let mut reached_bound = false;
    for walk in 0..300u32 {
        let mut stack = GraphicsStateStack::new();
        let mut model = Copying {
            stack: vec![GraphicsState::new()],
            floor: 1,
            unsaved: 0,
        };
        // Every tenth walk starts just below the bound, so its saves
        // cross it.
        if walk.is_multiple_of(10) {
            for _ in 0..MAX_SAVE_DEPTH - 4 {
                stack.save();
                model.save();
            }
        }
        for step in 0..300 {
            let op = next(16);
            match op {
                0..=3 => {
                    stack.save();
                    model.save();
                },
                4..=6 => {
                    stack.restore();
                    model.restore();
                },
                7 => {
                    let d = 1 + next(model.depth() as u64 + 2) as usize;
                    stack.restore_to_depth(d);
                    model.restore_to_depth(d);
                },
                8 => {
                    let d = 1 + next(model.depth() as u64 + 1) as usize;
                    assert_eq!(stack.set_floor(d), std::mem::replace(&mut model.floor, d));
                },
                k => {
                    let v = next(16) as usize;
                    let edit = |g: &mut GraphicsState| match k {
                        9 => {
                            g.font_name = [None, Some("F1"), Some("F2")][v % 3].map(str::to_string)
                        },
                        10 => {
                            g.fill_color_space = names[v % 4].to_string();
                            g.stroke_color_space = names[(v / 4) % 4].to_string();
                        },
                        11 => {
                            g.rendering_intent = ["Perceptual", "Saturation"][v % 2].to_string();
                            g.blend_mode = ["Normal", "Multiply"][(v / 2) % 2].to_string();
                        },
                        12 => g.dash_pattern = (vec![floats[v % 4]; v % 3], floats[(v / 4) % 4]),
                        13 => {
                            g.fill_spot_inks = vec![("Gold".to_string(), floats[v % 4]); v % 2];
                            g.stroke_spot_inks =
                                vec![("Silver".to_string(), floats[(v / 4) % 4]); (v / 2) % 2];
                        },
                        14 => {
                            g.fill_pattern_name = [None, Some("P0")][v % 2].map(str::to_string);
                            g.stroke_pattern_name =
                                [None, Some("P1")][(v / 2) % 2].map(str::to_string);
                        },
                        _ => {
                            g.ctm.f = floats[v % 4];
                            g.smask = v.is_multiple_of(3).then(|| SoftMaskForm {
                                form_ref: crate::object::ObjectRef::new(5, 0),
                                subtype: SoftMaskSubtype::Luminosity,
                                backdrop: Some(vec![floats[v % 4]]),
                                transfer: None,
                                ctm_at_gs: Matrix::identity(),
                            });
                        },
                    };
                    edit(stack.current_mut());
                    edit(model.stack.last_mut().unwrap());
                },
            }
            reached_bound |= model.stack.len() >= MAX_SAVE_DEPTH && model.unsaved > 0;
            assert_eq!(stack.depth(), model.depth(), "walk {walk} step {step} op {op}");
            assert!(
                same(stack.current(), model.stack.last().unwrap()),
                "walk {walk} step {step} op {op}: {:?}\nvs\n{:?}",
                stack.current(),
                model.stack.last().unwrap()
            );
        }
    }
    assert!(reached_bound, "a walk saved past the bound");
}

/// Saves past the bound are counted, not stored: the stack stops
/// growing, and each `Q` of an uncounted save keeps the state, so the
/// saves inside the bound still restore in order.
#[test]
fn test_saves_past_the_bound_are_counted_not_stored() {
    let mut stack = GraphicsStateStack::new();
    for _ in 0..MAX_SAVE_DEPTH + 500 {
        stack.save();
    }
    // The depth counts the initial state as well as every save.
    assert_eq!(stack.depth(), MAX_SAVE_DEPTH + 501);
    stack.current_mut().font_size = 30.0;
    for _ in 0..500 {
        stack.restore();
    }
    assert_eq!(stack.depth(), MAX_SAVE_DEPTH + 1);
    assert_eq!(stack.current().font_size, 30.0);
    for _ in 0..MAX_SAVE_DEPTH {
        stack.restore();
    }
    assert_eq!(stack.depth(), 1);
}

/// A dash array longer than the bound is a solid line, as the path
/// extractor records it; one within the bound is kept whole.
#[test]
fn test_a_long_dash_array_is_a_solid_line() {
    let mut gs = GraphicsState::new();
    let long: Vec<f32> = (0..10_000).map(|i| 1.0 + (i % 7) as f32).collect();
    gs.set_dash_pattern(&long, 3.0);
    assert!(gs.dash_pattern.0.is_empty());
    gs.set_dash_pattern(&long[..MAX_DASH_ENTRIES], 0.0);
    assert_eq!(gs.dash_pattern.0.len(), MAX_DASH_ENTRIES);
}

/// A form drawn past the bound: its implicit save is counted, its own
/// surplus `Q`s cannot reach the page's saves, and ending it leaves the
/// page's count of saves as it was, so the page's `Q`s still pair.
#[test]
fn test_a_scope_past_the_bound_keeps_the_callers_saves() {
    let mut stack = GraphicsStateStack::new();
    for _ in 0..MAX_SAVE_DEPTH + 10 {
        stack.save();
    }
    let before = stack.depth();
    assert!(stack.at_save_bound());
    stack.save(); // the form's implicit q
    let caller = stack.set_floor(stack.depth());
    for _ in 0..5 {
        stack.restore(); // surplus Qs in the form
    }
    assert_eq!(stack.depth(), before + 1, "the floor holds");
    stack.set_floor(caller);
    stack.restore_to_depth(before);
    assert_eq!(stack.depth(), before, "the page's saves are all still there");
    for _ in 0..MAX_SAVE_DEPTH + 10 {
        stack.restore();
    }
    assert_eq!(stack.depth(), 1);
}

/// §8.4.2: a form's surplus `Q` cannot pop below the floor its caller
/// set, and the caller's states survive it.
#[test]
fn test_restore_stops_at_the_floor() {
    let mut stack = GraphicsStateStack::new();
    stack.save(); // the page's q
    stack.current_mut().line_width = 7.0;
    stack.save(); // the form's implicit q
    let caller = stack.set_floor(stack.depth());
    stack.restore(); // a surplus Q in the form
    assert_eq!(stack.depth(), 3);
    stack.set_floor(caller);
    stack.restore_to_depth(2);
    assert_eq!(stack.current().line_width, 7.0, "the page's saved state survives");
    stack.restore();
    stack.restore();
    assert_eq!(stack.depth(), 1, "the floor is 1 again");
}

#[test]
fn test_matrix_identity() {
    let m = Matrix::identity();
    assert_eq!(m.a, 1.0);
    assert_eq!(m.b, 0.0);
    assert_eq!(m.c, 0.0);
    assert_eq!(m.d, 1.0);
    assert_eq!(m.e, 0.0);
    assert_eq!(m.f, 0.0);
}

#[test]
fn test_matrix_translation() {
    let m = Matrix::translation(10.0, 20.0);
    assert_eq!(m.e, 10.0);
    assert_eq!(m.f, 20.0);

    let p = m.transform_point(5.0, 10.0);
    assert_eq!(p.x, 15.0);
    assert_eq!(p.y, 30.0);
}

#[test]
fn test_matrix_scaling() {
    let m = Matrix::scaling(2.0, 3.0);
    assert_eq!(m.a, 2.0);
    assert_eq!(m.d, 3.0);

    let p = m.transform_point(10.0, 10.0);
    assert_eq!(p.x, 20.0);
    assert_eq!(p.y, 30.0);
}

#[test]
fn test_matrix_multiply() {
    let m1 = Matrix::translation(10.0, 20.0);
    let m2 = Matrix::scaling(2.0, 2.0);
    let result = m1.multiply(&m2);

    // m1.multiply(&m2) applies m2 first, then m1: first translate, then scale
    // So point (5,5) -> translate to (15,25) -> scale to (30,50)
    let p = result.transform_point(5.0, 5.0);
    assert_eq!(p.x, 30.0); // (5+10)*2
    assert_eq!(p.y, 50.0); // (5+20)*2
}

#[test]
fn test_matrix_multiply_order() {
    let m1 = Matrix::translation(10.0, 0.0);
    let m2 = Matrix::scaling(2.0, 1.0);

    let r1 = m1.multiply(&m2);
    let r2 = m2.multiply(&m1);

    // Different results show multiplication is not commutative
    let p = Point { x: 5.0, y: 0.0 };
    let p1 = r1.transform_point(p.x, p.y);
    let p2 = r2.transform_point(p.x, p.y);

    assert_ne!(p1.x, p2.x);
}

#[test]
fn test_matrix_determinant() {
    let m = Matrix::scaling(2.0, 3.0);
    assert_eq!(m.determinant(), 6.0);

    let m_identity = Matrix::identity();
    assert_eq!(m_identity.determinant(), 1.0);
}

#[test]
fn test_matrix_invertible() {
    let m = Matrix::scaling(2.0, 3.0);
    assert!(m.is_invertible());

    let m_degenerate = Matrix {
        a: 1.0,
        b: 2.0,
        c: 2.0,
        d: 4.0,
        e: 0.0,
        f: 0.0,
    };
    assert!(!m_degenerate.is_invertible());
}

/// `advance_text_matrix` in horizontal mode adds `displacement * (a, b)`
/// to the text matrix translation. This is the single hot-path math
/// used by every Tj/TJ operator extractor + measure-only path.
#[test]
fn test_advance_text_matrix_horizontal() {
    let mut gs = GraphicsState::new();
    gs.text_wmode = 0;
    gs.text_matrix = Matrix {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 100.0,
        f: 200.0,
    };
    let (de, df) = gs.advance_text_matrix(15.0);
    assert_eq!(de, 15.0);
    assert_eq!(df, 0.0);
    assert_eq!(gs.text_matrix.e, 115.0);
    assert_eq!(gs.text_matrix.f, 200.0);
}

/// In vertical mode the displacement multiplies `(c, d)` instead of
/// `(a, b)` per ISO 32000-1 §9.4.4. With an identity Tm `c = 0`, `d = 1`,
/// the cursor moves only in y.
#[test]
fn test_advance_text_matrix_vertical() {
    let mut gs = GraphicsState::new();
    gs.text_wmode = 1;
    gs.text_matrix = Matrix {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 100.0,
        f: 200.0,
    };
    let (de, df) = gs.advance_text_matrix(-12.0);
    assert_eq!(de, 0.0);
    assert_eq!(df, -12.0);
    assert_eq!(gs.text_matrix.e, 100.0);
    assert_eq!(gs.text_matrix.f, 188.0);
}

/// Sanity: a 90° rotation Tm in horizontal mode and the same `Tm` in
/// vertical mode produce different deltas. This is the math that
/// guarantees the rasterizer + extractor lay glyphs out along the
/// correct axis when the CTM is itself rotated (e.g., a label that
/// uses CTM rotation to stand text up vertically — that case must NOT
/// be conflated with WMode 1, which is a font-level signal).
#[test]
fn test_advance_text_matrix_rotated_matrix() {
    let rotated = Matrix {
        a: 0.0,
        b: 1.0,
        c: -1.0,
        d: 0.0,
        e: 0.0,
        f: 0.0,
    };
    let mut h = GraphicsState::new();
    h.text_wmode = 0;
    h.text_matrix = rotated;
    let (he, hf) = h.advance_text_matrix(10.0);
    assert_eq!((he, hf), (0.0, 10.0));

    let mut v = GraphicsState::new();
    v.text_wmode = 1;
    v.text_matrix = rotated;
    let (ve, vf) = v.advance_text_matrix(10.0);
    assert_eq!((ve, vf), (-10.0, 0.0));
}

#[test]
fn test_graphics_state_new() {
    let state = GraphicsState::new();
    assert_eq!(state.font_size, 12.0);
    assert_eq!(state.horizontal_scaling, 100.0);
    assert_eq!(state.char_space, 0.0);
    assert_eq!(state.word_space, 0.0);
    assert_eq!(state.leading, 0.0);
    assert!(state.font_name.is_none());
}

#[test]
fn test_graphics_state_default() {
    let state = GraphicsState::default();
    assert_eq!(state.font_size, 12.0);
}

#[test]
fn test_graphics_state_stack_new() {
    let stack = GraphicsStateStack::new();
    assert_eq!(stack.depth(), 1);
    assert_eq!(stack.current().font_size, 12.0);
}

#[test]
fn test_graphics_state_stack_save_restore() {
    let mut stack = GraphicsStateStack::new();

    // Modify current state
    stack.current_mut().font_size = 14.0;
    assert_eq!(stack.current().font_size, 14.0);

    // Save state
    stack.save();
    assert_eq!(stack.depth(), 2);
    assert_eq!(stack.current().font_size, 14.0);

    // Modify again
    stack.current_mut().font_size = 16.0;
    assert_eq!(stack.current().font_size, 16.0);

    // Restore
    stack.restore();
    assert_eq!(stack.depth(), 1);
    assert_eq!(stack.current().font_size, 14.0);
}

#[test]
fn test_graphics_state_stack_restore_limit() {
    let mut stack = GraphicsStateStack::new();
    assert_eq!(stack.depth(), 1);

    // Try to restore when only one state exists
    stack.restore();
    assert_eq!(stack.depth(), 1); // Should still have one state

    // Save and restore multiple times
    stack.save();
    stack.save();
    stack.save();
    assert_eq!(stack.depth(), 4);

    stack.restore();
    stack.restore();
    stack.restore();
    assert_eq!(stack.depth(), 1);

    // One more restore should have no effect
    stack.restore();
    assert_eq!(stack.depth(), 1);
}

#[test]
fn test_graphics_state_color() {
    let mut state = GraphicsState::new();
    assert_eq!(state.fill_color_rgb, (0.0, 0.0, 0.0));
    assert_eq!(state.stroke_color_rgb, (0.0, 0.0, 0.0));

    state.fill_color_rgb = (1.0, 0.0, 0.0);
    state.stroke_color_rgb = (0.0, 1.0, 0.0);

    assert_eq!(state.fill_color_rgb, (1.0, 0.0, 0.0));
    assert_eq!(state.stroke_color_rgb, (0.0, 1.0, 0.0));
}

#[test]
fn test_graphics_state_clone() {
    let mut state1 = GraphicsState::new();
    state1.font_size = 14.0;

    let state2 = state1.clone();
    assert_eq!(state2.font_size, 14.0);
}

#[test]
fn test_matrix_transform_origin() {
    let m = Matrix::identity();
    let p = m.transform_point(0.0, 0.0);
    assert_eq!(p.x, 0.0);
    assert_eq!(p.y, 0.0);
}

#[test]
fn test_matrix_default() {
    let m = Matrix::default();
    assert_eq!(m.a, 1.0);
    assert_eq!(m.d, 1.0);
}

#[test]
fn graphics_state_default_overprint_is_off() {
    // ISO 32000-1 Table 128: OP/op default false, OPM default 0.
    let gs = GraphicsState::default();
    assert!(!gs.fill_overprint);
    assert!(!gs.stroke_overprint);
    assert_eq!(gs.overprint_mode, 0);
}

#[test]
fn graphics_state_overprint_survives_save_restore() {
    let mut stack = GraphicsStateStack::new();
    stack.current_mut().fill_overprint = true;
    stack.current_mut().stroke_overprint = true;
    stack.current_mut().overprint_mode = 1;

    stack.save();
    stack.current_mut().fill_overprint = false;
    stack.current_mut().stroke_overprint = false;
    stack.current_mut().overprint_mode = 0;

    stack.restore();
    assert!(stack.current().fill_overprint);
    assert!(stack.current().stroke_overprint);
    assert_eq!(stack.current().overprint_mode, 1);
}

/// ISO 32000-1:2008 §8.4.3.6 and Table 56 (`docs/spec/pdf.md:9038`, `:9068`)
/// — an odd-length dash array is *cycled*, which is exactly concatenating it
/// with itself, because the on/off roles swap on each pass.
#[test]
fn test_odd_dash_array_is_doubled() {
    let mut gs = GraphicsState::default();

    // Table 56 spells this one out: "[ 3 ] 0 — 3 units on, 3 units off, ...".
    gs.set_dash_pattern(&[3.0], 0.0);
    assert_eq!(gs.dash_pattern, (vec![3.0, 3.0], 0.0));

    // `[2 1 3]` is 2 on, 1 off, 3 on, 2 off, 1 on, 3 off.
    gs.set_dash_pattern(&[2.0, 1.0, 3.0], 0.0);
    assert_eq!(gs.dash_pattern, (vec![2.0, 1.0, 3.0, 2.0, 1.0, 3.0], 0.0));
}

#[test]
fn test_even_dash_array_is_recorded_unchanged() {
    // The counter-case: doubling an even array would halve every dash's
    // period, so this must stay byte-identical.
    let mut gs = GraphicsState::default();
    gs.set_dash_pattern(&[3.0, 3.0], 0.0);
    assert_eq!(gs.dash_pattern, (vec![3.0, 3.0], 0.0));

    gs.set_dash_pattern(&[2.0, 1.0], 4.0);
    assert_eq!(gs.dash_pattern, (vec![2.0, 1.0], 4.0));
}

#[test]
fn doubling_an_odd_array_is_idempotent_in_effect() {
    // `[3]` and `[3 3]` denote the same pattern, so they must record the
    // same state. This is the property the renderer relies on.
    let mut odd = GraphicsState::default();
    let mut even = GraphicsState::default();
    odd.set_dash_pattern(&[3.0], 1.5);
    even.set_dash_pattern(&[3.0, 3.0], 1.5);
    assert_eq!(odd.dash_pattern, even.dash_pattern);
}

#[test]
fn test_empty_dash_array_stays_empty() {
    // Table 56: "[ ] 0 — No dash; solid, unbroken lines." Zero is even, so
    // the normalisation must not invent a cycle here.
    let mut gs = GraphicsState::default();
    gs.set_dash_pattern(&[], 0.0);
    assert_eq!(gs.dash_pattern, (Vec::new(), 0.0));
}

#[test]
fn test_phase_is_recorded_verbatim() {
    // §8.4.3.6: the phase is a distance into the pattern and is not scaled
    // by the doubling. Table 56's "[ 2 ] 1" is 1 on, 2 off, 2 on, 2 off.
    let mut gs = GraphicsState::default();
    gs.set_dash_pattern(&[2.0], 1.0);
    assert_eq!(gs.dash_pattern, (vec![2.0, 2.0], 1.0));
}
