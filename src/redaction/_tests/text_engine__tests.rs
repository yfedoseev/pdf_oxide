use super::*;
use crate::redaction::region::{RedactionRegion, RegionSet, DEFAULT_EDGE_PADDING};

/// Fixed-pitch stub: every code is 500/1000 em wide, simple 1-byte.
struct Stub;
impl FontMetrics for Stub {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        500.0
    }
}

/// Composite-font stub: reports every font as non-simple.
struct CompositeStub;
impl FontMetrics for CompositeStub {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        500.0
    }
    fn is_simple(&self, _f: &str) -> bool {
        false
    }
}

/// Identity-H stub: full-em (1000) glyphs, 2-byte codes (CID = code),
/// prunable, never a word space, odd-length shows refused — mirroring
/// `FontInfoMetrics`'s real Identity-H behaviour so the engine's
/// multi-byte pruning is testable in isolation.
struct IdentityHStub;
impl FontMetrics for IdentityHStub {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        1000.0
    }
    fn is_simple(&self, _f: &str) -> bool {
        false
    }
    fn can_prune(&self, _f: &str) -> bool {
        true
    }
    fn decode(&self, _f: &str, s: &[u8]) -> Vec<(u32, Vec<u8>)> {
        s.as_chunks::<2>()
            .0
            .iter()
            .map(|p| (u32::from(u16::from_be_bytes([p[0], p[1]])), p.to_vec()))
            .collect()
    }
    fn is_word_space(&self, _f: &str, _c: u32, _w: usize) -> bool {
        false
    }
    fn redaction_safe_show(&self, _f: &str, bytes: &[u8]) -> bool {
        bytes.len().is_multiple_of(2)
    }
}

fn regions(x0: f32, y0: f32, x1: f32, y1: f32) -> RegionSet {
    let mut rs = RegionSet::new(0);
    rs.push(RedactionRegion::from_rect(x0, y0, x1, y1, None));
    rs
}

/// Build `BT /F1 10 Tf <tm> Tm (text) Tj ET`.
fn doc(tm: [f32; 6], text: &[u8]) -> Vec<Operator> {
    vec![
        Operator::BeginText,
        Operator::Tf {
            font: "F1".into(),
            size: 10.0,
        },
        Operator::Tm {
            a: tm[0],
            b: tm[1],
            c: tm[2],
            d: tm[3],
            e: tm[4],
            f: tm[5],
        },
        Operator::Tj {
            text: text.to_vec(),
        },
        Operator::EndText,
    ]
}

fn tj_text(ops: &[Operator]) -> Vec<Vec<u8>> {
    ops.iter()
        .filter_map(|o| match o {
            Operator::Tj { text } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

/// A stream nesting more saves than the graphics-state bound flags the
/// result when regions exist — glyph positions after it may differ from
/// a reader's — and not when there is nothing to redact.
#[test]
fn test_saves_past_the_bound_flag_the_result_for_refusal() {
    let mut ops = vec![Operator::SaveState; crate::content::graphics_state::MAX_SAVE_DEPTH + 10];
    ops.extend(doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"SECRET"));
    let r = regions(90.0, 95.0, 140.0, 115.0);
    assert!(redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub).state_overflowed);
    let none = RegionSet::new(0);
    assert!(!redact_text_stream(&ops, &none, DEFAULT_EDGE_PADDING, &Stub).state_overflowed);
    // Within the bound nothing is flagged.
    let shallow = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"SECRET");
    assert!(!redact_text_stream(&shallow, &r, DEFAULT_EDGE_PADDING, &Stub).state_overflowed);
}

#[test]
fn text_fully_in_region_is_removed_no_offset() {
    // 10pt font at (100,100); "SECRET" each glyph 5pt wide → x 100..130.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"SECRET");
    let r = regions(90.0, 95.0, 140.0, 115.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out.glyphs_removed, 6);
    // No Tj survives, no compensating offset/TJ emitted.
    assert!(tj_text(&out.operators).is_empty());
    assert!(!out
        .operators
        .iter()
        .any(|o| matches!(o, Operator::TJ { .. })));
    // BT/ET/Tf/Tm structure preserved.
    assert!(matches!(out.operators.first(), Some(Operator::BeginText)));
    assert!(matches!(out.operators.last(), Some(Operator::EndText)));
}

#[test]
fn text_fully_outside_is_untouched() {
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"PUBLIC");
    let r = regions(0.0, 0.0, 10.0, 10.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out.glyphs_removed, 0);
    assert_eq!(tj_text(&out.operators), vec![b"PUBLIC".to_vec()]);
}

#[test]
fn straddle_splits_and_reanchors_absolutely() {
    // "PUBxSECRET" at 10pt, each glyph 5pt: P[100,105] U[105,110]
    // B[110,115] x[115,120] … Region starts at x=120 (padded left
    // 119.5) so B clearly survives and x onward is removed.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"PUBxSECRET");
    let r = regions(120.0, 95.0, 400.0, 115.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
    assert!(out.glyphs_removed >= 7, "removed={}", out.glyphs_removed);
    let surv = tj_text(&out.operators);
    assert_eq!(surv, vec![b"PUB".to_vec()]);
    // The surviving run is preceded by an absolute Tm anchored at the
    // first glyph's position (x=100), not a relative offset.
    let tm = out
        .operators
        .iter()
        .find_map(|o| match o {
            Operator::Tm { e, f, .. } => Some((*e, *f)),
            _ => None,
        })
        .unwrap();
    assert!((tm.0 - 100.0).abs() < 1e-3 && (tm.1 - 100.0).abs() < 1e-3);
}

#[test]
fn identity_h_middle_cid_removed_others_survive() {
    // Identity-H: three 2-byte CIDs (1, 2, 3) → bytes 00 01 00 02 00 03.
    // Full-em glyphs at 10pt from (100,100): CID1 [100,110], CID2
    // [110,120], CID3 [120,130]. A tight region inside CID2 must remove
    // exactly that CID's two bytes and keep CID1 and CID3 intact.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], &[0, 1, 0, 2, 0, 3]);
    let r = regions(113.0, 95.0, 117.0, 115.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &IdentityHStub);
    assert!(!out.unsupported_font, "Identity-H must be prunable, not refused");
    assert_eq!(out.glyphs_removed, 1, "only the middle CID is in the region");
    // CID1 and CID3 survive as their original 2-byte codes, in order.
    assert_eq!(tj_text(&out.operators), vec![vec![0u8, 1], vec![0u8, 3]]);
}

#[test]
fn identity_h_fully_covered_run_removed() {
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], &[0, 1, 0, 2, 0, 3]);
    let r = regions(90.0, 95.0, 140.0, 115.0); // covers all three CIDs
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &IdentityHStub);
    assert!(!out.unsupported_font);
    assert_eq!(out.glyphs_removed, 3);
    assert!(tj_text(&out.operators).is_empty(), "no target bytes may survive");
}

#[test]
fn identity_h_odd_length_show_is_refused_fail_closed() {
    // A malformed 5-byte Identity-H show (not a whole number of 2-byte
    // codes) must be refused rather than mis-decoded — fail closed.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], &[0, 1, 0, 2, 9]);
    let r = regions(90.0, 95.0, 140.0, 115.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &IdentityHStub);
    assert!(out.unsupported_font, "odd-length Identity-H show must refuse");
    // The original (unredacted) show is emitted unchanged; the caller
    // discards the whole result on refusal, so nothing is persisted.
    assert_eq!(tj_text(&out.operators), vec![vec![0u8, 1, 0, 2, 9]]);
}

#[test]
fn ctm_scaled_block_still_caught_no_under_redaction() {
    // Regression for §9 risk 1: text drawn under `q 10 0 0 10 0 0 cm`
    // at text (10,10) → page (100,100). A page-space region at
    // 90..200 must still remove it.
    let mut ops = vec![
        Operator::SaveState,
        Operator::Cm {
            a: 10.0,
            b: 0.0,
            c: 0.0,
            d: 10.0,
            e: 0.0,
            f: 0.0,
        },
    ];
    ops.extend(doc([1.0, 0.0, 0.0, 1.0, 10.0, 10.0], b"HIDE"));
    ops.push(Operator::RestoreState);
    let r = regions(90.0, 90.0, 300.0, 300.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out.glyphs_removed, 4);
    assert!(tj_text(&out.operators).is_empty());
    // q/Q preserved (stack balance).
    assert!(matches!(out.operators.first(), Some(Operator::SaveState)));
    assert!(matches!(out.operators.last(), Some(Operator::RestoreState)));
}

#[test]
fn tj_array_with_offsets_redacted_drops_deltas() {
    // [(AB) -200 (CD)] TJ at (100,100). Region covers everything.
    let ops = vec![
        Operator::BeginText,
        Operator::Tf {
            font: "F1".into(),
            size: 10.0,
        },
        Operator::Tm {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 100.0,
            f: 100.0,
        },
        Operator::TJ {
            array: vec![
                TextElement::String(b"AB".to_vec()),
                TextElement::Offset(-200.0),
                TextElement::String(b"CD".to_vec()),
            ],
        },
        Operator::EndText,
    ];
    let r = regions(90.0, 95.0, 300.0, 115.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out.glyphs_removed, 4);
    // No TJ survives → no residual offset array that could encode
    // removed-glyph advances (G2).
    assert!(!out
        .operators
        .iter()
        .any(|o| matches!(o, Operator::TJ { .. })));
    assert!(tj_text(&out.operators).is_empty());
}

#[test]
fn untouched_tj_array_emitted_byte_identical() {
    let ops = vec![
        Operator::BeginText,
        Operator::Tf {
            font: "F1".into(),
            size: 10.0,
        },
        Operator::Tm {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 100.0,
            f: 100.0,
        },
        Operator::TJ {
            array: vec![
                TextElement::String(b"AB".to_vec()),
                TextElement::Offset(-200.0),
                TextElement::String(b"CD".to_vec()),
            ],
        },
        Operator::EndText,
    ];
    let r = regions(0.0, 0.0, 5.0, 5.0); // far away
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out.glyphs_removed, 0);
    // Original TJ preserved verbatim.
    let tj = out
        .operators
        .iter()
        .filter(|o| matches!(o, Operator::TJ { .. }))
        .count();
    assert_eq!(tj, 1);
}

#[test]
fn composite_font_with_regions_refuses_and_keeps_original() {
    // Fail-closed (§9 risk 6): a Type0/composite font we cannot
    // reliably decode must NOT be silently passed through as redacted.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"SECRET");
    let r = regions(0.0, 0.0, 1000.0, 1000.0);
    let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &CompositeStub);
    assert!(out.unsupported_font, "must flag refusal");
    assert_eq!(out.glyphs_removed, 0);
    // Original show emitted unchanged (caller discards on refusal).
    assert_eq!(tj_text(&out.operators), vec![b"SECRET".to_vec()]);
}

#[test]
fn composite_font_without_regions_is_not_a_refusal() {
    // No regions ⇒ nothing to redact ⇒ no refusal even for Type0.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"hello");
    let out = redact_text_stream(&ops, &RegionSet::new(0), DEFAULT_EDGE_PADDING, &CompositeStub);
    assert!(!out.unsupported_font);
    assert_eq!(tj_text(&out.operators), vec![b"hello".to_vec()]);
}

#[test]
fn empty_and_no_region_are_safe() {
    let out = redact_text_stream(&[], &RegionSet::new(0), DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out, TextEngineResult::default());
    let ops = doc([1.0, 0.0, 0.0, 1.0, 10.0, 10.0], b"abc");
    let out = redact_text_stream(&ops, &RegionSet::new(0), DEFAULT_EDGE_PADDING, &Stub);
    assert_eq!(out.glyphs_removed, 0);
    assert_eq!(tj_text(&out.operators), vec![b"abc".to_vec()]);
}

#[test]
fn text_rendering_matrix_matches_spec_9_4_4() {
    // Tfs=12 Th=1 Trise=0, Tm=translate(50,60), CTM=identity.
    // A glyph-space point (0,0) → page (50,60); (1,0) → (62,60)
    // because x scales by Tfs·Th=12.
    let trm = text_rendering_matrix(
        12.0,
        1.0,
        0.0,
        &Matrix {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 50.0,
            f: 60.0,
        },
        &Matrix::identity(),
    );
    let o = trm.transform_point(0.0, 0.0);
    let x1 = trm.transform_point(1.0, 0.0);
    assert!((o.x - 50.0).abs() < 1e-3 && (o.y - 60.0).abs() < 1e-3);
    assert!((x1.x - 62.0).abs() < 1e-3 && (x1.y - 60.0).abs() < 1e-3);
}

#[test]
fn unbalanced_q_and_malformed_do_not_panic() {
    // Adversarial: stray Q, Tj before BT, no font set.
    let ops = vec![
        Operator::RestoreState,
        Operator::Tj {
            text: b"x".to_vec(),
        },
        Operator::RestoreState,
    ];
    let r = regions(0.0, 0.0, 1000.0, 1000.0);
    let _ = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
}

// ========================================================================
// Word-space eligibility is a property of the code, not the font
// ========================================================================

/// A `FontMetrics` that answers only what these tests ask, so the default
/// `is_word_space` is the thing under test.
struct PlainMetrics;
impl FontMetrics for PlainMetrics {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        500.0
    }
}

/// ISO 32000-1:2008 §9.3.3, both halves of it.
/// A glyph whose ink the font cannot give keeps its whole envelope: a
/// region that reaches only its top or its bottom edge still takes it.
#[test]
fn test_a_region_at_the_edge_of_the_envelope_takes_the_glyph() {
    // 10 pt at baseline 100: the envelope runs from 97 to 110.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"S");
    for (y0, y1) in [(109.6, 112.0), (94.0, 97.4)] {
        let r = regions(100.0, y0, 105.0, y1);
        let out = redact_text_stream(&ops, &r, DEFAULT_EDGE_PADDING, &Stub);
        assert_eq!(out.glyphs_removed, 1, "region {y0}..{y1}");
    }
}

/// Stub whose glyphs are inked from the baseline to 0.7 em.
struct InkStub;
impl FontMetrics for InkStub {
    fn width(&self, _f: &str, _c: u32) -> f32 {
        500.0
    }
    fn ink_extent(&self, _f: &str, _c: u32) -> Option<(f32, f32)> {
        Some((0.0, 0.7))
    }
}

/// A glyph whose ink is known is boxed by it: a region above the ink
/// leaves it, a region over the top of the ink takes it, and a stroked
/// glyph, inked past its outline, keeps the whole envelope.
#[test]
fn test_a_glyph_box_follows_its_ink_and_a_stroked_glyph_keeps_the_envelope() {
    // 10 pt at baseline 100: ink from 100 to 107, envelope 97 to 110.
    let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"S");
    let above = regions(100.0, 108.0, 105.0, 112.0);
    let out = redact_text_stream(&ops, &above, DEFAULT_EDGE_PADDING, &InkStub);
    assert_eq!(out.glyphs_removed, 0, "the region is clear of the ink");
    let over_top = regions(100.0, 106.8, 105.0, 112.0);
    let out = redact_text_stream(&ops, &over_top, DEFAULT_EDGE_PADDING, &InkStub);
    assert_eq!(out.glyphs_removed, 1, "the region covers the top of the ink");
    let mut stroked = vec![Operator::Tr { render: 2 }];
    stroked.extend(ops.iter().cloned());
    let out = redact_text_stream(&stroked, &above, DEFAULT_EDGE_PADDING, &InkStub);
    assert_eq!(out.glyphs_removed, 1, "a stroked glyph keeps the envelope");
    // `Q` restores the stroking mode a `q ... Q` pair changed.
    let mut restored = vec![
        Operator::Tr { render: 1 },
        Operator::SaveState,
        Operator::Tr { render: 0 },
        Operator::RestoreState,
    ];
    restored.extend(ops.iter().cloned());
    let out = redact_text_stream(&restored, &above, DEFAULT_EDGE_PADDING, &InkStub);
    assert_eq!(out.glyphs_removed, 1, "the restored mode strokes");
}

/// Invisible text (render mode 3) and clip-only text (7) paint no ink,
/// yet their text is there to extract: such a glyph keeps its whole
/// envelope, however its outline is inked.
#[test]
fn test_invisible_and_clipping_text_keep_the_envelope() {
    // 10 pt at baseline 100: ink from 100 to 107, envelope 97 to 110.
    let above_ink = regions(100.0, 108.0, 105.0, 112.0);
    for mode in [3u8, 7] {
        let mut ops = vec![Operator::Tr { render: mode }];
        ops.extend(doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], b"S"));
        let out = redact_text_stream(&ops, &above_ink, DEFAULT_EDGE_PADDING, &InkStub);
        assert_eq!(out.glyphs_removed, 1, "render mode {mode}");
    }
}

/// A glyph whose text-rendering matrix overflows has no finite box.
#[test]
fn test_an_overflowing_matrix_gives_a_box_that_is_not_finite() {
    let big = 1.0e38_f32;
    let tm = Matrix {
        a: big,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 100.0,
        f: 700.0,
    };
    let trm = text_rendering_matrix(big, 1.0, 0.0, &tm, &Matrix::identity());
    let b = glyph_box(0.5, 1.0, 1.0, -0.3, &trm);
    let finite = [b.x, b.y, b.width, b.height].iter().all(|v| v.is_finite());
    assert!(!finite, "{b:?}");
}

#[test]
fn word_space_applies_to_a_single_byte_code_32() {
    assert!(PlainMetrics.is_word_space("F1", 32, 1));
}

/// The half a font-name proxy cannot express: a code whose *value* is 32
/// but which consumed two bytes is a CID, not a space. Under Identity-H
/// that is CID 32, an arbitrary glyph.
#[test]
fn test_two_byte_code_of_value_32_is_not_a_word_space() {
    assert!(!PlainMetrics.is_word_space("F1", 32, 2));
}

/// And the other direction, which is what makes the parameter necessary
/// rather than merely tidier: a font whose codespace mixes one- and
/// two-byte ranges has both kinds at once, so the same font must answer
/// differently for two of its own codes. No test on the font can.
#[test]
fn one_font_can_have_eligible_and_ineligible_codes() {
    let mixed = "GBK-EUC-H";
    assert!(
        PlainMetrics.is_word_space(mixed, 32, 1),
        "the single-byte 32 of a mixed codespace is a word space"
    );
    assert!(
        !PlainMetrics.is_word_space(mixed, 32, 2),
        "a two-byte code of the same value in the same font is not"
    );
}

/// Nothing else is a word space, whatever its width.
#[test]
fn no_other_code_is_a_word_space() {
    for code in [0u32, 9, 10, 31, 33, 65, 160, 0x3000, 0x20AC] {
        assert!(!PlainMetrics.is_word_space("F1", code, 1), "code {code}");
        assert!(!PlainMetrics.is_word_space("F1", code, 2), "code {code}");
    }
    // A zero-width code cannot be a single-byte code at all.
    assert!(!PlainMetrics.is_word_space("F1", 32, 0));
}

/// Text shown outside a text object after a `Q` is where it was at the `q`, and
/// it is written with that place: a reader need not know what `Q` brings back.
#[test]
fn test_text_after_q_is_judged_and_placed_where_it_was_before_it() {
    let tm = |x: f32, y: f32| Operator::Tm {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: x,
        f: y,
    };
    let show = |text: &[u8]| Operator::Tj {
        text: text.to_vec(),
    };
    let font = Operator::Tf {
        font: "F1".into(),
        size: 10.0,
    };
    let moved = [
        Operator::BeginText,
        tm(100.0, 100.0),
        show(b"AB"),
        Operator::EndText,
    ];
    let mut ops = vec![font, tm(100.0, 700.0), Operator::SaveState];
    ops.extend(moved.iter().cloned());
    ops.extend([Operator::RestoreState, show(b"CD")]);
    let redacted = |region: RegionSet| {
        let out = redact_text_stream(&ops, &region, DEFAULT_EDGE_PADDING, &Stub);
        (out.glyphs_removed, format!("{:?}", out.operators))
    };
    let kept = |after: &[Operator]| {
        let mut kept = ops[..ops.len() - 1].to_vec();
        kept.extend(after.iter().cloned());
        format!("{kept:?}")
    };
    let elsewhere = regions(400.0, 400.0, 500.0, 500.0);
    assert_eq!(redacted(elsewhere), (0, kept(&[tm(100.0, 700.0), show(b"CD")])));
    assert_eq!(redacted(regions(90.0, 690.0, 200.0, 720.0)), (2, kept(&[])));
}

/// Every second glyph stands in the region: the text left of a show is as many runs as
/// it has glyphs, and a stream has no room for more than half a million of them.
#[test]
fn test_text_that_falls_into_too_many_runs_is_told() {
    /// Code 1 is drawn over the whole page, and code 2 where it stands.
    struct Alternating;
    impl FontMetrics for Alternating {
        fn width(&self, _f: &str, _c: u32) -> f32 {
            0.0
        }
        fn drawn_box(&self, _f: &str, code: u32) -> Option<[f32; 4]> {
            (code == 1).then_some([-10_000.0, -10_000.0, 10_000.0, 10_000.0])
        }
    }
    let r = regions(0.0, 0.0, 10.0, 10.0);
    let falls_apart = |pairs: usize| {
        let ops = doc([1.0, 0.0, 0.0, 1.0, 100.0, 100.0], &[1, 2].repeat(pairs));
        // Two shows, which are counted together.
        let ops = [ops.clone(), ops].concat();
        redact_visible_text(&ops, (&[], Wholes::Written), &r, 0.0, &Alternating).falls_apart
    };
    assert!(!falls_apart(MAX_RUNS_LEFT / 2));
    assert!(falls_apart(MAX_RUNS_LEFT / 2 + 1));
}
