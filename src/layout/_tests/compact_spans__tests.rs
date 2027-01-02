use super::*;

fn span(text: &str, font: &str, widths: Vec<f32>, offsets: Vec<f32>) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_name: font.to_string(),
        char_widths: widths,
        char_x_offsets: offsets,
        bbox: Rect::new(1.5, -2.25, 30.0, 12.0),
        font_size: 10.5,
        font_weight: FontWeight::Bold,
        is_italic: true,
        is_monospace: true,
        color: Color::new(0.25, 0.5, 0.75),
        mcid: Some(7),
        sequence: 99,
        bdc_seq: 3,
        split_boundary_before: true,
        offset_semantic: true,
        char_spacing: 0.5,
        word_spacing: 1.5,
        horizontal_scaling: 90.0,
        primary_detected: true,
        heading_level: Some(2),
        rotation_degrees: -90.0,
        bidi_settled: true,
        wmode: 1,
        render_mode: 3,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: -1.0,
        rtl_draw_logical: true,
        visual_order: true,
        mirrored: true,
        page_rotation_applied: 180,
        ..Default::default()
    }
}

/// Every field comes back as it went in, including empty runs, runs with
/// no widths, repeated fonts, multi-byte text, and floats whose exact bits
/// matter.
#[test]
fn test_spans_held_flat_come_back_with_every_field_unchanged() {
    let spans = vec![
        span("", "A", vec![], vec![]),
        span("héllo wörld", "A", vec![1.0, -0.0, f32::MIN_POSITIVE], vec![0.5]),
        span("次", "Bold, Name", vec![f32::NAN], vec![]),
        span("x", "A", vec![], vec![f32::INFINITY, 2.0]),
        TextSpan {
            snap_shift: 3.92,
            drawn_parts: Vec::new(),
            past_pen: Vec::new(),
            ..span("2", "A", vec![], vec![])
        },
        TextSpan {
            drawn_parts: vec![
                crate::model::text::DrawnPart {
                    rect: Rect::new(10.0, 700.0, 6.0, 9.0),
                    font_size: 9.0,
                },
                crate::model::text::DrawnPart {
                    rect: Rect::new(16.0, 705.9, 4.2, 7.56),
                    font_size: -0.0,
                },
            ],
            past_pen: vec![
                Rect::new(1.5, -0.0, 7.0, 9.0),
                Rect::new(3.0, 4.0, 5.0, 6.0),
            ],
            ..span("Q3", "A", vec![], vec![])
        },
        TextSpan::default(),
    ];
    let expected = spans.clone();
    let back = CompactSpans::of(spans).expect("fits").into_spans();
    assert_eq!(format!("{back:?}"), format!("{expected:?}"));
    for (a, b) in back.iter().zip(&expected) {
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a.char_widths), bits(&b.char_widths));
        assert_eq!(bits(&a.char_x_offsets), bits(&b.char_x_offsets));
        assert_eq!(a.bbox.y.to_bits(), b.bbox.y.to_bits());
        assert_eq!(a.snap_shift.to_bits(), b.snap_shift.to_bits());
    }
}

/// A long page's runs share what repeats: its few styles and its few
/// glyph widths each take far less than a copy per run and per glyph.
#[test]
fn test_a_page_holds_its_repeated_styles_and_widths_once() {
    let widths = [5.5f32, 3.25, 7.0, 2.75];
    let spans: Vec<TextSpan> = (0..1000)
        .map(|i| {
            let mut run =
                span("a", "First", (0..20).map(|g| widths[(i + g) % 4]).collect(), vec![]);
            run.sequence = i;
            run.char_spacing = i as f32 * 0.001;
            run.bbox = Rect::new(i as f32, 0.0, 10.0, 10.0);
            run
        })
        .collect();
    let expected = spans.clone();
    let held = CompactSpans::of(spans).expect("fits");
    // A run's own place and spacing, one byte of text, and a byte per
    // glyph's width, with little over for the page's tables.
    let most = 1000 * (96 + 1) + 20_000 + 512;
    assert!(held.bytes() <= most, "{} bytes, at most {most}", held.bytes());
    assert_eq!(format!("{:?}", held.into_spans()), format!("{expected:?}"));
}

/// Values equal to each other but of different bits stay what they were,
/// in widths and in styles, however many distinct widths a page has.
#[test]
fn test_values_held_once_keep_their_exact_bits() {
    for distinct in [1usize, 256, 257, 65_536, 65_537] {
        let mut widths: Vec<f32> = (0..distinct).map(|i| i as f32 * 0.5).collect();
        widths.extend([
            -0.0,
            0.0,
            f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::INFINITY,
        ]);
        let mut styled_a = span("a", "F", vec![], vec![1.0, -0.0]);
        let mut styled_b = styled_a.clone();
        styled_a.color = Color::new(0.0, 0.0, 0.0);
        styled_b.color = Color::new(-0.0, 0.0, 0.0);
        styled_a.font_size = 0.0;
        styled_b.font_size = -0.0;
        let spans = vec![
            span("x", "F", widths.clone(), vec![]),
            styled_a,
            styled_b,
            span("y", "F", vec![f32::from_bits(0x7fc0_0002)], widths.clone()),
        ];
        let expected = spans.clone();
        let back = CompactSpans::of(spans).expect("fits").into_spans();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for (a, b) in back.iter().zip(&expected) {
            assert_eq!(bits(&a.char_widths), bits(&b.char_widths), "{distinct}");
            assert_eq!(bits(&a.char_x_offsets), bits(&b.char_x_offsets), "{distinct}");
            assert_eq!(a.font_size.to_bits(), b.font_size.to_bits());
            assert_eq!(a.color.r.to_bits(), b.color.r.to_bits());
        }
    }
}

/// Values chosen to land in one slot of the table cost a bounded number
/// of steps, and come back as they went in.
#[test]
fn test_widths_chosen_to_collide_cost_bounded_work() {
    // The inverse of the table's multiplier: `i * INVERSE` hashes to `i`,
    // so every small `i` lands in the table's first slot.
    const INVERSE: u32 = 0x0E8B_2F51;
    assert_eq!(INVERSE.wrapping_mul(0x9E37_79B1), 1);
    let widths: Vec<f32> = (1..60_000u32)
        .map(|i| f32::from_bits(i.wrapping_mul(INVERSE)))
        .collect();
    let held = Floats::of(widths.clone());
    assert!(matches!(held, Floats::Whole(_)), "the table gave up");
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&held.slice(0, widths.len())), bits(&widths));
}

/// A page's font name is kept once however many runs use it.
#[test]
fn test_a_page_keeps_each_font_name_once() {
    let spans: Vec<TextSpan> = (0..1000)
        .map(|i| span("a", if i % 2 == 0 { "First" } else { "Second" }, vec![1.0], vec![]))
        .collect();
    let held = CompactSpans::of(spans).expect("fits");
    assert_eq!(held.fonts.len(), 2);
    assert_eq!(held.runs(), 1000);
}
