use super::*;

/// A span at a given baseline and left edge, with a width.
fn seam_span(text: &str, x: f32, y: f32, width: f32, font_size: f32) -> TextSpan {
    TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        text: text.to_string(),
        bbox: crate::geometry::Rect {
            x,
            y,
            width,
            height: font_size,
        },
        font_name: "F1".to_string(),
        font_size,
        font_weight: crate::layout::FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: crate::layout::Color::new(0.0, 0.0, 0.0),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 100.0,
        primary_detected: false,
        artifact_type: None,
        char_widths: Vec::new(),
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    }
}

/// The false joins a scrambled OCR scan offers: one baseline,
/// and the next run starting well to the left of where the last ended.
/// The marker has to survive, and the seam has to become non-empty so that
/// nothing downstream reads string adjacency as page adjacency.
#[test]
fn test_backward_seam_keeps_the_marker_and_separates_the_runs() {
    // A `con` + `and` seam: the next run starts 40 pt left of where the
    // last ended, 0.4 pt lower.
    let prev = seam_span("con\u{00AD}", 315.0, 640.0, 20.0, 10.0);
    let span = seam_span("and ", 295.0, 639.6, 18.0, 10.0);
    let mut text = String::from("ducted the\ncon\u{00AD}");

    let consumed = PdfDocument::apply_soft_hyphen_seam(&mut text, &prev, &span);

    assert!(!consumed, "the span must be left to the caller's cascade");
    assert!(
        text.ends_with("con\u{00AD} "),
        "the marker was dropped or the seam left empty, so the next run will \
             glue to it and invent a word: {text:?}"
    );
}

/// The counter-case at the same seam: a real line wrap, one line down and
/// back to the left margin. Both halves join and the marker goes.
#[test]
fn test_line_wrap_closes_and_consumes_the_span() {
    let prev = seam_span("admini\u{00AD}", 430.0, 700.0, 30.0, 10.0);
    let span = seam_span("stration", 72.0, 686.0, 38.0, 10.0);
    let mut text = String::from("the admini\u{00AD}");

    let consumed = PdfDocument::apply_soft_hyphen_seam(&mut text, &prev, &span);

    assert!(consumed, "a wrap writes the span itself");
    assert!(text.contains("administration"), "a genuine wrap was left broken: {text:?}");
}

/// Contiguous glyphs on one line — a word the file split into two runs.
/// Left untouched for the existing rule, which already closes it.
#[test]
fn test_contiguous_runs_are_left_to_the_existing_rule() {
    let prev = seam_span("recon\u{00AD}", 72.0, 700.0, 28.0, 10.0);
    let span = seam_span("struction", 100.0, 700.0, 42.0, 10.0);
    let mut text = String::from("recon\u{00AD}");

    let consumed = PdfDocument::apply_soft_hyphen_seam(&mut text, &prev, &span);

    assert!(!consumed);
    assert_eq!(
        text, "recon\u{00AD}",
        "an empty seam between contiguous glyphs must stay empty: {text:?}"
    );
}

/// The same wrap with the marker on the other side of the break.
///
/// A producer may draw the marker at the start of the continuation line;
/// the span assembler then merges it into the continuation run, so it
/// arrives leading `span` instead of trailing `text`. Same seam, same
/// geometry, same answer.
#[test]
fn test_leading_marker_wrap_closes_and_consumes_the_span() {
    let prev = seam_span("admini", 430.0, 700.0, 30.0, 10.0);
    let span = seam_span("\u{00AD}stration", 72.0, 686.0, 38.0, 10.0);
    let mut text = String::from("the admini\n");

    let consumed = PdfDocument::apply_leading_marker_seam(&mut text, &prev, &span);

    assert!(consumed, "a wrap writes the span itself");
    assert!(
        text.contains("administration"),
        "a wrap whose marker leads the continuation was left broken: {text:?}"
    );
    assert!(!text.contains('\u{00AD}'), "the marker survived a closed wrap: {text:?}");
}

/// The control the closing rule must not swallow: one baseline, no
/// carriage return, so no line ended and the marker is a hyphen the page
/// drew (Annex D Note 5, `docs/spec/pdf.md`:41814).
#[test]
fn test_leading_marker_on_one_baseline_is_not_a_wrap() {
    let prev = seam_span("Mac", 300.0, 700.0, 16.7, 10.0);
    let span = seam_span("\u{00AD}Donald", 319.9, 700.0, 34.9, 10.0);
    let mut text = String::from("Mac");

    assert!(!PdfDocument::apply_leading_marker_seam(&mut text, &prev, &span));
    assert_eq!(text, "Mac", "the seam was rewritten where no line ended: {text:?}");
}

/// The scrambled-scan geometry, from the other side. A scrambled scan can
/// carry hundreds of markers of this shape — a fragment, then an
/// unrelated column — and every one of them must stay refused. Closing
/// them is how `pre` + `The clerk` becomes `preThe`.
#[test]
fn test_leading_marker_across_a_backward_seam_is_refused() {
    let prev = seam_span("pre", 315.0, 640.0, 20.0, 10.0);
    let span = seam_span("\u{00AD}The clerk", 295.0, 639.6, 40.0, 10.0);
    let mut text = String::from("The bill to pre");

    assert!(!PdfDocument::apply_leading_marker_seam(&mut text, &prev, &span));
    assert_eq!(text, "The bill to pre");
}

/// A run that ends in a drawn space has ended its word: a marker leading
/// the next line closes no wrap into it. A no-break space glues its words
/// but ends the one before it all the same.
#[test]
fn test_leading_marker_after_a_drawn_space_is_not_a_seam() {
    for end in [" ", "\u{00A0}"] {
        let prev = seam_span(&format!("keel{end}"), 430.0, 700.0, 30.0, 10.0);
        let span = seam_span("\u{00AD}stration", 72.0, 686.0, 38.0, 10.0);
        let mut text = format!("the keel{end}\n");

        assert!(!PdfDocument::apply_leading_marker_seam(&mut text, &prev, &span));
        assert!(!text.contains("keelstration"), "{text:?}");
    }
}

/// A leading marker with no letter before it is not hyphenation either.
#[test]
fn test_leading_marker_after_a_non_letter_is_not_a_seam() {
    let prev = seam_span("17.", 430.0, 700.0, 12.0, 10.0);
    let span = seam_span("\u{00AD}stration", 72.0, 686.0, 38.0, 10.0);
    let mut text = String::from("page 17.\n");

    assert!(!PdfDocument::apply_leading_marker_seam(&mut text, &prev, &span));
}

/// A marker with no letter after it is a glyph or a misdecoded byte, not
/// hyphenation, and nothing here applies.
#[test]
fn test_marker_before_a_non_letter_is_not_a_seam() {
    let prev = seam_span("re\u{00AD}", 315.0, 640.0, 12.0, 9.9);
    let span = seam_span("42", 281.0, 639.4, 11.0, 9.9);
    let mut text = String::from("re\u{00AD}");

    assert!(!PdfDocument::apply_soft_hyphen_seam(&mut text, &prev, &span));
    assert_eq!(text, "re\u{00AD}");
}

/// The classifier's own boundaries, in em: genuine wraps drop a little
/// over an em of baseline, the false joins stay within about half an em
/// of it either way.
#[test]
fn test_classifier_separates_wraps_from_band_jitter() {
    let em = 10.0;
    assert_eq!(PdfDocument::soft_hyphen_seam(em, 14.0, -30.0), SoftHyphenSeam::Close);
    assert_eq!(PdfDocument::soft_hyphen_seam(em, 0.41, -39.9), SoftHyphenSeam::Keep);
    assert_eq!(PdfDocument::soft_hyphen_seam(em, -2.9, -25.0), SoftHyphenSeam::Keep);
    assert_eq!(
        PdfDocument::soft_hyphen_seam(em, 5.9, -30.0),
        SoftHyphenSeam::Keep,
        "0.59 em is band jitter, not a line advance"
    );
    assert_eq!(PdfDocument::soft_hyphen_seam(em, 0.0, 0.0), SoftHyphenSeam::Contiguous);
}
