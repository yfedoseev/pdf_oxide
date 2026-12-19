//! ISO 32000-1:2008 §9.3.7 — text rise moves the baseline, and extraction must
//! see it move.
//!
//! §9.3.7 (`docs/spec/pdf.md:17127`):
//!
//! > Text rise, *T*rise, shall specify the distance, in unscaled text space
//! > units, to move the baseline up or down from its default location. Positive
//! > values of text rise shall move the baseline up. … **Text rise shall apply
//! > to the vertical coordinate in text space, regardless of the writing mode.**
//!
//! §9.4.2 (`:17261`) names *T*rise alongside the text matrix as one of the
//! parameters that "together shall determine the transformation from text space
//! to user space", so it is part of the position, not a decoration on it.
//!
//! Every position in `src/extractors/text.rs` transformed `(x, 0.0)` — the
//! literal text-space origin with the rise dropped — while the rasterizer passes
//! `(0.0, gs.text_rise)` at all four of its sites. **So extraction and rendering
//! disagreed about where a glyph is.** `state.text_rise` was read only to store
//! `Ts / font_size` as a ratio on the span; nothing consumed it as a position.
//!
//! A span drawn with `Ts 9.62` therefore reported a `bbox.y` exactly 9.62 pt
//! below where it displays. No tolerance downstream can repair that, because the
//! input coordinate is wrong.
//!
//! The fixtures below hold the font size **equal** between the base run and the
//! raised run wherever the raised position itself is under test. That keeps
//! `snap_superscript_baselines` out of the measurement: it only fires when the
//! base run's font is more than 1.15× the raised run's, so an equal-size `Ts`
//! run is never snapped and the assertion sees the extracted coordinate
//! directly. The genuine superscript case — smaller font *and* a rise — is
//! asserted separately at the bottom, because applying the rise without
//! extending the snapper would move every superscript into its own band.

use pdf_oxide::PdfDocument;

/// A page drawing runs under a caller-supplied content stream body, in a single
/// Type1 font at `/F1`. `MediaBox` is Letter and nothing else is on the page, so
/// every reported coordinate comes from the text operators alone.
fn page_with_text(body: &str) -> Vec<u8> {
    let content = format!("BT\n{body}\nET\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The `bbox.y` the extractor reports for the span whose text contains `needle`.
fn span_y(body: &str, needle: &str) -> f32 {
    let doc = PdfDocument::from_bytes(page_with_text(body)).expect("fixture should parse");
    let spans = doc.extract_spans(0).expect("page 0 should extract");
    spans
        .iter()
        .find(|s| s.text.contains(needle))
        .unwrap_or_else(|| {
            let seen: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
            panic!("no span containing {needle:?}; the page yielded {seen:?}")
        })
        .bbox
        .y
}

/// Base and raised runs at the **same** font size, drawn at the same `Td`.
/// Only `Ts` separates them.
fn base_and_raised(rise: f32) -> (f32, f32) {
    let body = format!(
        "/F1 12 Tf 72 700 Td (Base) Tj\n\
         {rise} Ts 100 0 Td (Raised) Tj\n\
         0 Ts"
    );
    (span_y(&body, "Base"), span_y(&body, "Raised"))
}

#[test]
fn test_positive_text_rise_lifts_the_reported_baseline() {
    let (base, raised) = base_and_raised(6.0);
    let lift = raised - base;
    assert!(
        (lift - 6.0).abs() < 0.5,
        "§9.3.7: `6 Ts` moves the baseline up 6 unscaled text-space units, so \
         the raised run must report a y 6 pt above the base run. Base y = \
         {base}, raised y = {raised}, difference = {lift}"
    );
}

#[test]
fn test_negative_text_rise_lowers_the_reported_baseline() {
    // The other direction: §9.3.7 says "up or down", and a subscript is the
    // negative case. A reader that added the magnitude would pass the test
    // above and fail this one.
    let (base, raised) = base_and_raised(-6.0);
    let lift = raised - base;
    assert!(
        (lift + 6.0).abs() < 0.5,
        "`-6 Ts` must lower the reported baseline by 6 pt. Base y = {base}, \
         lowered y = {raised}, difference = {lift}"
    );
}

#[test]
fn test_zero_text_rise_changes_nothing() {
    // The counter-case, and the control for the two above: with `0 Ts` the two
    // runs sit on one baseline. If this ever drifts, the fixture — not the
    // rise — is what moved.
    let (base, raised) = base_and_raised(0.0);
    assert!(
        (raised - base).abs() < 0.01,
        "`0 Ts` is the default baseline, so both runs must report the same y; \
         got {base} and {raised}"
    );
}

#[test]
fn test_restoring_the_rise_to_zero_restores_the_baseline() {
    // §9.3.7 NOTE: "The default location of the baseline can be restored by
    // setting the text rise to 0." Three runs: base, raised, restored.
    let body = "/F1 12 Tf 72 700 Td (Base) Tj\n\
                8 Ts 100 0 Td (Raised) Tj\n\
                0 Ts 100 0 Td (Restored) Tj";
    let base = span_y(body, "Base");
    let raised = span_y(body, "Raised");
    let restored = span_y(body, "Restored");

    assert!(
        (raised - base - 8.0).abs() < 0.5,
        "the middle run is raised 8 pt: base {base}, raised {raised}"
    );
    assert!(
        (restored - base).abs() < 0.01,
        "`0 Ts` restores the default baseline: base {base}, restored {restored}"
    );
}

#[test]
fn test_rise_is_scaled_by_the_text_matrix() {
    // §9.3.7 says the rise is in *unscaled* text space units, so the text
    // matrix scales it like any other text-space y. A reader that added the
    // rise in user space after the transform would report 6 here instead of 12.
    let body = "2 0 0 2 0 0 Tm /F1 12 Tf (Base) Tj\n\
                6 Ts 100 0 Td (Raised) Tj\n\
                0 Ts";
    let base = span_y(body, "Base");
    let raised = span_y(body, "Raised");
    let lift = raised - base;
    assert!(
        (lift - 12.0).abs() < 0.5,
        "under a 2× text matrix a `6 Ts` rise displaces the baseline by 12 user \
         units, not 6. Base y = {base}, raised y = {raised}, difference = {lift}"
    );
}

#[test]
fn test_rise_does_not_move_the_horizontal_position() {
    // §9.3.7: the rise applies "to the vertical coordinate in text space". An
    // implementation that fed the rise into the wrong component of the
    // transform would shift the run sideways instead.
    let doc = PdfDocument::from_bytes(page_with_text(
        "/F1 12 Tf 72 700 Td (Base) Tj\n0 Ts 0 -40 Td (Control) Tj\n\
         6 Ts 0 -40 Td (Raised) Tj\n0 Ts",
    ))
    .expect("fixture should parse");
    let spans = doc.extract_spans(0).expect("page 0 should extract");
    let x_of = |needle: &str| -> f32 {
        spans
            .iter()
            .find(|s| s.text.contains(needle))
            .unwrap_or_else(|| panic!("no span containing {needle:?}"))
            .bbox
            .x
    };
    assert!(
        (x_of("Raised") - x_of("Control")).abs() < 0.01,
        "the rise must not change x: control at {}, raised at {}",
        x_of("Control"),
        x_of("Raised")
    );
}

#[test]
fn test_a_genuine_superscript_reports_its_raised_baseline_and_reads_with_its_base() {
    // The interaction that must not regress. A real superscript is a *smaller*
    // font raised by `Ts`; `snap_superscript_baselines` deliberately puts it
    // back on the base run's baseline so reading order and sub/superscript
    // substitution both see one line. Applying the rise without extending the
    // snapper would move every superscript into a band of its own — which is
    // why the two changes belong in one commit.
    let body = "/F1 12 Tf 72 700 Td (H) Tj\n\
                /F1 7 Tf 7 Ts (2) Tj\n\
                0 Ts /F1 12 Tf (O) Tj";
    let base = span_y(body, "H");
    let sup = span_y(body, "2");
    // The span reports the raised baseline it is drawn on (§9.3.7: the rise
    // moves the glyphs); the snap still reads it on its base's line.
    assert!(
        (sup - (base + 7.0)).abs() < 0.5,
        "a superscript reports its drawn, raised baseline: base y = {base}, superscript y = {sup}"
    );
    let text = PdfDocument::from_bytes(page_with_text(body))
        .expect("fixture should parse")
        .extract_text(0)
        .expect("text");
    assert_eq!(text.trim().lines().count(), 1, "the superscript reads with its base: {text:?}");
}
