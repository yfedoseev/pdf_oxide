//! Two rows of a right-aligned column do not fuse.
//!
//! `13,286` and `753` from adjacent rows of a right-aligned numeric column
//! emitted as `13,286753` — a number the page never draws, and one no consumer
//! can tell from a real value.
//!
//! ## Every arm looks at the wrong edge
//!
//! Walk the reported pair — `13,286` at x 563..582, `753` at x 573..582, 6 pt
//! font, 6 pt row pitch:
//!
//! ```text
//! gap     = 573 - 582 = -9     mildly negative, so the overlap arms engage
//! delta_x = 573 - 563 = +10    POSITIVE, so every left-edge arm declines it
//! ```
//!
//! Of the fourteen `else if` arms in the joiner's cascade, every
//! separator-emitting one is anchored on `span.bbox.x` — the current run's
//! **left** edge — and the single arm that mentions the right edge is gated on a
//! font change. So the band `delta_x ∈ (0, 1.5·fs]` with `gap ∈ (−3·fs, −1)`
//! reaches **no arm at all**: the `gap < -1.0` block simply ends, nothing is
//! pushed, and the two rows concatenate.
//!
//! The width comparison at `delta_x > fs·1.5` rescues the pair only while the
//! next row's figure is *narrower by more than 1.5 em*. Shorten the difference
//! and the same pair falls through again — which is why this is a band and not
//! an instance.
//!
//! ## What identifies the shape
//!
//! The thing the cascade never looks at: a right-aligned column's consecutive
//! rows **share their right edge**. A kerned pair does not (it advances), a
//! superscript does not, a soft wrap does not (it returns to the left margin).
//! So `spans_form_a_right_aligned_stack` tests right-edge agreement, a real
//! baseline drop, and horizontal overlap.
//!
//! ## What is not done
//!
//! The issue's durable recommendation is to **consume one of the three existing
//! line groupers** — `converters/layout_lines.rs::group_spans_into_lines`,
//! `document.rs::extract_text_lines_inner`, `ordered_span.rs::group_into_lines`
//! (and a fourth, private, in `toc_detector.rs`) — instead of re-deriving line
//! membership in the cascade for the eighth time. That refactor is real and is
//! **not attempted here**.
//!
//! What is avoided is a ninth *inline* condition: the new shape is a named
//! predicate shared with the structure-order assemblers through
//! `spans_start_a_new_line`, alongside an earlier report's soft wrap. The next shape in this
//! family goes in one place.
//!
//! ## The filed instance is not reproducible
//!
//! `014094.pdf` (govdocs1 `014.zip`) is not present in any local corpus. The
//! fixtures below are
//! synthetic and built to the geometry the issue quotes, which is the part it
//! states precisely enough to reconstruct.
//!
//! ## Which tests gate
//!
//! Reverting `spans_form_a_right_aligned_stack` to `false` reddens
//! `two_rows_of_a_right_aligned_column_do_not_fuse` and
//! `the_whole_column_stays_row_per_row`. The other four stay green and are
//! labelled controls in place — including the wider-next-row direction, which
//! the existing left-edge arms already claimed and which was never broken.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A page of `(text, x, y)` runs at `fs` points.
fn page_at(fs: f32, runs: &[(&str, f32, f32)]) -> Vec<u8> {
    let mut content = String::new();
    for (t, x, y) in runs {
        content.push_str(&format!("BT /F1 {fs} Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"));
    }
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

fn text_of(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .unwrap_or_default()
}

/// The right edge every row in the column is set against.
const RIGHT_EDGE: f32 = 582.0;

/// A run of `text` at `fs` points whose **right** edge lands on `RIGHT_EDGE`.
///
/// Helvetica digits are 0.556 em and a comma 0.278 em, which is close enough to
/// place the origin; the assertions do not depend on the width being exact, only
/// on the two rows agreeing about their right edge, which is how the producer
/// sets a right-aligned column.
fn right_aligned(text: &str, fs: f32, y: f32) -> (String, f32, f32) {
    let em = |c: char| if c == ',' || c == '.' { 0.278 } else { 0.556 };
    let w: f32 = text.chars().map(|c| em(c) * fs).sum();
    (text.to_string(), RIGHT_EDGE - w, y)
}

fn right_aligned_page(fs: f32, rows: &[&str]) -> Vec<u8> {
    let owned: Vec<(String, f32, f32)> = rows
        .iter()
        .enumerate()
        .map(|(i, t)| right_aligned(t, fs, 700.0 - fs * i as f32))
        .collect();
    let runs: Vec<(&str, f32, f32)> = owned.iter().map(|(t, x, y)| (t.as_str(), *x, *y)).collect();
    page_at(fs, &runs)
}

#[test]
fn test_two_rows_of_a_right_aligned_column_do_not_fuse() {
    // The reported pair, at the reported geometry: 6 pt font, 6 pt row pitch.
    let got = text_of(right_aligned_page(6.0, &["13,286", "753"]));
    assert!(
        !got.contains("13,286753"),
        "two rows of a right-aligned column fused into a number the page never \
         draws; every arm in the cascade is anchored on the LEFT edge and this \
         shape is identified by the shared RIGHT edge.\nGot: {got:?}"
    );
    for cell in ["13,286", "753"] {
        assert!(got.contains(cell), "{cell:?} went missing.\nGot: {got:?}");
    }
}

#[test]
fn test_the_whole_column_stays_row_per_row() {
    // A band, not an instance: the width-comparison arm rescues the pair only
    // while the next figure is narrower by more than 1.5 em, so a column of
    // mixed widths exercises both sides of that arm.
    let rows = ["13,286", "753", "1,004", "92", "8,415"];
    let got = text_of(right_aligned_page(6.0, &rows));
    for pair in rows.windows(2) {
        let fused = format!("{}{}", pair[0], pair[1]);
        assert!(
            !got.contains(&fused),
            "{fused:?} — rows {:?} and {:?} fused.\nGot: {got:?}",
            pair[0],
            pair[1]
        );
    }
    for cell in rows {
        assert_eq!(got.matches(cell).count().min(1), 1, "{cell:?} went missing.\nGot: {got:?}");
    }
}

#[test]
fn test_a_wider_next_row_also_stays_separate() {
    // The other direction, and **a control — it stays green under the revert.**
    // A wider following row gives a negative `delta_x`, which the existing
    // left-edge arms already claim, so this direction was never broken. It is
    // kept because the new predicate must not change it.
    let got = text_of(right_aligned_page(6.0, &["753", "13,286"]));
    assert!(!got.contains("75313,286"), "a wider following row fused.\nGot: {got:?}");
}

#[test]
fn test_a_kerned_pair_on_one_baseline_stays_one_word() {
    // **The control.** The right-edge test must not fire without a baseline
    // drop; two runs of one word overlap horizontally and share no right edge,
    // but the drop is what decides it.
    let got = text_of(page_at(11.0, &[("Wa", 60.0, 700.0), ("ter", 71.0, 700.0)]));
    assert!(got.contains("Water"), "a kerned pair on one baseline was split.\nGot: {got:?}");
}

#[test]
fn test_a_left_aligned_column_is_unaffected() {
    // The other control: a left-aligned column's rows do not share a right
    // edge, so this predicate declines them and whatever handled them before
    // still does. If this ever fuses, the cause is elsewhere.
    let got = text_of(page_at(6.0, &[("13,286", 60.0, 700.0), ("753", 60.0, 694.0)]));
    for cell in ["13,286", "753"] {
        assert!(got.contains(cell), "{cell:?} went missing.\nGot: {got:?}");
    }
    assert!(!got.contains("13,286753"), "Got: {got:?}");
}

#[test]
fn test_a_centred_pair_that_happens_to_end_together_needs_the_drop() {
    // The predicate's third signal. Two runs whose right edges coincide *on the
    // same baseline* are not a column — they are overlaid, which the cascade
    // already has an arm for. The drop test is what separates the two cases,
    // and without it this fixture would be misread as a stack.
    let got = text_of(page_at(11.0, &[("overlaid", 60.0, 700.0), ("laid", 90.0, 700.0)]));
    assert!(
        !got.contains("overlaid\nlaid"),
        "a same-baseline pair was treated as a column row.\nGot: {got:?}"
    );
}
