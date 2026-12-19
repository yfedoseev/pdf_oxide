//! ISO 32000-1:2008 §8.4.3.6 and Table 56 — an odd-length dash array is cycled.
//!
//! Table 56 (`docs/spec/pdf.md:9068`) lists the case explicitly:
//!
//! | Dash Array and Phase | Description |
//! |---|---|
//! | `[ ] 0` | No dash; solid, unbroken lines |
//! | `[ 3 ] 0` | **3 units on, 3 units off, …** |
//! | `[ 2 ] 1` | 1 on, 2 off, 2 on, 2 off, … |
//!
//! §8.4.3.6: "the dash array shall be cycled through … and the dash array shall
//! be used cyclically from that point onward." Cycling an odd array is
//! equivalent to concatenating it with itself, because the on/off roles swap on
//! each pass — `[3]` is `3 on, 3 off`, and `[2 1 3]` is
//! `2 on, 1 off, 3 on, 2 off, 1 on, 3 off`.
//!
//! The array was handed to the rasteriser unchanged, and `StrokeDash::new`
//! rejects an odd count and yields `None` — which silently means "no dash". So
//! every odd-length dash array rendered as a **solid line**.
//!
//! The clause also says the numbers "shall be nonnegative and not all zero", so
//! an all-zero array is malformed rather than a way to express a solid line;
//! the empty array is what Table 56 gives for that. Rendering a malformed
//! all-zero array as solid is a reasonable reader response and is pinned below
//! so the normalisation cannot turn it into something worse — such as a
//! zero-length dash cycle.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page stroking one long horizontal line under `dash`, e.g. `"[3] 0 d"`.
/// The line is black on white at y = 50, 1 unit wide, running x = 10..190 on a
/// 200x100 page, so a dash pattern shows up as alternation along one raster row.
fn page_with_dash(dash: &str) -> Vec<u8> {
    page_with_dash_stroked(dash, "0 0 0 RG")
}

/// The same page with the stroking colour spelled by the caller. The separation
/// renderer needs the ink named in the file — a DeviceRGB black lays no ink on a
/// named plate — so the plate tests below stroke `0 0 0 1 K` instead.
fn page_with_dash_stroked(dash: &str, stroke_colour: &str) -> Vec<u8> {
    let content = format!("{stroke_colour}\n{dash}\n1 w\n10 50 m 190 50 l S\n").into_bytes();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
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

/// Count the runs of painted and unpainted pixels along the stroked row.
///
/// Returns `(painted_pixels, transitions)`. A solid line has many painted
/// pixels and **no** interior transitions; a dashed line alternates.
fn stroke_row_profile(dash: &str) -> (usize, usize) {
    let doc = PdfDocument::from_bytes(page_with_dash(dash)).expect("fixture should parse");
    let img =
        render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("page 0 should render");

    let w = img.width as usize;
    let h = img.height as usize;
    let data = &img.data;

    // Find the raster row carrying the most ink: the stroked line.
    let ink_at = |x: usize, y: usize| -> bool {
        let i = (y * w + x) * 4;
        // Any pixel meaningfully darker than white counts as painted.
        data[i] < 200 || data[i + 1] < 200 || data[i + 2] < 200
    };
    let row = (0..h)
        .max_by_key(|&y| (0..w).filter(|&x| ink_at(x, y)).count())
        .expect("the page has rows");

    // Scan only between the first and last painted pixel, so the unpainted
    // margins either side of the line are not counted as gaps.
    let painted: Vec<usize> = (0..w).filter(|&x| ink_at(x, row)).collect();
    assert!(
        !painted.is_empty(),
        "nothing was stroked at all for dash {dash:?} — the fixture drew nothing"
    );
    let (first, last) = (painted[0], painted[painted.len() - 1]);

    let mut transitions = 0;
    for x in first..last {
        if ink_at(x, row) != ink_at(x + 1, row) {
            transitions += 1;
        }
    }
    (painted.len(), transitions)
}

#[test]
fn test_odd_length_dash_array_renders_dashed() {
    // Table 56: `[ 3 ] 0` is "3 units on, 3 units off, …".
    let (painted, transitions) = stroke_row_profile("[3] 0 d");
    assert!(
        transitions > 0,
        "[3] 0 d rendered as an unbroken line: {painted} painted pixels with \
         {transitions} transitions. Table 56 says 3 on, 3 off — an odd-length \
         array is cycled, not rejected."
    );
}

#[test]
fn test_three_element_dash_array_renders_dashed() {
    // `[2 1 3]` cycles to `2 on, 1 off, 3 on, 2 off, 1 on, 3 off`.
    let (_, transitions) = stroke_row_profile("[2 1 3] 0 d");
    assert!(
        transitions > 0,
        "[2 1 3] 0 d rendered as an unbroken line; an odd-length array is cycled"
    );
}

#[test]
fn test_even_length_dash_array_is_unchanged() {
    // The counter-case: even arrays already worked, and normalising must not
    // disturb them. `[3 3]` is what `[3]` cycles to, so the two must agree.
    let (painted_odd, transitions_odd) = stroke_row_profile("[3] 0 d");
    let (painted_even, transitions_even) = stroke_row_profile("[3 3] 0 d");
    assert_eq!(
        (painted_odd, transitions_odd),
        (painted_even, transitions_even),
        "[3] 0 d must render identically to [3 3] 0 d — cycling an odd array is \
         concatenating it with itself"
    );
}

#[test]
fn test_empty_dash_array_is_solid() {
    // Table 56: "[ ] 0 — No dash; solid, unbroken lines."
    let (painted, transitions) = stroke_row_profile("[] 0 d");
    assert_eq!(
        transitions, 0,
        "[] 0 d is solid per Table 56, but the stroke broke into segments \
         ({painted} painted, {transitions} transitions)"
    );
}

#[test]
fn test_no_dash_operator_at_all_is_solid() {
    // The positive control. If this is ever dashed, the harness is broken and
    // every other assertion in this file is meaningless.
    let (painted, transitions) = stroke_row_profile("");
    assert_eq!(
        transitions, 0,
        "a stroke with no `d` operator must be solid ({painted} painted, \
         {transitions} transitions)"
    );
    assert!(painted > 100, "the control line should span most of the page");
}

#[test]
fn test_all_zero_dash_array_does_not_hang_or_vanish() {
    // §8.4.3.6: the numbers "shall be nonnegative and not all zero", so this is
    // malformed. Rendering it as a solid line is a reasonable response; what
    // must not happen is a zero-length dash cycle or a lost stroke.
    let (painted, _) = stroke_row_profile("[0 0] 0 d");
    assert!(
        painted > 100,
        "an all-zero dash array is malformed; the stroke must still be painted \
         rather than lost ({painted} painted pixels)"
    );
}

/// The same profile taken from a **separation plate** rather than the composite
/// pixmap. The separation renderer keeps its own copy of the `d` operator's
/// recording site, which is exactly why the normalisation belongs in the
/// graphics state and not in either rasteriser: a fix at one rasteriser leaves
/// the other one stroking solid.
fn black_plate_row_profile(dash: &str) -> (usize, usize) {
    use pdf_oxide::rendering::render_separation;

    // `0 0 0 1 K` is DeviceCMYK black: K = 1 is exactly the Black plate.
    let doc = PdfDocument::from_bytes(page_with_dash_stroked(dash, "0 0 0 1 K"))
        .expect("fixture should parse");
    let plate = render_separation(&doc, 0, "Black", 72).expect("the Black plate should render");

    let w = plate.width as usize;
    let h = plate.height as usize;
    // A plate is grayscale, one byte per pixel: 0 is no ink, 255 is full tint.
    let ink_at = |x: usize, y: usize| -> bool { plate.data[y * w + x] > 55 };

    let row = (0..h)
        .max_by_key(|&y| (0..w).filter(|&x| ink_at(x, y)).count())
        .expect("the plate has rows");
    let painted: Vec<usize> = (0..w).filter(|&x| ink_at(x, row)).collect();
    assert!(!painted.is_empty(), "the Black plate carries no ink at all for dash {dash:?}");
    let (first, last) = (painted[0], painted[painted.len() - 1]);

    let mut transitions = 0;
    for x in first..last {
        if ink_at(x, row) != ink_at(x + 1, row) {
            transitions += 1;
        }
    }
    (painted.len(), transitions)
}

#[test]
fn test_odd_length_dash_array_dashes_the_ink_plate_too() {
    let (painted, transitions) = black_plate_row_profile("[3] 0 d");
    assert!(
        transitions > 0,
        "[3] 0 d laid an unbroken ink stripe on the Black plate ({painted} \
         inked pixels, {transitions} transitions) — the separation renderer \
         records the `d` operator through its own site and must get the same \
         cycling as the composite renderer"
    );
}

#[test]
fn test_ink_plate_agrees_with_the_equivalent_even_array() {
    // The plate's own counter-case, and the cross-check that ties the two
    // renderers together: `[3]` and `[3 3]` denote the same pattern everywhere.
    assert_eq!(
        black_plate_row_profile("[3] 0 d"),
        black_plate_row_profile("[3 3] 0 d"),
        "on the Black plate too, [3] 0 d must render identically to [3 3] 0 d"
    );
}

#[test]
fn test_ink_plate_leaves_an_undashed_stroke_solid() {
    // The plate's positive control. Without it, a plate renderer that dropped
    // every stroke would pass nothing and a plate that inked everything would
    // pass the two assertions above by accident.
    let (painted, transitions) = black_plate_row_profile("");
    assert_eq!(
        transitions, 0,
        "a stroke with no `d` operator must ink the plate solid ({painted} \
         inked, {transitions} transitions)"
    );
    assert!(painted > 100, "the control stripe should span most of the plate");
}
