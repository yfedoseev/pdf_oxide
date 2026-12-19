//! Two rotated runs a point apart are one line, not two.
//!
//! ## The reported symptom, and what actually causes it
//!
//! On a `/Rotate 90` page, a label drawn as two runs, "Harbour Office 12B"
//! split as `Harbour Off` and `ice 12B`, came out as its two halves
//! **reversed**.
//!
//! The issue is filed as "page rotation is not applied to reading order", and
//! the plan for it points at the selective `continue` in `postprocess_spans`
//! that leaves horizontal content in raw user space on a 90°/270° page. **That
//! is not this page.** On such a page every span carries
//! `rotation_degrees = 90` *and* `page_rotation_applied = 90` — the rotation
//! was applied to every one of them, so that `continue` never fired.
//!
//! The order is decided in `order_rotated_blocks`, whose own comment already
//! names this shape: it computes a residual `deg - page_rotation_applied` so the
//! page rotation is not applied twice. That part is correct. What remained is
//! the banding underneath it.
//!
//! ## A tolerance that does not tolerate
//!
//! `row_band_then_x` bands with `(y / ROW_BAND_TOLERANCE_PT).round()`, and
//! `ROW_BAND_TOLERANCE_PT`'s own doc comment promises:
//!
//! > Two spans whose top-Y differs by less than this amount are treated as
//! > lying on the same row.
//!
//! A quantisation grid does not deliver that. Two spans straddling a boundary
//! land in different bands however close they are. With the residual 0, so
//! the keys are the boxes themselves:
//!
//! | run | y | y / 3 | band |
//! |---|---|---|---|
//! | `ice 12B` | 469.9 | 156.63 | **157** |
//! | `Harbour Off` | 468.8 | 156.27 | **156** |
//!
//! 1.1 pt apart, well inside a 3 pt tolerance, and split — with band 157 ahead
//! of band 156, so the line emerged as its two halves reversed.
//!
//! Clustering on sorted keys restores the documented property: a band opens only
//! when the gap to the previous span *exceeds* the tolerance. The trade is
//! transitivity, which is the same trade `snap_baselines_to_rows` already makes
//! for the horizontal path — and `order_mcid_spans`' LTR arm made the identical
//! move for the identical reason, citing a superscript raised
//! 1.46 pt that sorted ahead of its own base. **The defect was never about
//! rotation**; rotated blocks were simply the last path still using the grid.
//!
//! ## What this fixes, and what it does not
//!
//! **Fixed and measured:** `extract_spans` order, and therefore `to_markdown`
//! and `to_html`, which consume it.
//!
//! **`extract_text`** was fixed separately: it re-sorted in its own assembly
//! cascade from each span's stored convention box, and now assembles a
//! `/Rotate` page whose text the rotation turns upright in its displayed
//! frame — see `test_a_rotated_page_drawn_sideways_reads_upright_on_text`.
//!
//! ## Which tests here are gates
//!
//! Reverting to `row_aware_span_cmp` reddens
//! `two_rotated_runs_a_point_apart_read_in_order`. The others
//! stay green and are labelled as controls where they sit — including the
//! three-run chain, which the grid answers correctly by accident.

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

/// A page of quarter-turn runs: `(text, x, y)` each drawn with `0 1 -1 0` so
/// `rotation_degrees` is +90 and the run reads bottom-to-top.
fn page_of_rotated_runs(runs: &[(&str, f32, f32)]) -> Vec<u8> {
    let mut content = String::new();
    for (t, x, y) in runs {
        content.push_str(&format!("BT /F1 12 Tf 0 1 -1 0 {x} {y} Tm ({t}) Tj ET\n"));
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

fn span_texts(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_spans(0)
        .expect("spans")
        .into_iter()
        .map(|s| s.text)
        .collect()
}

#[test]
fn test_two_rotated_runs_a_point_apart_read_in_order() {
    // On an unrotated page a +90° run has residual -90, so the band key is
    // `-x` and the within-band key is `y`. Two runs at x = 100.0 and x = 101.1
    // are 1.1 pt apart across the writing axis — one line — but land either
    // side of the grid boundary at -100.5:
    //
    //   -100.0 / 3 = -33.33 -> band -33
    //   -101.1 / 3 = -33.70 -> band -34
    //
    // Band -33 sorts first, so the x = 100.0 run led. Read as one line, the
    // order is `y` ascending: FIRSTPIECE then SECONDPIECE.
    let got = span_texts(page_of_rotated_runs(&[
        ("SECONDPIECE", 100.0, 300.0),
        ("FIRSTPIECE", 101.1, 200.0),
    ]));
    let first = got
        .iter()
        .position(|t| t.contains("FIRSTPIECE"))
        .unwrap_or_else(|| panic!("FIRSTPIECE missing: {got:?}"));
    let second = got
        .iter()
        .position(|t| t.contains("SECONDPIECE"))
        .unwrap_or_else(|| panic!("SECONDPIECE missing: {got:?}"));
    assert!(
        first < second,
        "two rotated runs 1.1 pt apart across their writing axis are one line, \
         but `(y / 3.0).round()` put them in different bands and reversed them \
         — the tolerance its own doc comment promises was never enforced.\nGot: {got:?}"
    );
}

#[test]
fn test_rotated_runs_a_long_way_apart_are_still_separate_lines() {
    // **The control.** Clustering must not merge everything: a gap that exceeds
    // the tolerance still opens a band, so genuinely separate rotated lines
    // keep their top-to-bottom order. Without this, "put them all in one band"
    // would pass the test above.
    //
    // Band key is `-x`, so a larger x is further down the reading order. 40 pt
    // apart is more than the 3 pt tolerance by a wide margin.
    let got = span_texts(page_of_rotated_runs(&[
        ("LOWERLINE", 140.0, 200.0),
        ("UPPERLINE", 100.0, 300.0),
    ]));
    let upper = got
        .iter()
        .position(|t| t.contains("UPPERLINE"))
        .unwrap_or_else(|| panic!("UPPERLINE missing: {got:?}"));
    let lower = got
        .iter()
        .position(|t| t.contains("LOWERLINE"))
        .unwrap_or_else(|| panic!("LOWERLINE missing: {got:?}"));
    assert!(
        upper < lower,
        "a 40 pt gap must still separate two rotated lines; clustering merged \
         them.\nGot: {got:?}"
    );
}

#[test]
fn test_three_rotated_runs_on_one_line_keep_their_order() {
    // A chain: each gap is inside the tolerance, so all three are one line and
    // read along it by `y`.
    //
    // **This is a control, not a gate — it stays green under the revert.** The
    // grid happens to answer correctly here: x = 100.0, 100.9, 101.8 give band
    // keys -33, -34, -34, so the first run leads its own band and the other two
    // sort by `y` within theirs, which is the right sequence by accident. It is
    // kept because it pins the chain behaviour clustering introduces (all three
    // in one band) against a future change, not because it detects the defect.
    let got = span_texts(page_of_rotated_runs(&[
        ("PIECETHREE", 101.8, 400.0),
        ("PIECEONE", 100.0, 200.0),
        ("PIECETWO", 100.9, 300.0),
    ]));
    let idx = |needle: &str| {
        got.iter()
            .position(|t| t.contains(needle))
            .unwrap_or_else(|| panic!("{needle} missing: {got:?}"))
    };
    let (one, two, three) = (idx("PIECEONE"), idx("PIECETWO"), idx("PIECETHREE"));
    assert!(
        one < two && two < three,
        "three runs within a point of each other are one line, read along it.\n\
         Got: {got:?}"
    );
}

#[test]
fn test_an_unrotated_page_of_horizontal_runs_is_unchanged() {
    // The other control: this change touches `order_rotated_blocks` only, so
    // ordinary horizontal text must be untouched. It never enters that
    // function — no span has a rotated text matrix.
    let mut content = String::new();
    for (t, x, y) in [
        ("ALPHA", 60.0, 700.0),
        ("BETA", 200.0, 700.0),
        ("GAMMA", 60.0, 660.0),
    ] {
        content.push_str(&format!("BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET\n"));
    }
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let text = doc.extract_text(0).unwrap_or_default();
    let a = text.find("ALPHA").expect("ALPHA");
    let b = text.find("BETA").expect("BETA");
    let g = text.find("GAMMA").expect("GAMMA");
    assert!(
        a < b && b < g,
        "reading order changed on a page with no rotated runs.\n{text:?}"
    );
}
