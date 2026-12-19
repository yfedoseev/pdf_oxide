//! A row the page ruled is not re-split at the text lines of a wrapped cell.
//!
//! `extract_tables` returned **five** rows for a four-column, two-row grid
//! whose every cell is closed by rulings. Each continuation line of a wrapped
//! cell was given a row of its own, with the neighbouring column empty beside
//! it.
//!
//! ## The call site violated a precondition its own callee documents
//!
//! `split_rows_by_text_positions` says what it is for, in its own doc comment:
//!
//! > This handles the hybrid case where column boundaries come from vertical
//! > lines but **there are no horizontal lines between individual rows**. In
//! > that scenario the intersection-based pipeline produces **a single
//! > mega-row**; this function detects multiple Y-clusters within each row and
//! > splits accordingly.
//!
//! `finalize_intersection_tables` called it unconditionally. So a grid whose
//! rows the page had already drawn was handed to a function that exists for
//! grids whose rows were never drawn, and the text heuristic overrode the
//! strongest evidence available.
//!
//! ## The discriminator is the band count, not the bounding
//!
//! Proposes "every row is bounded above and below by a horizontal rule"
//! as the test. That is true of this grid and **not discriminating**: the
//! mega-row is bounded too, by the outer border, and the intersection pipeline
//! derives its `ys` from cell corners so it cannot produce a band that is not
//! bounded. A fix written to that premise declines every split and reds
//! `test_hybrid_line_cols_text_rows`, which pins the case the function exists
//! for.
//!
//! What separates them is how many bands the *rulings* produced. One means the
//! rows were never drawn and must be inferred; more than one means the page
//! drew them.
//!
//! ## No clause
//!
//! §14.8.4.3.4 governs `Table`/`TR`/`TD` **structure elements** in a tagged
//! PDF, and this grid has no structure tree. NOTE 2 to Table 337 is explicit
//! that for untagged content the row and column association "is typically
//! determined heuristically by applications" — the specification declines to
//! govern it. Detecting a table from rulings is our heuristic, and citing a
//! clause for it would be inventing authority, which is the defect an earlier
//! audit corrected across this crate.

use pdf_oxide::PdfDocument;

/// Every glyph 500/1000 em wide, so each run's advance is exactly
/// `chars × 0.5 × size` and the grid geometry is arithmetic.
fn build(content: String) -> Vec<u8> {
    let widths = (32u8..=126).map(|_| "500").collect::<Vec<_>>().join(" ");
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
    );
    let content = content.into_bytes();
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
        font.into_bytes(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

/// A 1 pt filled rectangle, which is how the reported file draws its rulings.
fn rule(x: f32, y: f32, w: f32, h: f32) -> String {
    format!("0 0 0 rg {x} {y} {w} {h} re f\n")
}

fn text(s: &str, x: f32, y: f32) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({s}) Tj ET\n")
}

/// The column rules, at x = 50, 190, 290, 450, 550.
const COLS: [f32; 5] = [50.0, 190.0, 290.0, 450.0, 550.0];
/// The row rules, at y = 600 (bottom), 640 (middle) and 700 (top). Row 1 is
/// 60 pt deep because it must hold three text lines; row 2 holds two.
const ROWS: [f32; 3] = [600.0, 640.0, 700.0];

/// A four-column, two-row grid with every cell closed, two cells wrapping.
fn ruled_grid() -> Vec<u8> {
    let mut c = String::new();
    for y in ROWS {
        c.push_str(&rule(COLS[0], y, COLS[4] - COLS[0], 1.0));
    }
    for x in COLS {
        c.push_str(&rule(x, ROWS[0], 1.0, ROWS[2] - ROWS[0]));
    }
    // Row 1: a two-line cell, a one-line cell, a three-line cell, a one-line
    // cell. Each wrapped cell's first line is top-aligned with its neighbour.
    c.push_str(&text("Maple Otter", 56.0, 686.0));
    c.push_str(&text("Lantern:", 56.0, 672.0));
    c.push_str(&text("Copper", 196.0, 686.0));
    c.push_str(&text("Velvet Harbor", 296.0, 686.0));
    c.push_str(&text("Pebble Meadow", 296.0, 672.0));
    c.push_str(&text("Quill:", 296.0, 658.0));
    c.push_str(&text("Amber", 456.0, 686.0));
    // Row 2: one-line, one-line, two-line, one-line.
    c.push_str(&text("Cedar Fox:", 56.0, 626.0));
    c.push_str(&text("Ivory", 196.0, 626.0));
    c.push_str(&text("Willow Compass", 296.0, 626.0));
    c.push_str(&text("Ember:", 296.0, 612.0));
    c.push_str(&text("Slate", 456.0, 626.0));
    build(c)
}

/// The rows of the first detected table, as cell text.
fn rows_of(pdf: Vec<u8>) -> Vec<Vec<String>> {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture opens");
    let tables = doc.extract_tables(0).expect("extract_tables");
    assert!(!tables.is_empty(), "the grid must be detected as a table at all");
    tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.clone()).collect())
        .collect()
}

/// **The control.** The grid must be detected, with four columns. Without
/// this, a build that found no table at all would satisfy every count
/// assertion below by vacuity.
#[test]
fn test_the_ruled_grid_is_detected_with_four_columns() {
    let doc = PdfDocument::from_bytes(ruled_grid()).expect("opens");
    let tables = doc.extract_tables(0).expect("extract_tables");
    assert_eq!(tables.len(), 1, "one table: {tables:#?}");
    assert_eq!(tables[0].col_count, 4, "the four column rules must give four columns");
}

/// The reported defect: two ruled rows came back as five.
#[test]
fn test_a_ruled_row_is_not_split_at_a_wrapped_cell() {
    let rows = rows_of(ruled_grid());
    assert_eq!(
        rows.len(),
        2,
        "the page draws three horizontal rules, so it has two rows; a \
         wrapped cell's continuation lines must not become rows of their own \
        . Got:\n{rows:#?}"
    );
}

/// A wrapped cell keeps its lines, joined — which is what `extract_cell_text`
/// already does for a multi-line cell.
#[test]
fn test_a_wrapped_cell_keeps_its_continuation_lines() {
    let rows = rows_of(ruled_grid());
    let joined = rows
        .iter()
        .map(|r| r.join("|"))
        .collect::<Vec<_>>()
        .join("\n");
    for fragment in [
        "Maple Otter",
        "Lantern:",
        "Velvet Harbor",
        "Pebble Meadow",
        "Quill:",
        "Willow Compass",
        "Ember:",
    ] {
        assert!(
            joined.contains(fragment),
            "the wrapped cell lost {fragment:?}; splitting was the defect, \
             discarding is not the fix:\n{rows:#?}"
        );
    }
}

/// No row may carry an empty cell beside a non-empty one here, because every
/// cell of this grid has text.
///
/// This is the signature the crate already recognises elsewhere: `is_valid_table`
/// names "a continuation row with an empty left label cell next to a non-empty
/// right value cell" as a false positive and discards the whole table when it
/// sees it in a two-column grid. This grid has four columns and missed that
/// guard, so the fabricated rows were returned as data instead.
#[test]
fn test_no_row_has_a_fabricated_empty_cell() {
    let rows = rows_of(ruled_grid());
    for (i, row) in rows.iter().enumerate() {
        let empty: Vec<usize> = row
            .iter()
            .enumerate()
            .filter(|(_, c)| c.trim().is_empty())
            .map(|(j, _)| j)
            .collect();
        assert!(
            empty.is_empty(),
            "row {i} has empty cells at {empty:?} although every cell of this \
             grid carries text — the signature of a fabricated continuation \
             row:\n{rows:#?}"
        );
    }
}
