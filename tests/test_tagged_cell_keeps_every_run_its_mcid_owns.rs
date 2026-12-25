//! A tagged table cell keeps every run its MCID owns.
//!
//! ISO 32000-1:2008 §14.7.4.2 makes a marked-content sequence the unit of
//! association, not a single show operation:
//!
//! > A marked-content sequence, denoted by `BDC` and `EMC` … A structure
//! > element may have more than one marked-content sequence as its content.
//!
//! So one `/MCID` may own several `Tj` runs, and a cell must keep all of them.
//! It kept the first: `Hello` then `World` in one cell extracted as `Hello`,
//! and `World` left the table entirely.
//!
//! Behind that sits a second defect the issue names and this file also gates:
//! once a cell can hold several runs, they must join along the cell's reading
//! axis, not in content-stream order. A producer is free to emit the right-hand
//! run first.
//!
//! ## What this file does not cover
//!
//! An earlier report's third defect — a cell in a *rotated* table joining its runs along
//! the page axis rather than the cell's own writing axis — is not asserted
//! here. It needs a rotated-table fixture and a decision about which frame the
//! cell's axis is expressed in, and §123 of this release records that the tree
//! currently holds two contradictory conventions for exactly that. Asserting
//! one of them here would pin the wrong half.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A two-by-two tagged table.
///
/// Cell A1 (MCID 0) owns **two** runs, `Hello` then `World`, left to right.
/// Cell B1 (MCID 1) owns two runs emitted in the *opposite* order to their
/// positions: `second` is drawn first at x 165, `first` after it at x 125.
fn tagged_table() -> Vec<u8> {
    let content = b"/TD <</MCID 0>> BDC\n\
        BT /F1 10 Tf 20 150 Td (Hello) Tj ET\n\
        BT /F1 10 Tf 52 150 Td (World) Tj ET\n\
        EMC\n\
        /TD <</MCID 1>> BDC\n\
        BT /F1 10 Tf 165 150 Td (second) Tj ET\n\
        BT /F1 10 Tf 125 150 Td (first) Tj ET\n\
        EMC\n\
        /TD <</MCID 2>> BDC\n\
        BT /F1 10 Tf 20 120 Td (A2) Tj ET\n\
        EMC\n\
        /TD <</MCID 3>> BDC\n\
        BT /F1 10 Tf 125 120 Td (B2) Tj ET\n\
        EMC\n"
        .to_vec();

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R \
           /MarkInfo << /Marked true >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        // Object 6 is unused; kept so the structure objects keep stable
        // numbers while the fixture is edited.
        b"<< /Type /Nums >>".to_vec(),
        b"<< /Type /StructTreeRoot /K [8 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K [0] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K [1] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K [2] >>".to_vec(),
        b"<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K [3] >>".to_vec(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

/// Every cell's text, row by row, read back out of the Markdown table.
///
/// The tagged-PDF table path is reached through the converters
/// (`extract_page_tables` → `extract_table_from_spans_on_page`), not through
/// `extract_tables`, which is the *spatial* detector and needs ruling lines
/// this fixture deliberately does not have.
fn cells() -> Vec<Vec<String>> {
    let doc = PdfDocument::from_bytes(tagged_table()).expect("the fixture must parse");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    md.lines()
        .filter(|l| l.trim_start().starts_with('|'))
        // Drop the delimiter row (`|---|---|`), which is not data.
        .filter(|l| {
            !l.trim()
                .trim_matches('|')
                .chars()
                .all(|c| matches!(c, '-' | ':' | '|' | ' '))
        })
        .map(|l| {
            l.trim()
                .trim_matches('|')
                .split('|')
                .map(|c| c.trim().to_string())
                .collect()
        })
        .collect()
}

/// The defect: a cell owning two runs under one MCID keeps both.
#[test]
fn test_cell_keeps_both_runs_under_one_mcid() {
    let rows = cells();
    let a1 = &rows[0][0];
    assert!(
        a1.contains("Hello") && a1.contains("World"),
        "cell A1 owns two runs under MCID 0 and kept only one: {a1:?}. \
         §14.7.4.2 lets one structure element own several marked-content \
         sequences"
    );
}

/// And they join along the cell's reading axis, not in content-stream order.
#[test]
fn test_runs_join_in_visual_order_not_emission_order() {
    let rows = cells();
    let b1 = &rows[0][1];
    let (first, second) = (b1.find("first"), b1.find("second"));
    assert!(first.is_some() && second.is_some(), "cell B1 lost a run: {b1:?}");
    assert!(
        first < second,
        "cell B1 joined its runs in content-stream order: {b1:?}. `second` is \
         drawn first but sits at x 165, to the right of `first` at x 125, so \
         reading order puts `first` first"
    );
}

/// **The premise.** The fixture must produce a two-by-two table at all, or the
/// assertions below are about a document whose table was never found.
#[test]
fn test_fixture_yields_a_two_by_two_table() {
    let rows = cells();
    assert_eq!(rows.len(), 2, "expected two rows, got {rows:?}");
    for row in &rows {
        assert_eq!(row.len(), 2, "expected two cells per row, got {rows:?}");
    }
}

/// **The other premise.** The cells that own a single run must be unaffected.
/// A change that joined blocks across MCIDs would pass the two gates above and
/// wreck every ordinary table.
#[test]
fn test_single_run_cells_are_unchanged() {
    let rows = cells();
    assert_eq!(rows[1][0], "A2", "got {rows:?}");
    assert_eq!(rows[1][1], "B2", "got {rows:?}");
}

/// **What the change must not pick up** (CONTRIBUTING §4): a cell must keep
/// only the blocks *its own* MCID owns.
///
/// Iterating every block for an identifier instead of taking the first is the
/// whole fix, so the failure mode it could introduce is a cell absorbing its
/// neighbour. A1 and B1 sit on the same line 73 pt apart with no ruling
/// between them; if the join were geometric rather than MCID-keyed they would
/// merge.
#[test]
fn test_cells_do_not_absorb_their_neighbours() {
    let rows = cells();
    let (a1, b1) = (&rows[0][0], &rows[0][1]);
    assert!(
        !a1.contains("first") && !a1.contains("second"),
        "cell A1 absorbed cell B1's runs: {a1:?}"
    );
    assert!(
        !b1.contains("Hello") && !b1.contains("World"),
        "cell B1 absorbed cell A1's runs: {b1:?}"
    );
}
