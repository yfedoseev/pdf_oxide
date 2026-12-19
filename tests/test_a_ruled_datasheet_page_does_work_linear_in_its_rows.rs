//! Reading a ruled table's page does work that grows with its rows, not with
//! their square: the row snapping, rail searches and grid checks of the
//! reading-order cut and the table detector count the same per row whether
//! the table has 10 rows or 40. Counted with the library's deterministic work
//! counts, never with time.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// A datasheet page: three lines of prose, then a table of `rows` rows of
/// five cells ruled by a line under every row and one beside every column.
fn page(rows: usize) -> PdfDocument {
    let mut content = String::new();
    for (l, t) in [
        "The device operates from a single supply and draws its quiescent current",
        "from the regulator input; the limits below apply over the full range of",
        "temperature unless a condition is given in the table for that parameter.",
    ]
    .iter()
    .enumerate()
    {
        content.push_str(&format!("BT /F1 9 Tf 54 {} Td ({t}) Tj ET\n", 740 - 12 * l));
    }
    let (top, row_h) = (680.0f32, 16.0f32);
    let cols = [54.0f32, 210.0, 300.0, 370.0, 440.0, 540.0];
    for r in 0..=rows {
        let y = top - row_h * r as f32;
        content.push_str(&format!("54 {y} m 540 {y} l S\n"));
    }
    for x in cols {
        content.push_str(&format!("{x} {top} m {x} {} l S\n", top - row_h * rows as f32));
    }
    for r in 0..rows {
        let y = top - row_h * r as f32 - 11.0;
        let cells = [
            format!("Supply current {r}"),
            format!("{}.{}", r % 7, r % 10),
            format!("{}.{}", r % 5 + 1, r % 9),
            format!("{}.{}", r % 3 + 2, r % 8),
            "mA".to_string(),
        ];
        for (c, cell) in cells.iter().enumerate() {
            content.push_str(&format!("BT /F1 8 Tf {} {y} Td ({cell}) Tj ET\n", cols[c] + 3.0));
        }
    }
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

const KINDS: [Work; 7] = [
    Work::SnapMembers,
    Work::RowsGathered,
    Work::RowSeeks,
    Work::PartitionNodes,
    Work::RailSearches,
    Work::RuleEdges,
    Work::ValidTableChecks,
];

fn counts(rows: usize) -> Vec<usize> {
    let doc = page(rows);
    let _ = doc.extract_spans(0);
    work::reset();
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Supply current 3"), "the table is read");
    KINDS.iter().map(|&k| work::count(k)).collect()
}

#[test]
fn test_a_ruled_table_of_four_times_the_rows_does_at_most_four_times_the_work() {
    let small = counts(10);
    let large = counts(40);
    for ((kind, s), l) in KINDS.iter().zip(&small).zip(&large) {
        assert!(
            *l <= 4 * s + 64,
            "{kind:?}: 10 rows {s}, 40 rows {l} — more than four times the work for four times the rows"
        );
    }
}
