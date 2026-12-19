//! Malformed and extreme pages are read with bounded work.
//!
//! A robustness suite for the negative scenarios of the performance sweep:
//! corrupt cross-reference offsets, a content stream whose `/Length` is 0
//! ahead of 130 KB of data, 4,000 runs drawn at one point, and text at
//! coordinates of 100,000 units. Each is read without a panic, and the work
//! the reading counts stays within 64 units a run or line, which a pass
//! quadratic in the runs exceeds.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::work::Work;
use pdf_oxide::PdfDocument;

fn work() -> usize {
    [
        Work::NameTreeEntries,
        Work::MergeChars,
        Work::RuleEdges,
        Work::TableMembers,
        Work::RegionTests,
        Work::FieldCandidates,
        Work::BlockPairs,
        Work::SnapMembers,
        Work::RowsGathered,
        Work::ParagraphChars,
    ]
    .into_iter()
    .map(pdf_oxide::work::count)
    .sum()
}

/// Read page 0's text, returning it (or the error's text) and the work done.
fn read(bytes: Vec<u8>) -> (String, usize) {
    pdf_oxide::work::reset();
    let text = match PdfDocument::from_bytes(bytes) {
        Ok(doc) => doc
            .extract_text(0)
            .unwrap_or_else(|e| format!("error: {e}")),
        Err(e) => format!("open error: {e}"),
    };
    (text, work())
}

fn lines(n: usize) -> String {
    (0..n)
        .map(|l| format!("BT /F1 9 Tf 40 {} Td (line {l} of the page) Tj ET\n", 760 - 9 * (l % 80)))
        .collect()
}

#[test]
fn test_corrupt_cross_reference_offsets_are_recovered_with_bounded_work() {
    let good = common::sized_page(&lines(80), (612.0, 792.0), "", "", &[]);
    // Every offset in the table shifted by seven bytes.
    let text = String::from_utf8_lossy(&good).into_owned();
    let xref = text.find("xref\n").expect("xref");
    let (head, tail) = text.split_at(xref);
    let shifted: String = tail
        .lines()
        .map(|l| match l.strip_suffix(" 00000 n ") {
            Some(off) if off.len() == 10 => {
                format!("{:010} 00000 n ", off.parse::<u64>().unwrap() + 7)
            },
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    let (read_text, spent) = read(format!("{head}{shifted}\n").into_bytes());
    assert!(
        read_text.contains("line 79 of the page"),
        "the offsets are recovered: {read_text:.200}"
    );
    assert!(spent <= 64 * 80, "{spent} work units for 80 lines");
}

/// `n` lines each at its own height on a page tall enough to hold them.
fn tall_lines(n: usize) -> (String, f64) {
    let height = 80.0 + 9.0 * n as f64;
    let body = (0..n)
        .map(|l| {
            format!(
                "BT /F1 9 Tf 40 {} Td (line {l} of the page) Tj ET\n",
                height - 40.0 - 9.0 * l as f64
            )
        })
        .collect();
    (body, height)
}

#[test]
fn test_a_content_stream_whose_length_is_zero_is_read_with_bounded_work() {
    let (body, height) = tall_lines(2_000);
    assert!(body.len() > 100_000, "the stream is over 100 KB");
    let objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {height}] \
                 /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            )
            .into_bytes(),
        ),
        (4, 0, format!("<< /Length 0 >>\nstream\n{body}endstream").into_bytes()),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    let (_, spent) = read(common::build_pdf_from_objects(&objects));
    assert!(spent <= 64 * 2_000, "{spent} work units for a 2,000-line stream");
}

#[test]
fn test_four_thousand_runs_at_one_point_in_two_sizes_are_read_with_bounded_work() {
    // The larger size first: the smaller runs were each gathered against
    // every row of the larger.
    let content: String = (0..4_000)
        .map(|i| {
            let size = if i % 2 == 0 { 12 } else { 9 };
            format!("BT /F1 {size} Tf 100 400 Td (w{i}) Tj ET\n")
        })
        .collect();
    let (text, spent) = read(common::sized_page(&content, (612.0, 792.0), "", "", &[]));
    assert!(text.contains("w3999"), "the runs are read");
    assert!(
        spent <= 64 * 4_000,
        "{spent} work units for 4,000 runs at one point in two sizes"
    );
}

#[test]
fn test_four_thousand_runs_at_one_point_in_drifting_sizes_are_read_with_bounded_work() {
    let content: String = (0..4_000)
        .map(|i| format!("BT /F1 {} Tf 100 400 Td (w{i}) Tj ET\n", 9.0 + i as f64 * 0.001))
        .collect();
    let (text, spent) = read(common::sized_page(&content, (612.0, 792.0), "", "", &[]));
    assert!(text.contains("w3999"), "the runs are read");
    assert!(
        spent <= 64 * 4_000,
        "{spent} work units for 4,000 runs at one point in drifting sizes"
    );
}

#[test]
fn test_four_thousand_narrow_runs_at_one_point_are_read_with_bounded_work() {
    // Horizontal scaling (Tz, §9.3.4) narrows each run below 0.15 em: at 5 %
    // a run of 24 pt text is about 2.5 pt wide and keeps a row of its own,
    // at 3 % about 1.5 pt and joins the row it is drawn over.
    for (name, scale) in [("own rows", 5), ("one row", 3)] {
        let content: String = (0..4_000)
            .map(|i| format!("BT /F1 24 Tf {scale} Tz 100 400 Td (w{i}) Tj ET\n"))
            .collect();
        let (text, spent) = read(common::sized_page(&content, (612.0, 792.0), "", "", &[]));
        // Runs this narrow, drawn over one another, interleave their glyphs:
        // the text is read, not as 4,000 separate words.
        assert!(text.contains('w'), "{name}: the runs are read");
        assert!(
            spent <= 64 * 4_000,
            "{name}: {spent} work units for 4,000 narrow runs at one point"
        );
    }
}

#[test]
fn test_four_thousand_runs_at_one_point_are_read_with_bounded_work() {
    let content: String = (0..4_000)
        .map(|i| format!("BT /F1 9 Tf 100 400 Td (w{i}) Tj ET\n"))
        .collect();
    let (text, spent) = read(common::sized_page(&content, (612.0, 792.0), "", "", &[]));
    assert!(text.contains("w3999"), "the runs are read");
    assert!(spent <= 64 * 4_000, "{spent} work units for 4,000 runs at one point");
}

#[test]
fn test_text_at_coordinates_of_a_hundred_thousand_units_is_read_with_bounded_work() {
    let content: String = (0..400)
        .map(|l| format!("BT /F1 9 Tf 100000 {} Td (far line {l}) Tj ET\n", 100_000 + 12 * l))
        .collect();
    let (text, spent) = read(common::sized_page(&content, (200_100.0, 200_100.0), "", "", &[]));
    assert!(text.contains("far line 399"), "the far text is read: {text:.200}");
    assert!(spent <= 64 * 400, "{spent} work units for 400 lines far out");
}
