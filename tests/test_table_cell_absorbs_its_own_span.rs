//! A table cell must absorb every span it renders, so page text carries each
//! cell's content once.
//!
//! `extract_text` renders a detected table through `Table::render_text()` and
//! separately drops the spans that table already covers. Ownership is decided
//! by containment of the span's box in the cell's box. The two boxes come from
//! DIFFERENT geometry sources: a cell's box is the union of the spatial
//! detector's word boxes, while a flow span's box is an advance-width box. A
//! span whose last glyph's advance exceeds its ink — `%` is the common case —
//! therefore sticks out past the right edge of its own cell, fails
//! containment, stays in the flow stream, and is emitted a SECOND time after
//! the table has already rendered it.
//!
//! The fixture below is the shape that produces it: a two-run numeric column
//! (a count and a percentage separated by a visible gap) which the detector
//! groups into one cell while the flow keeps two spans.

use pdf_oxide::document::PdfDocument;

/// A booktabs table whose middle column holds two runs per row — a count and
/// a percentage — set with a gap wide enough that the flow keeps them as
/// separate spans while the column detector groups both into one cell.
fn split_run_column_pdf() -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(b"0 J 0 j\n");
    // Booktabs rules: heavy top, thin sub-header, heavy bottom.
    content.extend_from_slice(b"0.8 w 100 710 m 500 710 l S\n");
    content.extend_from_slice(b"0.3 w 100 688 m 500 688 l S\n");
    content.extend_from_slice(b"0.8 w 100 568 m 500 568 l S\n");
    content.extend_from_slice(b"BT /F1 10 Tf\n");

    // Header.
    for (x, cell) in [
        (105, "Language"),
        (260, "Files"),
        (300, "Share"),
        (430, "Total"),
    ] {
        content.extend_from_slice(format!("1 0 0 1 {x} 695 Tm ({cell}) Tj\n").as_bytes());
    }
    // Data rows. The count sits at x=260 and the percentage at x=300, so the
    // pair reads as one column with an internal gap.
    let rows: [(&str, &str, &str, &str); 5] = [
        ("Python", "3801", "39.99%", "3988"),
        ("JavaScript", "2029", "21.34%", "2124"),
        ("TypeScript", "1485", "15.62%", "1597"),
        ("Kotlin", "97", "1.02%", "120"),
        ("Swift", "91", "0.96%", "92"),
    ];
    let ys = [672, 652, 632, 612, 592];
    for ((label, count, share, total), y) in rows.iter().zip(ys) {
        content.extend_from_slice(format!("1 0 0 1 105 {y} Tm ({label}) Tj\n").as_bytes());
        content.extend_from_slice(format!("1 0 0 1 260 {y} Tm ({count}) Tj\n").as_bytes());
        content.extend_from_slice(format!("1 0 0 1 300 {y} Tm ({share}) Tj\n").as_bytes());
        content.extend_from_slice(format!("1 0 0 1 430 {y} Tm ({total}) Tj\n").as_bytes());
    }
    content.extend_from_slice(b"ET");
    build_minimal_pdf_raw(&content, b"/Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]")
}

/// Count non-overlapping occurrences of `needle` in `haystack`.
fn occurrences(haystack: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    haystack.matches(needle).count()
}

#[test]
fn test_percentage_cell_is_not_emitted_twice() {
    let doc = PdfDocument::from_bytes(split_run_column_pdf()).expect("parse fixture");
    let tables = doc.extract_tables(0).expect("extract tables");
    assert!(
        !tables.is_empty(),
        "fixture must detect as a table, otherwise this test proves nothing"
    );
    let text = doc.extract_text(0).expect("extract text");

    // Each percentage is drawn exactly once on the page, so it must appear
    // exactly once in the extracted text.
    for share in ["39.99%", "21.34%", "15.62%", "1.02%", "0.96%"] {
        assert_eq!(
            occurrences(&text, share),
            1,
            "{share} is drawn once but was emitted {} times:\n{text}",
            occurrences(&text, share)
        );
    }
}

#[test]
fn test_every_drawn_run_is_emitted_once() {
    let doc = PdfDocument::from_bytes(split_run_column_pdf()).expect("parse fixture");
    let text = doc.extract_text(0).expect("extract text");
    // Every run the content stream draws, counted across the whole page. None
    // of these strings is a substring of another, so a raw count is exact.
    for run in [
        "Python",
        "JavaScript",
        "TypeScript",
        "Kotlin",
        "Swift",
        "3801",
        "2029",
        "1485",
        "3988",
        "2124",
        "1597",
    ] {
        assert_eq!(
            occurrences(&text, run),
            1,
            "{run} is drawn once but was emitted {} times:\n{text}",
            occurrences(&text, run)
        );
    }
}

/// The same table, plus a margin note drawn on the SAME ROW BAND as the Swift
/// row and to the right of every column, repeating that row's own values.
///
/// Row band matters: the cell lookup is indexed by coarse y-bands, so a
/// collision placed on a different line is separated by the index before any
/// guard in the pooling path is consulted, and proves nothing about them. On
/// this row the index offers the Swift row's cells as candidates and the
/// horizontal-overlap and budget rules are what must decline.
fn split_run_column_with_margin_note_pdf() -> Vec<u8> {
    let mut content = Vec::new();
    content.extend_from_slice(b"0 J 0 j\n");
    content.extend_from_slice(b"0.8 w 100 710 m 500 710 l S\n");
    content.extend_from_slice(b"0.3 w 100 688 m 500 688 l S\n");
    content.extend_from_slice(b"0.8 w 100 568 m 500 568 l S\n");
    content.extend_from_slice(b"BT /F1 10 Tf\n");
    for (x, cell) in [
        (105, "Language"),
        (260, "Files"),
        (300, "Share"),
        (430, "Total"),
    ] {
        content.extend_from_slice(format!("1 0 0 1 {x} 695 Tm ({cell}) Tj\n").as_bytes());
    }
    let rows: [(&str, &str, &str, &str); 5] = [
        ("Python", "3801", "39.99%", "3988"),
        ("JavaScript", "2029", "21.34%", "2124"),
        ("TypeScript", "1485", "15.62%", "1597"),
        ("Kotlin", "97", "1.02%", "120"),
        ("Swift", "91", "0.96%", "92"),
    ];
    let ys = [672, 652, 632, 612, 592];
    for ((label, count, share, total), y) in rows.iter().zip(ys) {
        content.extend_from_slice(format!("1 0 0 1 105 {y} Tm ({label}) Tj\n").as_bytes());
        content.extend_from_slice(format!("1 0 0 1 260 {y} Tm ({count}) Tj\n").as_bytes());
        content.extend_from_slice(format!("1 0 0 1 300 {y} Tm ({share}) Tj\n").as_bytes());
        content.extend_from_slice(format!("1 0 0 1 430 {y} Tm ({total}) Tj\n").as_bytes());
    }
    // Margin note on the Swift row's own band, right of the last column
    // (which ends near x=452), repeating that row's count and percentage.
    content.extend_from_slice(b"1 0 0 1 520 592 Tm (91 0.96%) Tj\n");
    content.extend_from_slice(b"ET");
    build_minimal_pdf_raw(&content, b"/Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]")
}

/// Guard for the pooled-budget path against absorbing an out-of-scope match.
/// A margin note sharing the Swift row's band and repeating its values must
/// survive: the values are emitted twice, once by the table and once by the
/// note.
///
/// What holds it back was established by perturbation rather than argument.
/// Removing the horizontal-overlap requirement leaves this green, and removing
/// the group-extent test as well still leaves it green — the note is bounded
/// by BOTH, and neither alone is load-bearing here. It goes red when the
/// pooled path is made to draw on each cell's full text instead of its
/// REMAINING budget: the row's own spans have already spent `91` and `0.96%`,
/// so a pooling path that ignored that accounting would swallow the note and
/// the page would lose it with nothing to signal the loss.
///
/// That is the assertion this fixture exists for. The all-or-nothing per-cell
/// budget is what makes pooling safe; the two geometric tests bound which
/// cells may be pooled at all.
#[test]
fn test_same_row_text_overlapping_no_cell_is_not_absorbed() {
    let doc =
        PdfDocument::from_bytes(split_run_column_with_margin_note_pdf()).expect("parse fixture");
    let tables = doc.extract_tables(0).expect("extract tables");
    assert!(
        !tables.is_empty(),
        "fixture must detect as a table, otherwise this test proves nothing"
    );
    let text = doc.extract_text(0).expect("extract text");
    for run in ["91", "0.96%"] {
        assert_eq!(
            occurrences(&text, run),
            2,
            "{run} is drawn twice — once in the Swift row, once in the margin \
             note on the same band — but was emitted {} times:\n{text}",
            occurrences(&text, run)
        );
    }
}

fn build_minimal_pdf_raw(content: &[u8], page_extra: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();

    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    let off2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    let off3 = pdf.len();
    pdf.extend_from_slice(b"3 0 obj\n<< ");
    pdf.extend_from_slice(page_extra);
    pdf.extend_from_slice(b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n");

    let off4 = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let off5 = pdf.len();
    pdf.extend_from_slice(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    let xref_pos = pdf.len();
    let offsets = [0usize, off1, off2, off3, off4, off5];
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(format!("{:010} 65535 f\r\n", 0).as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{:010} 00000 n\r\n", off).as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            offsets.len(),
            xref_pos
        )
        .as_bytes(),
    );
    pdf
}
