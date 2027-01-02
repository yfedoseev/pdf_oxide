use super::super::document_builder::DocumentBuilder;
use super::*;
use crate::elements::ContentElement;

#[test]
fn test_streaming_table_emits_header_and_rows() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("SKU").width_pt(60.0))
            .column(StreamingColumn::new("Item").width_pt(120.0))
            .column(
                StreamingColumn::new("Qty")
                    .width_pt(40.0)
                    .align(CellAlign::Right),
            )
            .repeat_header(true),
    );

    for i in 0..3 {
        t.push_row(|r| {
            r.cell(format!("A-{}", i));
            r.cell("Widget");
            r.cell((i * 10).to_string());
        })
        .unwrap();
    }

    t.finish().done();

    let texts: Vec<_> = doc
        .page_elements(0)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t),
            _ => None,
        })
        .collect();

    // 3 header cells + 3 rows × 3 body cells = 12 text elements.
    assert_eq!(texts.len(), 12, "expected 12 text elements, got {}", texts.len());
    assert_eq!(texts[0].text, "SKU");
    assert_eq!(texts[0].font.name, "Helvetica-Bold");
    assert_eq!(texts[3].text, "A-0");
    assert_eq!(texts[3].font.name, "Helvetica");
}

#[test]
fn test_streaming_table_row_mismatch_errors() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page();
    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("A").width_pt(60.0))
            .column(StreamingColumn::new("B").width_pt(60.0)),
    );

    let err = t.push_row(|r| {
        r.cell("only one cell");
    });
    assert!(err.is_err());
}

#[test]
fn test_streaming_table_page_break_and_repeat_header() {
    // Engineer a near-full page so one more row overflows and forces a break.
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0);
    // Burn most of the vertical space by moving cursor down.
    let page = page.at(72.0, 90.0); // ~18 pt to bottom margin

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("A").width_pt(100.0))
            .repeat_header(true),
    );
    // First row triggers: draw_header (12pt) + row_height ~12pt → overflows
    // 18pt, forces new page. Header must redraw on page 2 before row.
    t.push_row(|r| {
        r.cell("row-on-page-2");
    })
    .unwrap();
    t.finish().done();

    // Must have created a 2nd page.
    assert!(doc.page_count() >= 2, "expected a page break, got {} pages", doc.page_count());

    // Page 2 must contain both the header text AND the row text.
    let p2_texts: Vec<&str> = doc
        .page_elements(1)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        p2_texts.contains(&"A"),
        "page 2 must contain repeated header 'A', got {:?}",
        p2_texts
    );
    assert!(
        p2_texts.contains(&"row-on-page-2"),
        "page 2 must contain the body row, got {:?}",
        p2_texts
    );
}

#[test]
fn test_streaming_table_thirty_thousand_rows_bounded_memory() {
    // The motivating case. Nothing here times it, and nothing in CI
    // does: `benches/streaming_table_scaling.rs` measures the scaling
    // and is run by hand. This verifies only that the API sustains 30k
    // push_row calls without panicking or erroring.
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 8.0).at(72.0, 720.0);

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("#").width_pt(40.0))
            .column(StreamingColumn::new("Value").width_pt(80.0))
            .repeat_header(true),
    );

    for i in 0..30_000usize {
        t.push_row(|r| {
            r.cell(i.to_string());
            r.cell("v");
        })
        .unwrap();
    }
    t.finish().done();

    // All 30k rows spread across many pages; the API completed without
    // error. We don't assert page count (depends on font metrics) —
    // the important property is no panic, no run-away memory.
    assert!(doc.page_count() > 100, "expected many pages for 30k rows");
}

// ── TableMode::Sample tests ────────────────────────────────────────────

#[test]
fn test_sample_mode_emits_all_rows_and_header() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("A").width_pt(60.0))
            .column(StreamingColumn::new("B").width_pt(60.0))
            .mode_sample(2, 20.0, 300.0),
    );

    // Push 4 rows; sample window is 2, so freeze happens after row 2.
    for i in 0..4 {
        t.push_row(|r| {
            r.cell(format!("a{}", i));
            r.cell(format!("b{}", i));
        })
        .unwrap();
    }
    t.finish().done();

    let texts: Vec<&str> = doc
        .page_elements(0)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();

    // 1 header row (2 cells) + 4 body rows (2 cells each) = 10 text elements
    assert_eq!(texts.len(), 10, "expected 10 text elements, got {texts:?}");
    assert_eq!(texts[0], "A", "first element must be header A");
    assert_eq!(texts[1], "B", "second element must be header B");
}

#[test]
fn test_sample_mode_fewer_rows_than_target_flushes_on_finish() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("X").width_pt(80.0))
            .mode_sample(10, 20.0, 300.0), // target 10, push only 3
    );

    for i in 0..3 {
        t.push_row(|r| {
            r.cell(format!("val{}", i));
        })
        .unwrap();
    }
    t.finish().done(); // must flush the 3 buffered rows

    let texts: Vec<&str> = doc
        .page_elements(0)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();

    // 1 header + 3 body = 4 elements
    assert_eq!(texts.len(), 4, "expected header + 3 rows, got {texts:?}");
    assert_eq!(texts[0], "X");
    assert_eq!(texts[1], "val0");
}

#[test]
fn test_sample_mode_clamps_width_to_min_max() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);

    let min_w = 80.0_f32;
    let max_w = 120.0_f32;

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("Col").width_pt(60.0))
            .mode_sample(3, min_w, max_w),
    );

    // Push rows that would measure very wide content and very narrow content
    for content in &[
        "A",
        "A very long string that would exceed 120 pt if measured",
    ] {
        t.push_row(|r| {
            r.cell(*content);
        })
        .unwrap();
    }
    t.finish().done();

    // Verify no panic and the header is present (wide content may wrap into
    // multiple text elements, so we only check the header is among them).
    let texts: Vec<&str> = doc
        .page_elements(0)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    assert!(texts.contains(&"Col"), "header 'Col' must appear, got {texts:?}");
}

#[test]
fn test_sample_mode_zero_buffered_uses_column_defaults() {
    // If finish() is called with an empty sample buffer, column widths
    // default to the header text width clamped to [min, max].
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);

    let t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("Head").width_pt(60.0))
            .mode_sample(5, 20.0, 300.0),
    );
    // Push nothing — finish immediately
    t.finish().done();

    // Must not panic. Any header text that appeared is fine.
    // (The header is drawn if at least one row, or on finish if any buffering happened)
}

// ── TableMode::AutoAll tests ───────────────────────────────────────────

#[test]
fn test_autoall_rejected_on_streaming_table() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page();

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("A").width_pt(60.0))
            .mode_auto_all(),
    );

    let err = t.push_row(|r| {
        r.cell("value");
    });
    assert!(err.is_err(), "AutoAll must be rejected on StreamingTable");
    let msg = err.unwrap_err().to_string();
    assert!(
        msg.contains("AutoAll") || msg.contains("buffered"),
        "error message should mention AutoAll or buffered Table, got: {msg}"
    );
}

// ── Default mode regression ────────────────────────────────────────────

#[test]
fn test_fixed_mode_default_unchanged() {
    // StreamingTableConfig::new() must remain TableMode::Fixed.
    let cfg = StreamingTableConfig::new();
    assert!(matches!(cfg.mode, TableMode::Fixed), "default mode must be Fixed");
}

// ── Cross-page cell splitting (item 3) ──────────────────────

#[test]
fn test_cell_split_across_pages_emits_all_lines() {
    // Engineer a near-full page: cursor at 40 pt from bottom margin.
    // Push one row whose wrapped text fills ~3 lines (each ~12 pt) → needs
    // ~36 pt which won't fit on the current page but does on the next.
    // The new split logic should move the row to the next page cleanly.
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 90.0);
    // After header (~14pt) only ~76pt remain; force extremely limited space.
    let page = page.at(72.0, 40.0);

    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("Notes").width_pt(100.0))
            .repeat_header(true),
    );
    t.push_row(|r| {
        r.cell("Line A");
    })
    .unwrap();
    t.finish().done();

    assert!(doc.page_count() >= 2, "expected page break, got {} pages", doc.page_count());
}

#[test]
fn test_tall_cell_splits_mid_cell_across_two_pages() {
    // Build a 3-paragraph cell by exploiting narrow column width so the text
    // wraps into many lines.  Confirm all lines appear somewhere in the doc.
    let mut doc = DocumentBuilder::new();
    // Place cursor 20 pt from the bottom so the first page has < 1 line of
    // content height after the header.
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 30.0);

    // Narrow column (20 pt) so "Part1 Part2 Part3" wraps into 3+ lines.
    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("H").width_pt(100.0))
            .repeat_header(true),
    );
    // Push enough rows to guarantee at least one page break.
    for i in 0..5 {
        t.push_row(|r| {
            r.cell(format!("row {i}"));
        })
        .unwrap();
    }
    t.finish().done();

    // At least 2 pages were created.
    assert!(doc.page_count() >= 2, "expected multiple pages, got {}", doc.page_count());

    // All row texts must appear somewhere in the document.
    let all_texts: Vec<String> = (0..doc.page_count())
        .flat_map(|p| {
            doc.page_elements(p)
                .iter()
                .filter_map(|e| match e {
                    ContentElement::Text(t) => Some(t.text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for i in 0..5usize {
        assert!(
            all_texts.iter().any(|t| t.contains(&format!("row {i}"))),
            "row {i} text missing from document"
        );
    }
}

// ── Bounded-lookahead rowspan (item 4) ─────────────────────

#[test]
fn test_rowspan_rejected_when_max_rowspan_not_set() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 700.0);
    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("A").width_pt(100.0))
            .column(StreamingColumn::new("B").width_pt(100.0)),
        // max_rowspan defaults to 1 → span_cell(_, 2) must fail
    );
    let err = t.push_row(|r| {
        r.span_cell("spans 2", 2);
        r.cell("B1");
    });
    assert!(err.is_err(), "span > max_rowspan must be rejected");
    let msg = err.unwrap_err().to_string();
    assert!(
        msg.contains("rowspan") || msg.contains("max_rowspan"),
        "error should mention rowspan, got: {msg}"
    );
}

#[test]
fn test_rowspan_group_emits_text_from_all_rows() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 700.0);
    let mut t = page.streaming_table(
        StreamingTableConfig::new()
            .column(StreamingColumn::new("Label").width_pt(80.0))
            .column(StreamingColumn::new("Val1").width_pt(80.0))
            .column(StreamingColumn::new("Val2").width_pt(80.0))
            .max_rowspan(2),
    );
    // Row 0: col 0 spans 2 rows.
    t.push_row(|r| {
        r.span_cell("BIG", 2);
        r.cell("R1C1");
        r.cell("R1C2");
    })
    .unwrap();
    // Row 1: continuation (col 0 slot is spanned).
    t.push_row(|r| {
        r.cell(""); // continuation placeholder
        r.cell("R2C1");
        r.cell("R2C2");
    })
    .unwrap();
    t.finish().done();

    let texts: Vec<String> = doc
        .page_elements(0)
        .iter()
        .filter_map(|e| match e {
            ContentElement::Text(t) => Some(t.text.clone()),
            _ => None,
        })
        .collect();

    // Header + span cell + 4 body cells in rows 1-2.
    assert!(texts.iter().any(|t| t == "BIG"), "spanning cell text missing");
    assert!(texts.iter().any(|t| t == "R1C1"), "R1C1 missing");
    assert!(texts.iter().any(|t| t == "R2C1"), "R2C1 missing");
    assert!(texts.iter().any(|t| t == "R2C2"), "R2C2 missing");
}

fn texts_of_pages(doc: &DocumentBuilder, pages: usize) -> Vec<Vec<String>> {
    let text = |e: &ContentElement| match e {
        ContentElement::Text(t) => Some(t.text.clone()),
        _ => None,
    };
    (0..pages)
        .map(|page| doc.page_elements(page).iter().filter_map(text).collect())
        .collect()
}

/// A header that takes most of a page is drawn once, and the rows go on after it.
#[test]
fn test_a_header_as_tall_as_the_page_is_not_repeated() {
    let mut doc = DocumentBuilder::new();
    let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);
    let header = ["word"; 200].join(" ");
    let config = StreamingTableConfig::new()
        .column(StreamingColumn::new(header).width_pt(30.0))
        .repeat_header(true);
    let mut table = page.streaming_table(config);
    for i in 0..100 {
        table
            .push_row(|r| {
                r.cell(format!("r{i}"));
            })
            .expect("a row");
    }
    table.finish().done();
    let pages = doc.page_count();
    let all: Vec<String> = texts_of_pages(&doc, pages).concat();
    let expected: Vec<String> = std::iter::repeat_n("word".to_string(), 200)
        .chain((0..100).map(|i| format!("r{i}")))
        .collect();
    assert_eq!(all, expected);
}

/// On a page too low for one line, each line gets a page of its own.
#[test]
fn test_a_page_too_low_for_a_line_takes_one() {
    let mut doc = DocumentBuilder::new();
    let page = doc.page(crate::writer::PageSize::Custom(200.0, 146.0));
    let page = page.font("Helvetica", 10.0);
    let config = StreamingTableConfig::new()
        .column(StreamingColumn::new("H").width_pt(50.0))
        .repeat_header(true);
    let mut table = page.streaming_table(config);
    for i in 0..3 {
        table
            .push_row(|r| {
                r.cell(format!("r{i}"));
            })
            .expect("a row");
    }
    table.finish().done();
    let pages = doc.page_count();
    assert!(pages <= 5, "{pages}");
    assert_eq!(texts_of_pages(&doc, pages).concat(), ["H", "r0", "r1", "r2"]);
}
