use super::*;

fn table_of(rows: &[&[u32]]) -> Table {
    // Each number is a cell's /RowSpan.
    let mut table = Table::new();
    for row in rows {
        let mut r = TableRow::new(false);
        for &span in *row {
            r.cells
                .push(TableCell::new("x".to_string(), false).with_rowspan(span));
        }
        table.rows.push(r);
    }
    table
}

/// A row span that makes the rows fill different numbers of columns where
/// they fill the same number without it is read as 1.
#[test]
fn test_a_row_span_that_unmakes_the_grid_is_read_as_one() {
    let mut table = table_of(&[&[3, 1, 1, 1], &[1, 1, 1, 1], &[1, 1, 1, 1]]);
    drop_spans_that_unmake_the_grid(&mut table);
    assert!(table
        .rows
        .iter()
        .all(|r| r.cells.iter().all(|c| c.rowspan == 1)));
}

/// A span the rows account for is kept: the cell covers its column in the
/// row below, which has one cell fewer.
#[test]
fn test_a_row_span_the_rows_account_for_is_kept() {
    let mut table = table_of(&[&[2, 1, 1], &[1, 1], &[1, 1, 1]]);
    drop_spans_that_unmake_the_grid(&mut table);
    assert_eq!(table.rows[0].cells[0].rowspan, 2);
}
use crate::structure::types::StructTreeRoot;

fn grid(rows: &[&[&str]], col_count: usize) -> Table {
    let rows = rows
        .iter()
        .map(|cells| {
            let mut row = TableRow::new(false);
            for t in *cells {
                row.cells.push(TableCell {
                    text: t.to_string(),
                    spans: Vec::new(),
                    colspan: 1,
                    rowspan: 1,
                    mcids: vec![],
                    bbox: None,
                    is_header: false,
                });
            }
            row
        })
        .collect();
    Table {
        rows,
        has_header: false,
        col_count,
        bbox: None,
        tagged: None,
    }
}

/// A statement of changes in equity is wide and sparse: most rows fill
/// a label and two to four of ten amount columns. Its filled cells are
/// amounts, where prose split into cells is words.
#[test]
fn test_a_sparse_wide_statement_is_a_grid() {
    let e = "";
    let table = grid(
        &[
            &[
                "Balance at 1 January",
                "1,000",
                "250",
                "(40)",
                e,
                e,
                e,
                e,
                "1,210",
                "1,210",
            ],
            &["Profit for the year", e, e, e, e, e, "320", e, "320", "320"],
            &[
                "Other comprehensive income",
                e,
                e,
                "(15)",
                e,
                e,
                e,
                e,
                "(15)",
                "(15)",
            ],
            &["Dividends paid", e, e, e, e, e, "(90)", e, "(90)", "(90)"],
            &["Share-based payments", e, "12", e, e, e, e, e, "12", "12"],
            &[
                "Balance at 31 December",
                "1,000",
                "262",
                "(55)",
                e,
                e,
                "230",
                e,
                "1,437",
                "1,437",
            ],
        ],
        10,
    );
    assert!(table.is_real_grid());
}

/// A table of painted cells with a strip of padding between them reads
/// ten columns, six of them empty in every row: by the four that hold
/// text it is no wide table, and each row's name and roles make it a
/// grid.
#[test]
fn test_empty_padding_columns_do_not_make_a_table_wide() {
    let e = "";
    let rows: Vec<[&str; 10]> = vec![
        ["Ada Quill", e, "—", e, e, "—", e, e, "—", e],
        ["Bo Fenwick", e, "—", e, e, "—", e, e, "Member", e],
        ["Cy Marlow", e, "Member", e, e, "Chair", e, e, "—", e],
        ["Di Thorne", e, "Chair", e, e, "Member", e, e, "—", e],
    ];
    let rows: Vec<&[&str]> = rows.iter().map(|r| &r[..]).collect();
    let table = grid(&rows, 10);
    assert!(table.is_real_grid());
}

/// A row of cells each holding a blank run marks only blank runs, and
/// so does one beside cells marking nothing (a widget's field); a cell
/// with a word, or one marking a figure's image (content but no run),
/// keeps the table, and a table of no run at all is no form's.
#[test]
fn test_a_table_of_blank_runs_marks_only_blank_runs() {
    let marked = |texts: &[&str]| {
        let mut t = grid(&[texts], texts.len());
        for (k, c) in t.rows[0].cells.iter_mut().enumerate() {
            c.mcids.push(k as u32);
            c.spans.push(crate::model::TextSpan {
                text: c.text.clone(),
                ..Default::default()
            });
        }
        t
    };
    assert!(marked(&[" ", " ", "   "]).marks_only_blank_runs());
    assert!(!marked(&[" ", " ", "Lantern"]).marks_only_blank_runs());
    let mut widget = marked(&[" ", " ", " "]);
    widget.rows[0].cells[1].mcids.clear();
    widget.rows[0].cells[1].spans.clear();
    assert!(widget.marks_only_blank_runs(), "a widget's field beside blank runs");
    let mut figure = marked(&[" ", " ", " "]);
    figure.rows[0].cells[1].spans.clear();
    assert!(!figure.marks_only_blank_runs(), "a figure's image");
    assert!(!grid(&[&["", "", ""]], 3).marks_only_blank_runs());
}

/// Two rows of prose cut into ten cells, three columns empty in both:
/// two rows fill a column "down the table" by chance, so every column
/// counts and the fragment is no table.
#[test]
fn test_two_rows_of_prose_with_empty_columns_are_not_a_grid() {
    let e = "";
    let table = grid(
        &[
            &[
                "The council",
                e,
                "met",
                "in",
                e,
                "the",
                "hall",
                e,
                "on",
                "time",
            ],
            &[
                "and voted",
                e,
                "for",
                "the",
                e,
                "new",
                "plan",
                e,
                "by",
                "hand",
            ],
        ],
        10,
    );
    assert!(!table.is_real_grid());
}

#[test]
fn test_chart_tick_labels_are_not_a_grid() {
    // **The other side.** A chart's axis and value labels are numbers
    // in a sparse wide block, with no row labels.
    let e = "";
    let table = grid(
        &[
            &["0", "2", e, "4", e, "6", e, "8", e, e],
            &[e, "0.44", "0.76", e, "0.84", "0.02", e, e, e, e],
            &[e, "0.66", "0.82", e, "0.87", "0.01", e, e, e, e],
            &["15", e, "30", e, "45", e, "60", e, "75", "90"],
        ],
        10,
    );
    assert!(!table.is_real_grid());
}

#[test]
fn test_sparse_wide_prose_is_not_a_grid() {
    // **The other side.** As sparse, but its cells are words.
    let e = "";
    let table = grid(
        &[
            &[
                "The committee",
                e,
                "reviewed",
                e,
                e,
                "the",
                e,
                e,
                "report",
                e,
            ],
            &["and agreed", e, e, "that", e, e, "the", e, e, "plan"],
            &[
                "should be",
                e,
                "adopted",
                e,
                e,
                e,
                "without",
                e,
                "change",
                e,
            ],
            &["in the", e, e, e, "coming", e, "year", e, e, "ahead"],
            &["subject to", e, "review", e, e, "by", e, e, "members", e],
        ],
        10,
    );
    assert!(!table.is_real_grid());
}

/// A block owning `mcid`, with `text` and a distinguishing x position.
fn block_with(mcid: u32, text: &str, x: f32) -> TextBlock {
    TextBlock {
        chars: Vec::new(),
        bbox: Rect::new(x, 100.0, 20.0, 10.0),
        text: text.to_string(),
        avg_font_size: 10.0,
        dominant_font: "Helvetica".to_string(),
        is_bold: false,
        is_italic: false,
        mcid: Some(mcid),
        sequence: 0,
        bdc_seq: 0,
        rotation_degrees: 0.0,
        page_rotation_applied: 0,
    }
}

/// The index visits each block once and keeps them in page order.
///
/// `extract_cell` answered "which blocks belong to this MCID?" by
/// scanning every block on the page, once per MCID the cell owns — so work
/// per cell was (MCIDs it owns) × (blocks on the page), and a table
/// covering the page made both numbers large at the same time.
///
/// The issue asks for "a **block-visit counter** grows linearly, not
/// quadratically, over 10/50/200 blocks". **The counter is not needed,
/// because the scan is no longer expressible**: `extract_cell` now takes a
/// `BlockIndex` rather than a `&[TextBlock]`, so it has nothing to scan.
/// That is a stronger statement than a measured count — a counter says the
/// scan did not happen this time, the type says it cannot happen. What is
/// left to check is that the index itself is one pass and preserves the
/// order the scan walked in, which is what makes the output identical.
#[test]
fn test_mcid_index_is_one_pass_and_keeps_page_order() {
    let blocks = vec![
        block_with(7, "first", 10.0),
        block_with(3, "other", 30.0),
        block_with(7, "second", 50.0),
        block_with(7, "third", 70.0),
    ];
    let index = index_blocks_by_mcid(&blocks);

    assert_eq!(index.len(), 2, "one entry per distinct mcid");
    let seven: Vec<&str> = index[&7].iter().map(|b| b.text.as_str()).collect();
    assert_eq!(
        seven,
        ["first", "second", "third"],
        "blocks keep the order they appeared in — the scan walked the page \
             forwards, and `first` is the one it stopped at"
    );
    assert_eq!(index[&3].len(), 1);
}

/// A block with no `/MCID` is not indexed, and cannot be reached by any
/// lookup. The scan skipped it the same way, via `if let Some(block_mcid)`.
#[test]
fn test_block_with_no_mcid_is_not_indexed() {
    let mut orphan = block_with(0, "untagged", 10.0);
    orphan.mcid = None;
    let blocks = vec![orphan, block_with(1, "tagged", 30.0)];
    let index = index_blocks_by_mcid(&blocks);
    assert_eq!(index.len(), 1, "only the tagged block is reachable");
    assert!(index.contains_key(&1));
}

/// The index answers nothing for an MCID no block owns, which is the case
/// a cell hits when its marked-content reference names another page's
/// stream — the scan's "no block matched" outcome.
#[test]
fn test_unowned_mcid_has_no_entry() {
    let blocks = [block_with(1, "a", 10.0)];
    let index = index_blocks_by_mcid(&blocks);
    assert!(!index.contains_key(&99));
}

/// A span drawn on a `/Rotate 90` page, whose `bbox` span postprocessing
/// has already mapped into the displayed frame.
fn rotated_page_span() -> crate::model::TextSpan {
    crate::model::TextSpan {
        text: "Cell".to_string(),
        mcid: Some(0),
        // Tall and narrow: the run displays reading up the page.
        bbox: Rect::new(200.0, 300.0, 18.0, 87.0),
        rotation_degrees: 90.0,
        page_rotation_applied: 90,
        ..Default::default()
    }
}

/// A rectangle and the page rotation folded into it are one fact in two
/// fields, and both conversions in this module must carry both.
///
/// An earlier report's third item: `bbox` was copied while the applied rotation was
/// hardcoded to `0`, so the rebuilt span claimed a rectangle in the raw
/// frame that was in fact already mapped. `TextSpan::page_bbox` then
/// rotates it a second time and the cell lands somewhere plausible and
/// wrong — silently, because every field involved still holds a legal
/// value.
///
/// The assertion is stated as the round trip rather than as field equality:
/// what has to hold is that the rectangle survives, and `page_bbox()` is
/// the accessor that reads the pair.
#[test]
fn test_frame_a_bbox_is_in_travels_with_it_through_a_cell() {
    let span = rotated_page_span();

    // The premise, and it is what makes the test discriminate: the applied
    // rotation changes where `page_bbox()` lands. `page_bbox` pivots the run
    // frame about the image of the run origin under the page rotation, so
    // dropping the field moves that pivot from one corner of the mapped rect
    // to another. If these two agreed, the assertions below would hold
    // however the conversions were written.
    let mut without = span.clone();
    without.page_rotation_applied = 0;
    assert_ne!(
        span.page_bbox(),
        without.page_bbox(),
        "the applied rotation must change the displayed rect, or this test \
             cannot tell a carried field from a dropped one"
    );

    let block = span_to_cell_block(&span);
    assert_eq!(
        block.page_rotation_applied, 90,
        "the block took the rectangle; it must take the frame with it"
    );

    let rebuilt = cell_block_to_span(&block, block.text.clone());
    assert_eq!(rebuilt.bbox, span.bbox, "the rectangle itself is copied unchanged");
    assert_eq!(
        rebuilt.page_bbox(),
        span.page_bbox(),
        "a cell span must display where its source span displays. Dropping \
             the applied rotation makes `page_bbox()` rotate an already-mapped \
             rect, which is the failure this pairing exists to prevent."
    );
}

/// The counter-case, and the reason the field cannot simply be forced to
/// the source's value: a run rotated by its *text matrix* on an unrotated
/// page has `rotation_degrees == 90` and `page_rotation_applied == 0`, and
/// its `bbox` really is in the raw frame. `page_bbox()` must still rotate
/// that one.
#[test]
fn test_text_matrix_rotation_on_an_unrotated_page_is_still_rotated() {
    let span = crate::model::TextSpan {
        text: "Cell".to_string(),
        mcid: Some(0),
        bbox: Rect::new(200.0, 300.0, 87.0, 18.0),
        rotation_degrees: 90.0,
        page_rotation_applied: 0,
        ..Default::default()
    };

    assert_ne!(
        span.page_bbox(),
        span.bbox,
        "premise: this rect is raw, so its displayed form differs"
    );

    let block = span_to_cell_block(&span);
    assert_eq!(block.page_rotation_applied, 0);
    let rebuilt = cell_block_to_span(&block, block.text.clone());
    assert_eq!(
        rebuilt.page_bbox(),
        span.page_bbox(),
        "carrying the pair must not turn an unmapped rect into a mapped one"
    );
}

#[test]
fn test_table_new() {
    let table = Table::new();
    assert!(table.is_empty());
    assert_eq!(table.col_count, 0);
    assert!(!table.has_header);
    assert!(table.bbox.is_none());
}

#[test]
fn test_table_bbox() {
    let mut table = Table::new();
    assert!(table.bbox.is_none());

    table.bbox = Some(Rect::new(10.0, 20.0, 100.0, 50.0));
    assert!(table.bbox.is_some());
    let bbox = table.bbox.unwrap();
    assert_eq!(bbox.x, 10.0);
    assert_eq!(bbox.y, 20.0);
    assert_eq!(bbox.width, 100.0);
    assert_eq!(bbox.height, 50.0);
}

#[test]
fn test_table_row_new() {
    let header_row = TableRow::new(true);
    assert!(header_row.is_header);
    assert!(header_row.cells.is_empty());

    let body_row = TableRow::new(false);
    assert!(!body_row.is_header);
}

#[test]
fn test_table_cell_new() {
    let cell = TableCell::new("Hello".to_string(), false);
    assert_eq!(cell.text, "Hello");
    assert!(!cell.is_header);
    assert_eq!(cell.colspan, 1);
    assert_eq!(cell.rowspan, 1);
    assert!(cell.mcids.is_empty());
}

#[test]
fn test_table_cell_with_spans() {
    let cell = TableCell::new("Data".to_string(), false)
        .with_colspan(2)
        .with_rowspan(3);

    assert_eq!(cell.colspan, 2);
    assert_eq!(cell.rowspan, 3);
}

#[test]
fn test_table_cell_header() {
    let cell = TableCell::new("Header".to_string(), true);
    assert!(cell.is_header);
}

#[test]
fn test_table_row_add_cells() {
    let mut row = TableRow::new(false);
    row.add_cell(TableCell::new("Cell1".to_string(), false));
    row.add_cell(TableCell::new("Cell2".to_string(), false));

    assert_eq!(row.cells.len(), 2);
    assert_eq!(row.cells[0].text, "Cell1");
    assert_eq!(row.cells[1].text, "Cell2");
}

#[test]
fn test_table_add_rows() {
    let mut table = Table::new();
    let mut row1 = TableRow::new(false);
    row1.add_cell(TableCell::new("A".to_string(), false));
    row1.add_cell(TableCell::new("B".to_string(), false));

    table.add_row(row1);
    assert_eq!(table.col_count, 2);
    assert_eq!(table.rows.len(), 1);
}

#[test]
fn test_table_has_header() {
    let mut table = Table::new();
    assert!(!table.has_header);

    table.has_header = true;
    assert!(table.has_header);
}

// ============================================================================
// find_table_elements() tests
// ============================================================================

/// Helper: create a minimal Table StructElem with MarkedContentRefs on a given page
fn make_table_elem(page: u32, mcids: &[u32]) -> StructElem {
    let mut table = StructElem::new(StructType::Table);
    let mut tr = StructElem::new(StructType::TR);
    for &mcid in mcids {
        let mut td = StructElem::new(StructType::TD);
        td.add_child(StructChild::MarkedContentRef {
            mcid,
            page,
            scope: crate::structure::McidScope::Page(page),
        });
        tr.add_child(StructChild::StructElem(Box::new(td)));
    }
    table.add_child(StructChild::StructElem(Box::new(tr)));
    table
}

#[test]
fn test_find_table_elements_finds_table_on_matching_page() {
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(make_table_elem(0, &[1, 2]));

    let tables = find_table_elements(&tree, 0);
    assert_eq!(tables.len(), 1);
    assert_eq!(tables[0].struct_type, StructType::Table);
}

#[test]
fn test_find_table_elements_skips_table_on_different_page() {
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(make_table_elem(1, &[1, 2]));

    let tables = find_table_elements(&tree, 0);
    assert!(tables.is_empty());
}

#[test]
fn test_find_table_elements_empty_tree() {
    let tree = StructTreeRoot::new();
    let tables = find_table_elements(&tree, 0);
    assert!(tables.is_empty());
}

#[test]
fn test_find_table_elements_multiple_tables() {
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(make_table_elem(0, &[1, 2]));
    tree.add_root_element(make_table_elem(0, &[3, 4]));

    let tables = find_table_elements(&tree, 0);
    assert_eq!(tables.len(), 2);
}

#[test]
fn test_find_table_elements_nested_in_section() {
    let mut tree = StructTreeRoot::new();
    let mut sect = StructElem::new(StructType::Sect);
    sect.add_child(StructChild::StructElem(Box::new(make_table_elem(0, &[1]))));
    tree.add_root_element(sect);

    let tables = find_table_elements(&tree, 0);
    assert_eq!(tables.len(), 1);
}

#[test]
fn test_find_table_elements_table_with_page_attribute() {
    let mut tree = StructTreeRoot::new();
    let mut table = StructElem::new(StructType::Table);
    table.page = Some(2);
    // No MarkedContentRef children, but page attribute matches
    tree.add_root_element(table);

    let tables = find_table_elements(&tree, 2);
    assert_eq!(tables.len(), 1);
}

#[test]
fn test_find_table_elements_mixed_pages() {
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(make_table_elem(0, &[1]));
    tree.add_root_element(make_table_elem(1, &[2]));
    tree.add_root_element(make_table_elem(0, &[3]));

    let page0_tables = find_table_elements(&tree, 0);
    assert_eq!(page0_tables.len(), 2);

    let page1_tables = find_table_elements(&tree, 1);
    assert_eq!(page1_tables.len(), 1);
}

// ============================================================================
// find_table_elements_all_pages() — equivalence with the per-page walk
// ============================================================================

/// The single-walk all-pages bucketing must match, per page, the per-page
/// `find_table_elements` walk it replaces.
#[test]
fn test_find_table_elements_all_pages_matches_per_page() {
    let mut tree = StructTreeRoot::new();
    // page 0: two tables (one nested in a section), page 1: one table,
    // plus a page-attribute-only table on page 2.
    tree.add_root_element(make_table_elem(0, &[1, 2]));
    let mut sect = StructElem::new(StructType::Sect);
    sect.add_child(StructChild::StructElem(Box::new(make_table_elem(0, &[3]))));
    tree.add_root_element(sect);
    tree.add_root_element(make_table_elem(1, &[4]));
    let mut page_attr_table = StructElem::new(StructType::Table);
    page_attr_table.page = Some(2);
    tree.add_root_element(page_attr_table);

    let all = find_table_elements_all_pages(&tree);
    for page in 0..4u32 {
        let per_page = find_table_elements(&tree, page);
        let bucket = all.get(&page).cloned().unwrap_or_default();
        assert_eq!(
            bucket.len(),
            per_page.len(),
            "page {page}: bucket count must match per-page walk"
        );
        for (b, p) in bucket.iter().zip(per_page.iter()) {
            // same DFS pre-order ⇒ structurally identical elements
            assert_eq!(b.struct_type, p.struct_type);
            assert_eq!(b.page, p.page);
            assert_eq!(b.children.len(), p.children.len());
        }
    }
}

/// A table with content on several pages is held once: every page's
/// bucket shares the one subtree.
#[test]
fn test_a_table_on_many_pages_is_held_once_for_all_of_them() {
    let mut tree = StructTreeRoot::new();
    let mut table = StructElem::new(StructType::Table);
    for page in 0..5u32 {
        let row = make_table_elem(page, &[page]);
        table.add_child(StructChild::StructElem(Box::new(row)));
    }
    tree.add_root_element(table);
    let shared = find_shared_table_elements_all_pages(&tree);
    assert_eq!(shared.len(), 5, "a bucket for each page the table is on");
    let first = &shared[&0][0];
    for page in 1..5u32 {
        assert!(
            std::sync::Arc::ptr_eq(first, &shared[&page][0]),
            "page {page} holds its own copy"
        );
    }
    // The owned form still gives each page its table.
    let owned = find_table_elements_all_pages(&tree);
    assert!((0..5u32).all(|p| owned[&p].len() == 1));
}

#[test]
fn test_find_table_elements_all_pages_empty_tree() {
    let tree = StructTreeRoot::new();
    assert!(find_table_elements_all_pages(&tree).is_empty());
}

// ============================================================================
// element_has_page_content() tests
// ============================================================================

#[test]
fn test_element_has_page_content_via_mcid() {
    let mut elem = StructElem::new(StructType::P);
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 3,
        scope: crate::structure::McidScope::Page(3),
    });

    assert!(element_has_page_content(&elem, 3));
    assert!(!element_has_page_content(&elem, 0));
}

#[test]
fn test_element_has_page_content_via_page_attribute() {
    let mut elem = StructElem::new(StructType::P);
    elem.page = Some(5);

    assert!(element_has_page_content(&elem, 5));
    assert!(!element_has_page_content(&elem, 0));
}

#[test]
fn test_element_has_page_content_recursive() {
    let mut parent = StructElem::new(StructType::Sect);
    let mut child = StructElem::new(StructType::P);
    child.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 2,
        scope: crate::structure::McidScope::Page(2),
    });
    parent.add_child(StructChild::StructElem(Box::new(child)));

    assert!(element_has_page_content(&parent, 2));
    assert!(!element_has_page_content(&parent, 0));
}

#[test]
fn test_element_has_page_content_empty() {
    let elem = StructElem::new(StructType::P);
    assert!(!element_has_page_content(&elem, 0));
}

#[test]
fn test_element_has_page_content_object_ref_ignored() {
    let mut elem = StructElem::new(StructType::P);
    elem.add_child(StructChild::ObjectRef(1, 0));
    assert!(!element_has_page_content(&elem, 0));
}

// ============================================================================
// extract_table_from_spans() tests
// ============================================================================

/// A row whose cells hold several lines is written a line at a time:
/// each line holds what every cell has on that baseline.
#[test]
fn test_a_row_of_several_lines_is_written_a_line_at_a_time() {
    let run = |text: &str, x: f32, y: f32| {
        let mut s = make_text_span(text, None);
        s.bbox = Rect::new(x, y, 6.0 * text.len() as f32, 10.0);
        s
    };
    let cell = |runs: Vec<crate::model::TextSpan>| {
        let text = runs
            .iter()
            .map(|r| r.text.clone())
            .collect::<Vec<_>>()
            .join("\n");
        let mut c = TableCell::new(text, false);
        c.spans = runs;
        c
    };
    let mut row = TableRow::new(false);
    row.add_cell(cell(vec![run("Hires", 0.0, 700.0), run("Visitors", 0.0, 688.0)]));
    row.add_cell(cell(vec![run("290", 100.0, 700.0), run("70", 100.0, 688.0)]));
    row.add_cell(cell(vec![run("860", 200.0, 700.0), run("1210", 200.0, 688.0)]));
    let mut table = Table::new();
    table.add_row(row);
    let text = table.render_text();
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(lines, vec!["Hires 290 860", "Visitors 70 1210"], "{text}");
}

/// A row written a line at a time whose last cell wraps a word with a
/// hyphen, and whose first cell has a line of its own on the cell's
/// next line: the word is closed in its cell, not over the first
/// cell's line that the written text puts after the hyphen; whether
/// the hyphen stays is the one hyphen policy's to say.
#[test]
fn test_a_cells_wrap_is_closed_in_its_cell_before_another_cells_line() {
    let run = |text: &str, x: f32, y: f32| {
        let mut s = make_text_span(text, None);
        s.bbox = Rect::new(x, y, 6.0 * text.len() as f32, 10.0);
        s
    };
    let cell = |runs: Vec<crate::model::TextSpan>| {
        let text = runs
            .iter()
            .map(|r| r.text.clone())
            .collect::<Vec<_>>()
            .join("\n");
        let mut c = TableCell::new(text, false);
        c.spans = runs;
        c
    };
    let mut row = TableRow::new(false);
    row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
    row.add_cell(cell(vec![
        run("lorem ipsum do-", 200.0, 700.0),
        run("lor sit.", 200.0, 688.0),
    ]));
    let mut table = Table::new();
    table.add_row(row);
    let text = table.render_text();
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert_eq!(lines, vec!["lorem ipsum dolor", "label sit."], "{text}");
    // The first cell's line set between the cell's two lines, on a
    // baseline of its own.
    let mut row = TableRow::new(false);
    row.add_cell(cell(vec![run("label", 0.0, 692.5)]));
    row.add_cell(cell(vec![
        run("lorem ipsum do-", 200.0, 700.0),
        run("lor sit.", 200.0, 685.0),
    ]));
    let mut table = Table::new();
    table.add_row(row);
    let text = table.render_text();
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert!(text.contains("dolor") && !text.contains("do-"), "{text}");
    // A compound the table draws whole elsewhere keeps its hyphen at the
    // wrap: the one hyphen policy decides, with the table's own words
    // as witnesses.
    let mut row = TableRow::new(false);
    row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
    row.add_cell(cell(vec![
        run("a self-", 200.0, 700.0),
        run("contained unit", 200.0, 688.0),
    ]));
    let mut witness = TableRow::new(false);
    witness.add_cell(cell(vec![run("one", 0.0, 660.0)]));
    witness.add_cell(cell(vec![run("a self-contained part", 200.0, 660.0)]));
    let mut table = Table::new();
    table.add_row(row);
    table.add_row(witness);
    let text = table.render_text();
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    assert!(
        lines.first().is_some_and(|l| l == "a self-contained") && lines[1] == "label unit",
        "{text}"
    );
    // A guard: the page's witnesses, given, are taken as given; the
    // page gathers its tables' runs into them itself, once.
    let none = std::collections::HashSet::new();
    let text = table.render_text_with(Some(&none), false);
    assert!(text.contains("a selfcontained"), "{text}");
    // A compound the page draws elsewhere keeps its hyphen, and a
    // document that declares its hyphens keeps every U+002D at a wrap.
    let mut row = TableRow::new(false);
    row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
    row.add_cell(cell(vec![
        run("a self-", 200.0, 700.0),
        run("contained unit", 200.0, 688.0),
    ]));
    let mut table = Table::new();
    table.add_row(row);
    let page: std::collections::HashSet<String> = ["self-contained".to_string()].into();
    let text = table.render_text_with(Some(&page), false);
    assert!(text.contains("a self-contained"), "{text}");
    let text = table.render_text_with(None, true);
    assert!(text.contains("a self-contained"), "{text}");
    // A cell beside it on the line: the hyphen is not at a written
    // line's end, and stays.
    let mut row = TableRow::new(false);
    row.add_cell(cell(vec![run("label", 0.0, 688.0)]));
    row.add_cell(cell(vec![
        run("lorem ipsum do-", 200.0, 700.0),
        run("lor sit.", 200.0, 688.0),
    ]));
    row.add_cell(cell(vec![run("9", 400.0, 700.0)]));
    let mut table = Table::new();
    table.add_row(row);
    assert!(table.render_text().contains("do-"), "{}", table.render_text());
}

fn make_text_span(text: &str, mcid: Option<u32>) -> crate::model::TextSpan {
    use crate::layout::text_block::{Color, FontWeight};

    crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: text.to_string(),
        bbox: Rect::new(0.0, 0.0, 50.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    }
}

#[test]
fn test_extract_table_from_spans_basic() {
    // Build a simple Table > TR > [TD, TD] structure
    let mut table_elem = StructElem::new(StructType::Table);
    let mut tr = StructElem::new(StructType::TR);
    let mut td1 = StructElem::new(StructType::TD);
    td1.add_child(StructChild::MarkedContentRef {
        mcid: 10,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut td2 = StructElem::new(StructType::TD);
    td2.add_child(StructChild::MarkedContentRef {
        mcid: 11,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    tr.add_child(StructChild::StructElem(Box::new(td1)));
    tr.add_child(StructChild::StructElem(Box::new(td2)));
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    let spans = vec![
        make_text_span("Hello", Some(10)),
        make_text_span("World", Some(11)),
        make_text_span("Unrelated", Some(99)),
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(result.rows.len(), 1);
    assert_eq!(result.rows[0].cells.len(), 2);
    assert_eq!(result.rows[0].cells[0].text, "Hello");
    assert_eq!(result.rows[0].cells[1].text, "World");
}

/// A tagged cell's `/ColSpan` and `/RowSpan` attributes (Table 349) are
/// its spans; read as one-by-one, a merged header cell pushed every cell
/// after it one column left.
#[test]
fn test_a_tagged_cells_col_and_row_span_are_read() {
    let mut table_elem = StructElem::new(StructType::Table);
    let mut tr = StructElem::new(StructType::TR);
    let mut th = StructElem::new(StructType::TH);
    th.attributes
        .insert("ColSpan".to_string(), crate::object::Object::Integer(2));
    th.attributes
        .insert("RowSpan".to_string(), crate::object::Object::Integer(3));
    th.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    tr.add_child(StructChild::StructElem(Box::new(th)));
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));
    let spans = vec![make_text_span("Year", Some(1))];
    // One row: the span ends with the rows the table holds.
    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(result.rows[0].cells[0].colspan, 2);
    assert_eq!(result.rows[0].cells[0].rowspan, 1);
    // The rows it spans, and it spans them.
    for _ in 0..2 {
        let mut row = StructElem::new(StructType::TR);
        row.add_child(StructChild::StructElem(Box::new(StructElem::new(StructType::TD))));
        table_elem.add_child(StructChild::StructElem(Box::new(row)));
    }
    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(result.rows[0].cells[0].colspan, 2);
    assert_eq!(result.rows[0].cells[0].rowspan, 3);
}

/// A header cell tagged `/RowSpan 5` over a table of two rows of four
/// cells each is not a span over its column: the second row has its four
/// cells, so the span is read as 1 and the row stays under its headers.
#[test]
fn test_a_tagged_row_span_over_rows_that_have_all_their_cells_is_read_as_one() {
    let mut table_elem = StructElem::new(StructType::Table);
    let mut head = StructElem::new(StructType::TR);
    for k in 0..4 {
        let mut th = StructElem::new(StructType::TH);
        if k == 0 {
            th.attributes
                .insert("RowSpan".to_string(), crate::object::Object::Integer(5));
        }
        head.add_child(StructChild::StructElem(Box::new(th)));
    }
    let mut body = StructElem::new(StructType::TR);
    for _ in 0..4 {
        body.add_child(StructChild::StructElem(Box::new(StructElem::new(StructType::TD))));
    }
    table_elem.add_child(StructChild::StructElem(Box::new(head)));
    table_elem.add_child(StructChild::StructElem(Box::new(body)));
    let result = extract_table_from_spans(&table_elem, &[]).unwrap();
    assert_eq!(result.rows[0].cells[0].rowspan, 1);
    let (placed, width) = result.placements();
    assert_eq!(width, 4);
    assert_eq!(placed[1][0].0, 0, "the body row begins in the first column");
}

/// A cell whose one run lies `left` points from its box's left edge and
/// ends `right` points from its right edge (box 100 wide at x=0).
fn drawn_cell(text: &str, run_left: f32, run_width: f32) -> TableCell {
    let mut cell = TableCell::new(text.to_string(), false);
    let mut span = make_text_span(text, None);
    span.bbox = Rect::new(run_left, 0.0, run_width, 12.0);
    cell.spans = vec![span];
    cell.bbox = Some(Rect::new(0.0, 0.0, 100.0, 12.0));
    cell
}

fn table_of_columns(rows: &[[TableCell; 2]]) -> Table {
    let mut table = Table::new();
    for r in rows {
        let mut row = TableRow::new(false);
        row.cells.extend(r.iter().cloned());
        table.rows.push(row);
    }
    table.col_count = 2;
    table
}

/// Alignment is read from where the runs are drawn: a column whose runs
/// end on one line is right-aligned whatever its characters are
/// (currency signs and digits of any script included), and a column
/// whose runs begin on one line is not.
#[test]
fn test_a_column_is_right_aligned_where_its_runs_are_drawn_flush_right() {
    let flush_right = table_of_columns(&[
        [
            drawn_cell("Item", 2.0, 20.0),
            drawn_cell("\u{a5}9", 80.0, 18.0),
        ],
        [
            drawn_cell("Total", 2.0, 20.0),
            drawn_cell("\u{a5}1,234", 50.0, 48.0),
        ],
    ]);
    let text = flush_right.render_text();
    assert!(
        text.lines()
            .any(|l| l.ends_with("\u{a5}9") && l.contains("  ")),
        "{text:?}"
    );
    let digits = table_of_columns(&[
        [drawn_cell("a", 2.0, 5.0), drawn_cell("\u{661}", 85.0, 13.0)],
        [
            drawn_cell("b", 2.0, 5.0),
            drawn_cell("\u{661}\u{662}\u{663}\u{664}", 40.0, 58.0),
        ],
    ]);
    let text = digits.render_text();
    assert!(text.lines().next().unwrap().trim_end().ends_with('\u{661}'), "{text:?}");
    let first = text.lines().next().unwrap();
    let second = text.lines().nth(1).unwrap();
    assert_eq!(first.chars().count(), second.chars().count(), "{text:?}");
    // The first row's figure is pushed right of where the second begins.
    let col = |l: &str| {
        l.chars()
            .position(|c| ('\u{661}'..='\u{664}').contains(&c))
            .unwrap()
    };
    assert!(col(first) > col(second), "{text:?}");
}

/// A table's text gathers each cell's lines once, for its column's width
/// and its row alike.
#[test]
fn test_each_cell_s_lines_are_gathered_once_to_render_a_table() {
    for rows in [3usize, 24] {
        let body: Vec<[TableCell; 2]> = (0..rows)
            .map(|r| {
                [
                    drawn_cell(&format!("Row {r}"), 2.0, 30.0),
                    drawn_cell("1.5", 80.0, 15.0),
                ]
            })
            .collect();
        let table = table_of_columns(&body);
        crate::work::reset();
        let text = table.render_text();
        assert_eq!(text.lines().count(), rows, "{text:?}");
        assert_eq!(
            crate::work::count(crate::work::Work::CellLineGathers),
            2 * rows,
            "{rows} rows of two cells"
        );
    }
}

#[test]
fn test_a_column_whose_runs_begin_on_one_line_is_left_aligned() {
    let left = table_of_columns(&[
        [drawn_cell("a", 2.0, 5.0), drawn_cell("12", 4.0, 14.0)],
        [drawn_cell("b", 2.0, 5.0), drawn_cell("12345", 4.0, 35.0)],
    ]);
    let text = left.render_text();
    let start = |l: &str| l.chars().position(|c| c == '1').unwrap();
    let (first, second) = (text.lines().next().unwrap(), text.lines().nth(1).unwrap());
    assert_eq!(start(first), start(second), "{text:?}");
}

#[test]
fn test_extract_table_from_spans_no_matching_mcids() {
    let mut table_elem = StructElem::new(StructType::Table);
    let mut tr = StructElem::new(StructType::TR);
    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 10,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    tr.add_child(StructChild::StructElem(Box::new(td)));
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    // Spans have different MCIDs
    let spans = vec![make_text_span("Other", Some(99))];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(result.rows.len(), 1);
    assert_eq!(result.rows[0].cells[0].text, ""); // No matching content
}

#[test]
fn test_extract_table_from_spans_filters_no_mcid_spans() {
    let mut table_elem = StructElem::new(StructType::Table);
    let mut tr = StructElem::new(StructType::TR);
    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 5,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    tr.add_child(StructChild::StructElem(Box::new(td)));
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    // Mix of spans with and without MCIDs
    let spans = vec![
        make_text_span("No MCID", None),
        make_text_span("Has MCID", Some(5)),
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(result.rows[0].cells[0].text, "Has MCID");
}

#[test]
fn test_extract_table_from_spans_with_thead() {
    let mut table_elem = StructElem::new(StructType::Table);

    // THead > TR > TH
    let mut thead = StructElem::new(StructType::THead);
    let mut hdr_tr = StructElem::new(StructType::TR);
    let mut th = StructElem::new(StructType::TH);
    th.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    hdr_tr.add_child(StructChild::StructElem(Box::new(th)));
    thead.add_child(StructChild::StructElem(Box::new(hdr_tr)));
    table_elem.add_child(StructChild::StructElem(Box::new(thead)));

    // TBody > TR > TD
    let mut tbody = StructElem::new(StructType::TBody);
    let mut body_tr = StructElem::new(StructType::TR);
    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    body_tr.add_child(StructChild::StructElem(Box::new(td)));
    tbody.add_child(StructChild::StructElem(Box::new(body_tr)));
    table_elem.add_child(StructChild::StructElem(Box::new(tbody)));

    let spans = vec![
        make_text_span("Header", Some(1)),
        make_text_span("Data", Some(2)),
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert!(result.has_header);
    assert_eq!(result.rows.len(), 2);
    assert!(result.rows[0].is_header);
    assert!(!result.rows[1].is_header);
    assert_eq!(result.rows[0].cells[0].text, "Header");
    assert_eq!(result.rows[1].cells[0].text, "Data");
}

#[test]
fn test_extract_table_from_spans_empty_table() {
    let table_elem = StructElem::new(StructType::Table);
    let spans: Vec<crate::model::TextSpan> = vec![];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert!(result.is_empty());
}

/// Regression test for issue-336-example: adjacent MCID spans (gap ≤ 0) must NOT
/// have a space inserted between them.  The PDF stores e.g. "Q" (MCID 1) and "（"
/// (MCID 2) as separate marked-content runs that abut each other on the same line.
/// Before the fix, extract_cell always inserted a space between any two MCID blocks,
/// producing "Q （peu/d）" instead of the correct "Q（peu/d）".
#[test]
fn test_extract_cell_adjacent_mcid_spans_no_space() {
    use crate::layout::text_block::{Color, FontWeight};

    // Build TD > [MCID 1, MCID 2, MCID 3]  (three adjacent spans on the same line)
    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 3,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    let mut table_elem = StructElem::new(StructType::Table);
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    // Exact coordinates from issue-336 page 0 (Q（peu/d） column header):
    //   "Q"     x=345.79 w=8.22  end=354.01
    //   "（"    x=353.83 w=10.56 end=364.39   gap=-0.18 (overlap → no space)
    //   "peu/d" x=364.39 w=25.24             gap=0.00  (touching → no space)
    let base = crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: String::new(),
        bbox: Rect::new(0.0, 678.0, 0.0, 10.56),
        font_name: "Test".to_string(),
        font_size: 10.56,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    };
    let spans = vec![
        crate::model::TextSpan {
            text: "Q".into(),
            bbox: Rect::new(345.79, 678.0, 8.22, 10.56),
            mcid: Some(1),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "（".into(),
            bbox: Rect::new(353.83, 678.0, 10.56, 10.56),
            mcid: Some(2),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "peu/d".into(),
            bbox: Rect::new(364.39, 678.0, 25.24, 10.56),
            mcid: Some(3),
            mcid_scope: None,
            ..base.clone()
        },
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(
        result.rows[0].cells[0].text, "Q（peu/d",
        "adjacent MCID spans must not get a space inserted between them"
    );
}

/// Companion test: MCID spans on different lines (multi-line cell) DO get a space.
#[test]
fn test_extract_cell_multiline_mcid_spans_have_space() {
    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    let mut table_elem = StructElem::new(StructType::Table);
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    let base = crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: String::new(),
        bbox: Rect::new(0.0, 0.0, 0.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: crate::model::FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: crate::model::Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    };
    // Line 1: "Hello" ends at x=100, y=200.  Line 2: "World" starts at x=10, y=188.
    // y_diff = 12 > line_h * 0.5 = 6 → different lines → space inserted.
    let spans = vec![
        crate::model::TextSpan {
            text: "Hello".into(),
            bbox: Rect::new(10.0, 200.0, 90.0, 12.0),
            mcid: Some(1),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "World".into(),
            bbox: Rect::new(10.0, 188.0, 90.0, 12.0),
            mcid: Some(2),
            mcid_scope: None,
            ..base.clone()
        },
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(result.rows[0].cells[0].text, "Hello World");
}

/// The synthesized `cell.spans` on the tagged-PDF (MCID→TextBlock) path must
/// carry per-block `font_weight`/`is_italic`, otherwise the markdown/HTML
/// table renderers can't emit bold/italic markers and silently fall back to
/// plain text. Also asserts the inter-line space is carried into the span
/// text so renderers reconstructing from spans don't glue tokens across a
/// wrapped line.
#[test]
fn test_extract_cell_spans_carry_bold_italic_and_spacing() {
    use crate::layout::text_block::{Color, FontWeight};

    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    let mut table_elem = StructElem::new(StructType::Table);
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    let base = crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: String::new(),
        bbox: Rect::new(0.0, 0.0, 0.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    };
    // Line 1: bold "Bold" (y=200).  Line 2 (wrapped): italic "Italic" (y=188).
    let spans = vec![
        crate::model::TextSpan {
            text: "Bold".into(),
            bbox: Rect::new(10.0, 200.0, 40.0, 12.0),
            font_weight: FontWeight::Bold,
            mcid: Some(1),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "Italic".into(),
            bbox: Rect::new(10.0, 188.0, 40.0, 12.0),
            is_italic: true,
            mcid: Some(2),
            mcid_scope: None,
            ..base.clone()
        },
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    let cell = &result.rows[0].cells[0];
    assert_eq!(cell.spans.len(), 2, "both MCID blocks must yield a span");
    assert_eq!(cell.spans[0].text, "Bold");
    assert!(
        matches!(cell.spans[0].font_weight, FontWeight::Bold),
        "bold block must propagate FontWeight::Bold into the synthesized span"
    );
    assert!(!cell.spans[0].is_italic, "non-italic block must not be italic");
    assert!(
        matches!(cell.spans[1].font_weight, FontWeight::Normal),
        "non-bold block must stay FontWeight::Normal"
    );
    assert!(
        cell.spans[1].is_italic,
        "italic block must propagate is_italic into the synthesized span"
    );
    assert_eq!(
        cell.spans[1].text, " Italic",
        "wrapped-line span must carry the leading inter-block space (review #533)"
    );
}

#[test]
fn test_extract_cell_spans_carry_rotation_degrees() {
    use crate::layout::text_block::{Color, FontWeight};

    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    let mut table_elem = StructElem::new(StructType::Table);
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    let span = crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        mirrored: false,
        page_rotation_applied: 0,
        artifact_type: None,
        text: "Rotated".into(),
        bbox: Rect::new(10.0, 200.0, 40.0, 12.0),
        font_name: "Test".to_string(),
        font_size: 12.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: Some(1),
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 90.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    };

    let result = extract_table_from_spans(&table_elem, &[span]).unwrap();
    let cell = &result.rows[0].cells[0];
    assert_eq!(cell.spans.len(), 1);
    assert_eq!(
        cell.spans[0].rotation_degrees, 90.0,
        "cell span re-synthesis must carry the source block's rotation through, \
             not silently reset it to 0.0"
    );
}

/// CJK + fullwidth operator with a gap that *exceeds* the 0.15em threshold must
/// still suppress space insertion — this exercises the new CJK-suppression branch
/// added in fix an earlier report (the `test_extract_cell_adjacent_mcid_spans_no_space` test
/// above only covers the gap ≤ threshold path, which never reaches this branch).
#[test]
fn test_extract_cell_cjk_fullwidth_gap_suppresses_space() {
    use crate::layout::text_block::{Color, FontWeight};

    // Build: TD with three MCIDs: "数" (CJK), "≤" (math op), "量" (CJK)
    // Place them with a gap of 3.0 pt (> font_size * 0.15 = 1.5 for 10 pt font)
    // so the gap branch fires, then the CJK suppression should prevent a space.
    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 10,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 11,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 12,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    let mut table_elem = StructElem::new(StructType::Table);
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    let base = crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: String::new(),
        bbox: Rect::new(0.0, 100.0, 0.0, 10.0),
        font_name: "Test".to_string(),
        font_size: 10.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    };
    // "数" ends at x=10+10=20; "≤" starts at x=23 → gap=3.0 > 1.5 → gap branch fires
    // CJK("数")→math_op("≤") with at least one CJK side → suppress space
    // "≤" ends at x=23+10=33; "量" starts at x=36 → gap=3.0 → suppress space
    let spans = vec![
        crate::model::TextSpan {
            text: "数".into(),
            bbox: Rect::new(10.0, 100.0, 10.0, 10.0),
            mcid: Some(10),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "≤".into(),
            bbox: Rect::new(23.0, 100.0, 10.0, 10.0),
            mcid: Some(11),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "量".into(),
            bbox: Rect::new(36.0, 100.0, 10.0, 10.0),
            mcid: Some(12),
            mcid_scope: None,
            ..base.clone()
        },
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(
        result.rows[0].cells[0].text, "数≤量",
        "CJK + math-op + CJK with gap > 0.15em should not have spaces inserted: \
             got '{}'",
        result.rows[0].cells[0].text
    );
}

/// Counterpart: Latin + Latin with a gap exceeding the threshold MUST insert a space.
/// This guards that the CJK-suppression branch does not affect non-CJK pairs.
#[test]
fn test_extract_cell_latin_gap_inserts_space() {
    use crate::layout::text_block::{Color, FontWeight};

    let mut td = StructElem::new(StructType::TD);
    td.add_child(StructChild::MarkedContentRef {
        mcid: 20,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    td.add_child(StructChild::MarkedContentRef {
        mcid: 21,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    let mut table_elem = StructElem::new(StructType::Table);
    table_elem.add_child(StructChild::StructElem(Box::new(tr)));

    let base = crate::model::TextSpan {
        provenance: None,
        snap_shift: 0.0,
        drawn_parts: Vec::new(),
        past_pen: Vec::new(),
        text_rise: 0.0,
        artifact_type: None,
        text: String::new(),
        bbox: Rect::new(0.0, 100.0, 0.0, 10.0),
        font_name: "Test".to_string(),
        font_size: 10.0,
        font_weight: FontWeight::Normal,
        is_italic: false,
        is_monospace: false,
        color: Color::black(),
        mcid: None,
        mcid_scope: None,
        sequence: 0,
        bdc_seq: 0,
        split_boundary_before: false,
        offset_semantic: false,
        char_spacing: 0.0,
        word_spacing: 0.0,
        horizontal_scaling: 1.0,
        primary_detected: false,
        char_widths: vec![],
        char_x_offsets: Vec::new(),
        heading_level: None,
        rotation_degrees: 0.0,
        bidi_settled: false,
        wmode: 0,
        rtl_draw_logical: false,
        visual_order: false,
        mirrored: false,
        page_rotation_applied: 0,
        render_mode: 0,
        replacement_text: false,
        caps: Default::default(),
        clipped: false,
        font_key: 0,
    };
    // "Hello" ends at 50; "world" starts at 53 → gap=3.0 > 1.5 → space inserted
    // Neither side is CJK, so the CJK suppression must NOT fire.
    let spans = vec![
        crate::model::TextSpan {
            text: "Hello".into(),
            bbox: Rect::new(0.0, 100.0, 50.0, 10.0),
            mcid: Some(20),
            mcid_scope: None,
            ..base.clone()
        },
        crate::model::TextSpan {
            text: "world".into(),
            bbox: Rect::new(53.0, 100.0, 30.0, 10.0),
            mcid: Some(21),
            mcid_scope: None,
            ..base.clone()
        },
    ];

    let result = extract_table_from_spans(&table_elem, &spans).unwrap();
    assert_eq!(
        result.rows[0].cells[0].text, "Hello world",
        "Latin→Latin with gap > 0.15em should insert a space: got '{}'",
        result.rows[0].cells[0].text
    );
}

/// The texts of the cells of `tables`, all of one page whose sequences read "[0]", "[1]" and
/// so on.
fn cells_of(tables: &[StructElem], sequences: u32) -> Vec<Vec<String>> {
    let blocks: Vec<TextBlock> = (0..sequences)
        .map(|mcid| block_with(mcid, &format!("[{mcid}]"), 30.0 * mcid as f32))
        .collect();
    let mut text = CellText::of(&blocks);
    let of_table = |table| {
        let table = extract_table_of(table, &mut text, Some(0)).expect("a table");
        let rows = table.rows.into_iter().flat_map(|row| row.cells);
        rows.map(|cell| cell.text).collect()
    };
    tables.iter().map(of_table).collect()
}

/// A sequence is the content of one structure element (§14.7.4.2): the first cell that names
/// it has its text, once, and each table around the cell has it as well.
#[test]
fn test_a_sequence_named_by_several_cells_is_the_text_of_the_first() {
    let mut table = make_table_elem(0, &[0, 1, 0, 2, 1]);
    let StructChild::StructElem(row) = &mut table.children[0] else {
        panic!("a row")
    };
    let StructChild::StructElem(cell) = &mut row.children[3] else {
        panic!("a cell")
    };
    let again = cell.children[0].clone();
    cell.children.extend([again.clone(), again]);
    assert_eq!(cells_of(&[table], 3), [["[0]", "[1]", "", "[2]", ""]]);

    let inner = make_table_elem(0, &[0, 1]);
    let mut cell = StructElem::new(StructType::TD);
    cell.add_child(StructChild::StructElem(Box::new(inner.clone())));
    let mut row = StructElem::new(StructType::TR);
    row.add_child(StructChild::StructElem(Box::new(cell)));
    let mut outer = StructElem::new(StructType::Table);
    outer.add_child(StructChild::StructElem(Box::new(row)));
    assert_eq!(cells_of(&[outer, inner], 2), [vec!["[0] [1]"], vec!["[0]", "[1]"]]);
}

/// Any number of tables that name the same sequences have their text no more often than
/// tables may stand in one another.
#[test]
fn test_tables_that_name_the_same_sequences_have_their_text_a_few_times() {
    let tables = vec![make_table_elem(0, &[0, 1]); 1000];
    let cells = cells_of(&tables, 2);
    for (place, cells) in cells.iter().enumerate() {
        let expected = if place < 16 { ["[0]", "[1]"] } else { ["", ""] };
        assert_eq!(*cells, expected, "table {place}");
    }
}
