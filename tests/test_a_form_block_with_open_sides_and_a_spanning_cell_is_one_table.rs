//! A block of ruled boxes with no frame at its left and right edges — field
//! letters down the left, a narrow cell that spans every row, wide boxes, and
//! a column of numbered boxes at the right — is one table of four columns and
//! three rows: each box its own cell, the spanning cell one cell with its
//! rowspan and its text kept whole, and no box fused with its neighbour
//! across a divider that is drawn.
//!
//! A cell is the region the rules around it bound, and a horizontal rule's end
//! is the table's edge where no divider is drawn there; a cell no rule crosses
//! spans the rows it covers (ISO 32000-1:2008 §14.8.4.3.4 makes the row the
//! element that holds its cells and puts no geometry on them).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Horizontal rules as (y, x1, x2): three rows, the narrow middle cell
/// crossed by none at the inner row lines.
const H: &[(f32, f32, f32)] = &[
    (708.0, 35.8, 122.9),
    (708.0, 122.2, 489.9),
    (708.0, 489.1, 576.2),
    (684.0, 35.8, 122.7),
    (684.0, 150.9, 490.6),
    (684.0, 489.4, 576.2),
    (660.0, 35.8, 122.7),
    (660.0, 150.9, 490.6),
    (660.0, 489.4, 576.2),
    (624.0, 35.8, 122.7),
    (624.0, 122.2, 151.4),
    (624.0, 150.9, 490.6),
    (624.0, 489.4, 576.2),
];

/// Vertical dividers as (x, y1, y2); the one at the right drawn a row at a time.
const V: &[(f32, f32, f32)] = &[
    (122.4, 623.8, 732.2),
    (151.2, 623.8, 708.3),
    (489.6, 623.8, 636.3),
    (489.6, 635.7, 660.2),
    (489.6, 659.7, 684.2),
    (489.6, 683.7, 708.5),
    (489.6, 707.5, 744.3),
];

/// Left edge, baseline, text.
const TEXT: &[(f32, f32, &str)] = &[
    (36.0, 699.5, "A First field of the block"),
    (36.0, 675.5, "B Second field of the block"),
    (36.0, 651.5, "C Third field"),
    (127.5, 672.1, "Mode"),
    (155.2, 699.5, "Name of the first party"),
    (155.2, 675.5, "Street line of the address"),
    (155.2, 651.5, "City line of the address"),
    (493.6, 699.5, "D Right one"),
    (493.6, 675.5, "E Right two"),
    (493.6, 651.5, "F Right three"),
];

fn page() -> Vec<u8> {
    page_with(TEXT)
}

/// The block with its text replaced: the spanning cell's one line becomes
/// three, one in each row band of the cell.
fn page_with_tall_text() -> Vec<u8> {
    let mut text: Vec<(f32, f32, &str)> = TEXT.iter().copied().filter(|t| t.2 != "Mode").collect();
    text.extend([
        (127.5, 696.1, "Kind"),
        (127.5, 672.1, "set"),
        (127.5, 648.1, "here"),
    ]);
    page_with(&text)
}

fn page_with(text: &[(f32, f32, &str)]) -> Vec<u8> {
    let mut c = String::new();
    for (x, y, t) in text {
        c.push_str(&format!("BT /F1 7 Tf {x} {y} Td ({t}) Tj ET\n"));
    }
    c.push_str("0.5 w\n");
    for (y, x1, x2) in H {
        c.push_str(&format!("{x1} {y} m {x2} {y} l S\n"));
    }
    for (x, y1, y2) in V {
        c.push_str(&format!("{x} {y1} m {x} {y2} l S\n"));
    }
    one_page(&c)
}

#[test]
fn test_a_form_block_with_open_sides_is_one_four_column_table() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table");
    let rows: Vec<Vec<&str>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect())
        .collect();
    // The spanning cell starts the first row it covers, with the rows it
    // spans as its rowspan; the rows below hold no cell in its column
    // (ISO 32000-1:2008 §14.8.5.7, Table 349 `RowSpan`).
    assert_eq!(
        rows,
        vec![
            vec![
                "A First field of the block",
                "Mode",
                "Name of the first party",
                "D Right one"
            ],
            vec![
                "B Second field of the block",
                "Street line of the address",
                "E Right two"
            ],
            vec!["C Third field", "City line of the address", "F Right three"],
        ]
    );
    let spans: Vec<Vec<(u32, u32)>> = tables[0]
        .rows
        .iter()
        .map(|r| r.cells.iter().map(|c| (c.colspan, c.rowspan)).collect())
        .collect();
    assert_eq!(
        spans,
        vec![
            vec![(1, 1), (1, 3), (1, 1), (1, 1)],
            vec![(1, 1), (1, 1), (1, 1)],
            vec![(1, 1), (1, 1), (1, 1)],
        ],
        "{rows:?}"
    );
}

#[test]
fn test_no_box_of_the_form_block_is_fused_with_its_neighbour_in_markdown_or_html() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).unwrap();
    let html = doc.to_html(0, &opts).unwrap();
    for (surface, out) in [("markdown", &md), ("html", &html)] {
        for fused in [
            "Name of the first party D Right one",
            "Street line of the address E Right two",
            "Mode Street",
        ] {
            assert!(!out.contains(fused), "{surface} fuses {fused:?}: {out}");
        }
        for text in ["Mode", "D Right one", "E Right two", "F Right three"] {
            assert_eq!(out.matches(text).count(), 1, "{surface}: {text:?} once: {out}");
        }
    }
}

#[test]
fn test_a_spanning_cell_of_several_lines_is_read_once() {
    let doc = PdfDocument::from_bytes(page_with_tall_text()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table");
    let cell_texts: Vec<&str> = tables[0]
        .rows
        .iter()
        .flat_map(|r| r.cells.iter().map(|c| c.text.as_str()))
        .collect();
    assert!(
        cell_texts
            .iter()
            .any(|t| t.split_whitespace().collect::<Vec<_>>() == ["Kind", "set", "here"]),
        "the spanning cell's lines are one cell's text: {cell_texts:?}"
    );
    let text = doc.extract_text(0).unwrap();
    for word in ["Kind", "set", "here"] {
        assert_eq!(text.matches(word).count(), 1, "{word:?} once: {text}");
    }
}
