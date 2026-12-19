//! A grouping element may declare its column layout (ISO 32000-1:2008
//! §14.8.5.4.4, Table 346: `ColumnCount`, `ColumnGap`, `ColumnWidths`). On a
//! tagged page the structure tree gives the reading order, so a declared
//! two-column section reads column by column however narrow its gutter, and a
//! one-column section with a wide gap inside its lines is not cut at the gap.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// A `Sect` declaring two columns with a gutter of a few points (the left
/// column's longest line ends near x 138, the right one starts at 141); its
/// lines are drawn across the page row by row (left, right, left, right …),
/// each column one paragraph.
fn two_columns() -> Vec<u8> {
    let mut content = String::from("BT /F1 10 Tf\n");
    let left = ["Left one starts", "left two goes on", "left three ends."];
    let right = ["Right one starts", "right two goes on", "right three ends."];
    for (i, (l, r)) in left.iter().zip(right.iter()).enumerate() {
        let y = 700 - 12 * i;
        content.push_str(&format!("/P <</MCID {}>> BDC 1 0 0 1 72 {y} Tm ({l}) Tj EMC\n", 2 * i));
        content
            .push_str(&format!("/P <</MCID {}>> BDC 1 0 0 1 141 {y} Tm ({r}) Tj EMC\n", 2 * i + 1));
    }
    content.push_str("ET\n");
    build(&Doc {
        content: Box::leak(content.into_boxed_str()),
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /Sect /P 8 0 R /K [10 0 R 11 0 R] \
                 /A << /O /Layout /ColumnCount 2 /ColumnGap 6 >> >>"
                    .into(),
            ),
            (10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K [0 2 4] >>".into()),
            (11, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K [1 3 5] >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_declared_two_column_section_reads_column_by_column() {
    let doc = PdfDocument::from_bytes(two_columns()).unwrap();
    for (kind, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts()).unwrap()),
        ("html", doc.to_html(0, &opts()).unwrap()),
    ] {
        let left = out.find("left three ends.").unwrap_or(usize::MAX);
        let right = out.find("Right one starts").unwrap_or(0);
        assert!(left < right, "{kind}: {out:?}");
    }
}

/// A one-column section whose lines have a wide gap between a label and a
/// value: one paragraph per line pair, read across the gap.
fn one_column_with_a_gap() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 10 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Label first) Tj 1 0 0 1 300 700 Tm (value first) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 72 688 Tm (Label second) Tj 1 0 0 1 300 688 Tm (value second) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /Sect /P 8 0 R /K [10 0 R 11 0 R] \
                 /A << /O /Layout /ColumnCount 1 >> >>"
                    .into(),
            ),
            (10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_one_column_section_is_not_cut_at_a_wide_gap() {
    let doc = PdfDocument::from_bytes(one_column_with_a_gap()).unwrap();
    for (kind, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts()).unwrap()),
        ("html", doc.to_html(0, &opts()).unwrap()),
    ] {
        let first = out.find("value first").unwrap_or(usize::MAX);
        let second = out.find("Label second").unwrap_or(0);
        assert!(first < second, "{kind}: {out:?}");
    }
}
