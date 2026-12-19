//! Alignment attributes of tagged content (ISO 32000-1:2008 §14.8.5.4.3, Table
//! 344) win over the guess from gaps:
//!
//! * `TextAlign` (`Start`, `Center`, `End`, `Justify`) is the paragraph's
//!   `text-align` in HTML, and an end-aligned paragraph is one paragraph, not a
//!   column beside the text to its left;
//! * the wide gaps of a `Justify` line are word spaces: the words stay words of
//!   one line;
//! * a table cell's `BlockAlign` and `InlineAlign` are its HTML
//!   `vertical-align` and `text-align`.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// A start-aligned paragraph, then an end-aligned one of two lines whose ends
/// meet at x = 540, far right of the first.
fn end_aligned() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (A left paragraph of text.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 420 660 Tm (Right aligned) Tj 1 0 0 1 380 645 Tm (second line here) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Layout /TextAlign /End >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_an_end_aligned_paragraph_is_one_right_aligned_paragraph() {
    let html = PdfDocument::from_bytes(end_aligned())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(
        html.contains("<p style=\"text-align: right\">Right aligned second line here</p>"),
        "{html}"
    );
    assert!(html.contains("<p>A left paragraph of text.</p>"), "{html}");
}

/// A justified paragraph whose one line spreads three words across the page.
fn justified() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Spread) Tj 1 0 0 1 280 700 Tm (out) Tj \
            1 0 0 1 500 700 Tm (words) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 \
                 /A << /O /Layout /TextAlign /Justify >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_justified_line_keeps_its_words_on_one_line() {
    let doc = PdfDocument::from_bytes(justified()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("Spread out words"), "{text:?}");
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("Spread out words"), "{md:?}");
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(html.contains("<p style=\"text-align: justify\">Spread out words</p>"), "{html}");
}

/// A tagged 2 x 2 table whose second cell declares BlockAlign After and
/// InlineAlign Center.
fn aligned_cell() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /TD <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Name) Tj EMC\n\
            /TD <</MCID 1>> BDC 1 0 0 1 250 700 Tm (Value) Tj EMC\n\
            /TD <</MCID 2>> BDC 1 0 0 1 72 680 Tm (Alpha) Tj EMC\n\
            /TD <</MCID 3>> BDC 1 0 0 1 250 680 Tm (One) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                12,
                "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Table /BlockAlign /After /InlineAlign /Center >> >>"
                    .into(),
            ),
            (13, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
            (14, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 3 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_cells_block_and_inline_alignment_are_its_html_alignment() {
    let html = PdfDocument::from_bytes(aligned_cell())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(html.contains("<table"), "{html}");
    assert!(
        html.contains("style=\"text-align: center; vertical-align: bottom\">Value<"),
        "{html}"
    );
}

/// A centred paragraph in German in an English document: its `<p>` carries
/// both the alignment and the language (Table 323 `/Lang`).
fn centred_german() -> Vec<u8> {
    build(&Doc {
        catalog_extra: "/Lang (en)",
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (An English paragraph first.) Tj EMC\n\
            /P <</MCID 1>> BDC 1 0 0 1 250 700 Tm (Ein Absatz in der Mitte) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 /Lang (de) \
                 /A << /O /Layout /TextAlign /Center >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_an_aligned_paragraph_keeps_its_language() {
    let html = PdfDocument::from_bytes(centred_german())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(
        html.contains("<p style=\"text-align: center\" lang=\"de\">Ein Absatz in der Mitte</p>"),
        "{html}"
    );
}
