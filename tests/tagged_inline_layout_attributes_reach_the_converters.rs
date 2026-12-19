//! Inline layout attributes of tagged content (ISO 32000-1:2008 §14.8.5.4.3,
//! Table 344) say how a run is set where the geometry cannot:
//!
//! * `TextDecorationType` `Underline` / `LineThrough`: HTML `<u>` / `<s>`,
//!   Markdown `~~` for a line through (Markdown has no underline);
//! * `BaselineShift` (a raised or lowered run, by its shift): `<sup>` / `<sub>`
//!   in HTML and in Markdown, also when the run is drawn on the line's baseline.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// One paragraph of six marked runs on one baseline: body text, an underlined
/// Span, a line-through Span, `E = mc`, a Span raised by 3, a Span lowered by 2.
fn page() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Before the marks ) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 180 700 Tm (underlined words) Tj EMC\n\
            /Span <</MCID 2>> BDC 1 0 0 1 300 700 Tm ( struck words) Tj EMC\n\
            /P <</MCID 3>> BDC 1 0 0 1 400 700 Tm ( E = mc) Tj EMC\n\
            /Span <</MCID 4>> BDC 1 0 0 1 446 700 Tm (2) Tj EMC\n\
            /P <</MCID 5>> BDC 1 0 0 1 454 700 Tm ( and x) Tj EMC\n\
            /Span <</MCID 6>> BDC 1 0 0 1 488 700 Tm (i) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R \
                 /K [0 10 0 R 11 0 R 3 12 0 R 5 13 0 R] >>"
                    .into(),
            ),
            (
                10,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Layout /TextDecorationType /Underline >> >>"
                    .into(),
            ),
            (
                11,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 2 \
                 /A << /O /Layout /TextDecorationType /LineThrough >> >>"
                    .into(),
            ),
            (
                12,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 4 \
                 /A << /O /Layout /BaselineShift 3 >> >>"
                    .into(),
            ),
            (
                13,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 6 \
                 /A << /O /Layout /BaselineShift -2 >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

#[test]
fn test_text_decoration_types_are_underline_and_line_through_in_html() {
    let html = PdfDocument::from_bytes(page())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(html.contains("<u>underlined words</u>"), "{html}");
    assert!(html.contains("<s>struck words</s>"), "{html}");
}

#[test]
fn test_a_line_through_is_struck_through_in_markdown() {
    let md = PdfDocument::from_bytes(page())
        .unwrap()
        .to_markdown(0, &opts())
        .unwrap();
    assert!(md.contains("~~struck words~~"), "{md}");
    assert!(!md.contains("~~underlined"), "{md}");
}

#[test]
fn test_a_declared_baseline_shift_is_a_superscript_or_a_subscript() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(html.contains("<sup>2</sup>") && html.contains("<sub>i</sub>"), "{html}");
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("<sup>2</sup>") && md.contains("<sub>i</sub>"), "{md}");
}

/// A declared raise on a run already written as a superscript character
/// (U+00B2) takes no markup on top: the character is the superscript.
#[test]
fn test_a_declared_shift_on_a_superscript_character_adds_no_markup() {
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Area in m) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 130 700 Tm <B2> Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Layout /BaselineShift 3 >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains('\u{00B2}') && !md.contains("<sup>\u{00B2}"), "{md}");
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(!html.contains("<sup>\u{00B2}"), "{html}");
}
