//! More inline and block layout of tagged content (ISO 32000-1:2008 §14.8.4.4
//! Table 338, §14.8.5.4.3 Table 344) reaches the converters:
//!
//! * a `Ruby` element is its base (`RB`) with the annotation (`RT`) over it,
//!   and optional punctuation (`RP`) for a reader that cannot set ruby: HTML
//!   `<ruby>`, `<rt>` and `<rp>`, in Markdown too (as inline HTML, like the
//!   converter's `<sup>`), the annotation kept with its base in the line;
//! * `TextDecorationType` `Overline` is an HTML overline;
//! * `StartIndent`, `EndIndent` and `TextIndent` are the paragraph's HTML
//!   margins and first-line indent (logical start and end, so a right-to-left
//!   paragraph's start is on its right).

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn opts() -> ConversionOptions {
    ConversionOptions::default()
}

/// One paragraph: body text, a Ruby whose base sits on the line and whose
/// annotation is set half size above it, more body text. With `punct`, the
/// annotation is bracketed by two `RP` runs drawn nowhere visible (zero size).
fn ruby(punct: bool) -> Vec<u8> {
    let (content, kids, extra) = if punct {
        (
            "BT /F1 12 Tf\n\
             /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (A line with) Tj EMC\n\
             /RB <</MCID 1>> BDC 1 0 0 1 140 700 Tm (base) Tj EMC\n\
             /RP <</MCID 2>> BDC /F1 6 Tf 1 0 0 1 140 712 Tm (\\() Tj EMC\n\
             /RT <</MCID 3>> BDC /F1 6 Tf 1 0 0 1 142 712 Tm (gloss) Tj EMC\n\
             /RP <</MCID 4>> BDC /F1 6 Tf 1 0 0 1 157 712 Tm (\\)) Tj EMC\n\
             /P <</MCID 5>> BDC /F1 12 Tf 1 0 0 1 168 700 Tm (after it.) Tj EMC\n\
             ET\n",
            "[11 0 R 12 0 R 13 0 R 14 0 R]",
            vec![
                (11, "<< /Type /StructElem /S /RB /P 10 0 R /Pg 3 0 R /K 1 >>".to_string()),
                (12, "<< /Type /StructElem /S /RP /P 10 0 R /Pg 3 0 R /K 2 >>".to_string()),
                (13, "<< /Type /StructElem /S /RT /P 10 0 R /Pg 3 0 R /K 3 >>".to_string()),
                (14, "<< /Type /StructElem /S /RP /P 10 0 R /Pg 3 0 R /K 4 >>".to_string()),
            ],
        )
    } else {
        (
            "BT /F1 12 Tf\n\
             /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (A line with) Tj EMC\n\
             /RB <</MCID 1>> BDC 1 0 0 1 140 700 Tm (base) Tj EMC\n\
             /RT <</MCID 3>> BDC /F1 6 Tf 1 0 0 1 142 712 Tm (gloss) Tj EMC\n\
             /P <</MCID 5>> BDC /F1 12 Tf 1 0 0 1 168 700 Tm (after it.) Tj EMC\n\
             ET\n",
            "[11 0 R 13 0 R]",
            vec![
                (11, "<< /Type /StructElem /S /RB /P 10 0 R /Pg 3 0 R /K 1 >>".to_string()),
                (13, "<< /Type /StructElem /S /RT /P 10 0 R /Pg 3 0 R /K 3 >>".to_string()),
            ],
        )
    };
    let mut objects = vec![
        (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".to_string()),
        (
            9,
            "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R 5] >>".to_string(),
        ),
        (10, format!("<< /Type /StructElem /S /Ruby /P 9 0 R /Pg 3 0 R /K {kids} >>")),
    ];
    objects.extend(extra);
    build(&Doc {
        content,
        root: "/K [8 0 R]",
        objects,
        ..Doc::default()
    })
}

#[test]
fn test_a_ruby_is_its_base_with_the_annotation_in_html_and_markdown() {
    let doc = PdfDocument::from_bytes(ruby(false)).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(
        html.contains("<p>A line with <ruby>base<rt>gloss</rt></ruby> after it.</p>"),
        "{html}"
    );
    let md = doc.to_markdown(0, &opts()).unwrap();
    assert!(md.contains("A line with <ruby>base<rt>gloss</rt></ruby> after it."), "{md:?}");
}

#[test]
fn test_ruby_punctuation_is_kept_as_html_rp() {
    let doc = PdfDocument::from_bytes(ruby(true)).unwrap();
    let html = doc.to_html(0, &opts()).unwrap();
    assert!(
        html.contains("A line with <ruby>base<rp>(</rp><rt>gloss</rt><rp>)</rp></ruby> after it."),
        "{html}"
    );
}

/// A paragraph with an overlined Span, then a paragraph indented 36 at the
/// start and 18 at the end, its first line a further 24.
fn overline_and_indents() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Plain then) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 140 700 Tm (overlined) Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 132 660 Tm (An indented paragraph.) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 11 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 10 0 R] >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Layout /TextDecorationType /Overline >> >>"
                    .into(),
            ),
            (
                11,
                "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 \
                 /A << /O /Layout /StartIndent 36 /EndIndent 18 /TextIndent 24 >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_an_overline_is_an_html_overline() {
    let html = PdfDocument::from_bytes(overline_and_indents())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(
        html.contains("<span style=\"text-decoration: overline\">overlined</span>"),
        "{html}"
    );
}

#[test]
fn test_declared_indents_are_the_paragraphs_html_margins() {
    let html = PdfDocument::from_bytes(overline_and_indents())
        .unwrap()
        .to_html(0, &opts())
        .unwrap();
    assert!(
        html.contains(
            "<p style=\"margin-inline-start: 36pt; margin-inline-end: 18pt; text-indent: 24pt\">\
             An indented paragraph.</p>"
        ),
        "{html}"
    );
}
