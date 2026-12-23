//! A footnote's text is written in the syntax of the output it is in: HTML
//! shows the page's `<` as an entity, with no Markdown backslash before it,
//! and a linked run of a tagged note as an anchor; Markdown escapes the one
//! and writes the other as `[text](target)`.

mod common;
mod tagged_pdf_support;

use common::text_pages::{body_lines, line, raised, text_pdf, width};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn html_and_markdown(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let options = ConversionOptions::default();
    (doc.to_html(0, &options).unwrap(), doc.to_markdown(0, &options).unwrap())
}

#[test]
fn test_a_sign_in_an_untagged_note() {
    let mut page = vec![
        line(72.0, 700.0, 11.0, "As shown by the survey"),
        raised(72.0 + width("As shown by the survey", 11.0), 700.0, 7.0, 4.0, "1"),
        line(72.0, 60.0, 7.0, "1"),
        line(80.0, 60.0, 7.0, "Bold is written <b>so</b>"),
    ];
    page.extend(body_lines(72.0, 680.0, 11.0, 14.0, 3));
    let (html, markdown) = html_and_markdown(text_pdf(&[page], &[]));
    assert!(html.contains("Bold is written &lt;b&gt;so&lt;/b&gt;"), "{html}");
    assert!(markdown.contains("Bold is written \\<b>so\\</b>"), "{markdown}");
}

#[test]
fn test_a_sign_and_a_link_in_a_tagged_note() {
    let (html, markdown) = html_and_markdown(build(&Doc {
        content: "/P <</MCID 0>> BDC BT /F1 10 Tf 1 0 0 1 72 700 Tm \
            (A body sentence that cites a note.) Tj ET EMC\n\
            /Span <</MCID 1>> BDC BT /F1 6 Tf 1 0 0 1 230 704 Tm (1) Tj ET EMC\n\
            /Lbl <</MCID 2>> BDC BT /F1 5 Tf 1 0 0 1 59.5 100 Tm (1) Tj ET EMC\n\
            /P <</MCID 3>> BDC BT /F1 7 Tf 1 0 0 1 72 100 Tm (Set <b> or read) Tj ET EMC\n\
            /P <</MCID 4>> BDC BT /F1 7 Tf 1 0 0 1 200 100 Tm (the manual) Tj ET EMC\n",
        page_extra: "/Annots [20 0 R]",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K [0 15 0 R] >>".into()),
            (15, "<< /Type /StructElem /S /Reference /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
            (10, "<< /Type /StructElem /S /Note /P 8 0 R /K [16 0 R 11 0 R] >>".into()),
            (16, "<< /Type /StructElem /S /Lbl /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 10 0 R /Pg 3 0 R /K [3 4] >>".into()),
            (
                20,
                "<< /Type /Annot /Subtype /Link /Rect [198 96 250 110] \
                 /A << /S /URI /URI (https://example.com/m) >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    }));
    assert!(
        html.contains(
            "Set &lt;b&gt; or read <a href=\"https://example.com/m\" \
             rel=\"noopener noreferrer\">the manual</a>"
        ),
        "{html}"
    );
    assert!(
        markdown.contains("Set \\<b> or read [the manual](https://example.com/m)"),
        "{markdown}"
    );
}
