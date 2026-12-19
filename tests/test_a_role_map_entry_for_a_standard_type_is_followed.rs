//! A role map entry for a standard structure type is followed.
//!
//! Beginning with PDF 1.5 an element name is always mapped to its name in
//! the role map, if there is one, even when the name is one of the standard
//! types (ISO 32000-1:2008 §14.8.3, NOTE 1); the chain is followed until a
//! recognised type or a repeat (§14.7.3, NOTE 2). The map was applied to
//! custom names only, so a producer that reuses `/P` for its headings got
//! paragraphs.
//! The page: a short line in body type tagged `/P`, the role map sending `/P` to
//! `/H1`, over a paragraph of body text tagged `/Span`.
//! Expected: in a PDF 1.7 file the line is a heading in Markdown and HTML;
//! in a PDF 1.4 file, before the rule, it stays a paragraph.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const HEADING: &str = "Delivery terms";
const BODY: &str = "Orders placed before noon are sent on the same working day by the courier.";

fn page(version: &str) -> Vec<u8> {
    let content = format!(
        "/P <</MCID 0>> BDC BT /F1 11 Tf 1 0 0 1 72 720 Tm ({HEADING}) Tj ET EMC\n\
         /Span <</MCID 1>> BDC BT /F1 11 Tf 1 0 0 1 72 690 Tm ({BODY}) Tj ET EMC\n"
    );
    let mut buf = Vec::new();
    let mut off = vec![0usize; 12];
    buf.extend_from_slice(format!("%PDF-{version}\n").as_bytes());
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /StructTreeRoot /RoleMap << /P /H1 >> /K [10 0 R 11 0 R] >>",
    );
    obj(&mut buf, &mut off, 10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>");
    obj(
        &mut buf,
        &mut off,
        11,
        "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn outputs(pdf: Vec<u8>) -> [(&'static str, String); 2] {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = Default::default();
    [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ]
}

fn heading(surface: &str) -> String {
    if surface == "markdown" {
        format!("# {HEADING}")
    } else {
        format!("<h1>{HEADING}")
    }
}

#[test]
fn test_a_standard_type_mapped_by_the_role_map_takes_the_mapped_type() {
    for (surface, out) in outputs(page("1.7")) {
        assert!(
            out.contains(&heading(surface)),
            "{surface}: /P mapped to /H1 is a heading: {out}"
        );
        assert!(out.contains(BODY), "{surface}: the body is kept: {out}");
    }
}

#[test]
fn test_a_standard_type_is_not_remapped_before_pdf_1_5() {
    for (surface, out) in outputs(page("1.4")) {
        assert!(
            !out.contains(&heading(surface)),
            "{surface}: before PDF 1.5 /P stays a paragraph: {out}"
        );
        assert!(out.contains(HEADING), "{surface}: the line is kept: {out}");
    }
}
