//! A sequence marked suspect of order does not drop the structure tree.
//!
//! A writer that cannot guarantee the page-content order of part of a
//! document marks that part `/TagSuspect <</TagSuspect /Ordering>> BDC …
//! EMC`, and a document holding such a sequence sets `/MarkInfo /Suspects
//! true` (ISO 32000-1:2008 §14.8.2.3.1). The suspicion is about the order of
//! the content stream, which the structure tree's order replaces; but
//! `/Suspects true` dropped the whole tree, and every page was ordered by
//! geometry instead.
//! The page: paragraph A first in the structure tree but set low on the
//! page, paragraph B second in the tree but set above it, and paragraph C
//! in a TagSuspect sequence drawn first.
//! Expected: text, Markdown and HTML read A before B, as the tree orders
//! them; C's text is kept.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const A: &str = "First in the structure order and set at the foot of the page.";
const B: &str = "Second in the structure order and set at the top of the page.";
const C: &str = "A note the writer could not place in order.";

fn page() -> Vec<u8> {
    let content = format!(
        "/TagSuspect <</TagSuspect /Ordering>> BDC /P <</MCID 2>> BDC BT /F1 11 Tf 1 0 0 1 72 400 Tm ({C}) Tj ET EMC EMC\n\
         /P <</MCID 1>> BDC BT /F1 11 Tf 1 0 0 1 72 720 Tm ({B}) Tj ET EMC\n\
         /P <</MCID 0>> BDC BT /F1 11 Tf 1 0 0 1 72 200 Tm ({A}) Tj ET EMC\n"
    );
    let mut buf = Vec::new();
    let mut off = vec![0usize; 13];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true /Suspects true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, "<< /Type /StructTreeRoot /K [10 0 R 11 0 R 12 0 R] >>");
    obj(&mut buf, &mut off, 10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>");
    obj(&mut buf, &mut off, 11, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 1 >>");
    obj(&mut buf, &mut off, 12, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 2 >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_page_with_a_suspect_sequence_keeps_its_structure_order() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    let outs = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ];
    for (surface, out) in outs {
        let (a, b) = (out.find(A), out.find(B));
        assert!(a.is_some() && b.is_some(), "{surface}: both paragraphs kept: {out}");
        assert!(a < b, "{surface}: the tree orders A before B: {out}");
        assert!(out.contains(C), "{surface}: the suspect paragraph is kept: {out}");
    }
}
