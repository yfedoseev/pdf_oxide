//! A structure element's `/Alt` and `/E` reach `StructElem`.
//!
//! `StructElem` carries `alt_text` (§14.9.3, an alternate description) and
//! `expansion` (§14.9.5, the expansion of an abbreviation) as public fields,
//! and the structure parser set neither: it skipped `/Alt` as "not needed for
//! text extraction" and never read `/E`. Every consumer that reads them —
//! the formula renderer's alternate text, PDF/UA's figure check, a caller
//! walking `structure_tree()` — saw nothing where the file has a value.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::structure::StructChild;
use pdf_oxide::PdfDocument;

fn tagged_figure() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 5 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /StructParents 0 >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"/Figure <</MCID 0>> BDC 0 0 1 rg 72 600 100 100 re f EMC",
    );
    obj(&mut buf, &mut off, 5, "<< /Type /StructTreeRoot /K 6 0 R >>");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /StructElem /S /Document /P 5 0 R /K [7 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 \
         /Alt (A blue square) /E (Figure one) >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_figure_alt_and_expansion_are_on_the_element() {
    let doc = PdfDocument::from_bytes(tagged_figure()).expect("open");
    let tree = doc.structure_tree().expect("parse").expect("tree");
    let document = &tree.root_elements[0];
    let figure = document
        .children
        .iter()
        .find_map(|c| match c {
            StructChild::StructElem(e) => Some(e),
            _ => None,
        })
        .expect("figure element");
    assert_eq!(figure.alt_text.as_deref(), Some("A blue square"));
    assert_eq!(figure.expansion.as_deref(), Some("Figure one"));
}
