//! PDF/UA validation checks figures, tables and annotations.
//!
//! Three of the validator's checks were stubs that added a "partial check"
//! warning and never read the document, so a figure with no alternate
//! description, a table with no header cell and an annotation with no
//! description all validated as PDF/UA compliant. What they check is in
//! ISO 32000-1:2008 itself: §14.9.3 gives a structure element its alternate
//! description (`/Alt`, or `/ActualText` standing for the content), §14.8.4.3.4
//! makes `TH` the table's header cell, and §12.5.2 (Table 164) gives an
//! annotation its `/Contents` — an alternate description where it displays no
//! text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel, UaErrorCode};
use pdf_oxide::PdfDocument;

/// A tagged one-page document whose structure tree holds `elements` (object
/// bodies numbered from 7, the first being the document element's kid list)
/// and whose page carries `annots`.
fn tagged(document_kids: &str, elements: &[&str], annots: &str) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7 + elements.len()];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> \
         /StructTreeRoot 5 0 R /Lang (en) /ViewerPreferences << /DisplayDocTitle true >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /StructParents 0 {annots} >>"
        ),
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
        &format!("<< /Type /StructElem /S /Document /P 5 0 R /K [{document_kids}] >>"),
    );
    for (i, body) in elements.iter().enumerate() {
        obj(&mut buf, &mut off, 7 + i, body);
    }
    write_xref(&mut buf, &off);
    buf
}

fn codes(bytes: Vec<u8>) -> Vec<UaErrorCode> {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let result = validate_pdf_ua(&doc, PdfUaLevel::Ua1).expect("validate");
    result.errors.iter().map(|e| e.code).collect()
}

#[test]
fn test_figure_without_alt_is_reported() {
    let bytes =
        tagged("7 0 R", &["<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 >>"], "");
    assert!(codes(bytes).contains(&UaErrorCode::FigureMissingAlt));
}

#[test]
fn test_figure_with_alt_is_not_reported() {
    let bytes = tagged(
        "7 0 R",
        &["<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 /Alt (A blue square) >>"],
        "",
    );
    assert!(!codes(bytes).contains(&UaErrorCode::FigureMissingAlt));
}

#[test]
fn test_table_without_header_cells_is_reported() {
    let bytes = tagged(
        "7 0 R",
        &[
            "<< /Type /StructElem /S /Table /P 6 0 R /K [8 0 R] >>",
            "<< /Type /StructElem /S /TR /P 7 0 R /K [9 0 R] >>",
            "<< /Type /StructElem /S /TD /P 8 0 R /Pg 3 0 R /K 0 >>",
        ],
        "",
    );
    assert!(codes(bytes).contains(&UaErrorCode::TableMissingHeaders));
}

#[test]
fn test_annotation_without_contents_is_reported() {
    let bytes = tagged(
        "7 0 R",
        &[
            "<< /Type /StructElem /S /Figure /P 6 0 R /Pg 3 0 R /K 0 /Alt (A square) >>",
            "<< /Type /Annot /Subtype /Text /Rect [400 700 420 720] >>",
        ],
        "/Annots [8 0 R]",
    );
    assert!(codes(bytes).contains(&UaErrorCode::AnnotationMissingContents));
}
