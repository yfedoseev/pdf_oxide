//! The intermediate representation built from a PDF sets the fields the
//! converter reads — metadata and sections — and leaves every other field at
//! its default.
//!
//! The IR type belongs to the office library, which adds fields in patch
//! releases. A literal that names every field stops compiling for every user
//! who resolves the newer release; building the value from `Default` keeps
//! the crate compiling, and this test keeps a field added later from being
//! filled by accident instead of by a decision.

// Office conversion needs the `office` feature (on by default).
#![cfg(feature = "office")]

mod common;

use common::one_page;
use office_oxide::format::DocumentFormat;
use office_oxide::ir::DocumentIR;
use pdf_oxide::converters::pdf_to_ir::pdf_to_ir;
use pdf_oxide::converters::PdfToIrOptions;
use pdf_oxide::PdfDocument;

#[test]
fn test_a_pdf_converted_to_an_office_ir_sets_only_what_it_reads() {
    let doc = PdfDocument::from_bytes(one_page("BT /F1 12 Tf 72 700 Td (Hello) Tj ET")).unwrap();
    let ir = pdf_to_ir(&doc, DocumentFormat::Docx, &PdfToIrOptions::default()).unwrap();
    assert!(!ir.sections.is_empty(), "one page is one section");
    // With the locked release every field is named and the update is empty;
    // a later release's extra field is what it stands for.
    #[allow(clippy::needless_update)]
    let from_default = DocumentIR {
        metadata: ir.metadata.clone(),
        sections: ir.sections.clone(),
        ..Default::default()
    };
    assert_eq!(ir, from_default);
}
