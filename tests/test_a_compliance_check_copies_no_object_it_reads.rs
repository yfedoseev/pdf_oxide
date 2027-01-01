//! A compliance check reads the annotations, the fields and the structure
//! tree of a document where they lie.
//!
//! A tagged document holds a dictionary for every element, too many to copy
//! each one, with its `/K` array, to read it, or each annotation once for
//! every rule about annotations. The copies are counted, not timed: a document
//! with four times the elements makes no more.

#![cfg(feature = "test-support")]

mod common;

use common::raw_pdf::{one_page_bodies, raw_pdf, HELVETICA};
use pdf_oxide::compliance::{
    validate_pdf_a, validate_pdf_ua, validate_pdf_x, PdfALevel, PdfUaLevel, PdfXLevel,
};
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// A page of `count` tagged fields, each a widget in a `/Form` element that
/// the parent tree names.
fn tagged_form(count: usize) -> Vec<u8> {
    let first_widget = 8;
    let first_element = first_widget + count;
    let list = |first: usize| {
        (first..first + count)
            .map(|id| format!("{id} 0 R "))
            .collect::<String>()
    };
    let mut more = vec![
        format!(
            "<</Type/StructTreeRoot/K[{elements}]/ParentTree 7 0 R/ParentTreeNextKey {count}>>",
            elements = list(first_element)
        )
        .into_bytes(),
        format!(
            "<</Nums[{}]>>",
            (0..count)
                .map(|k| format!("{k} {} 0 R ", first_element + k))
                .collect::<String>()
        )
        .into_bytes(),
    ];
    more.extend((0..count).map(|k| {
        format!(
            "<</Type/Annot/Subtype/Widget/FT/Tx/T(field{k})/Rect[72 {y} 172 {top}]/P 3 0 R\
             /StructParent {k}>>",
            y = 40 + k,
            top = 50 + k
        )
        .into_bytes()
    }));
    more.extend((0..count).map(|k| {
        format!(
            "<</Type/StructElem/S/Form/P 6 0 R/Pg 3 0 R/Alt(Field number {k})\
             /K[<</Type/OBJR/Obj {} 0 R>>]>>",
            first_widget + k
        )
        .into_bytes()
    }));
    let widgets = list(first_widget);
    let mut bodies = one_page_bodies(&format!("/Annots[{widgets}]/Tabs/S"), "", HELVETICA, more);
    bodies[0] = format!(
        "<</Type/Catalog/Pages 2 0 R/MarkInfo<</Marked true>>/Lang(en)/StructTreeRoot 6 0 R\
         /AcroForm<</Fields[{widgets}]>>>>"
    )
    .into_bytes();
    raw_pdf(&bodies, 0)
}

/// The objects `check` copies on a form of 50 and of 200 fields.
fn copies(check: impl Fn(&PdfDocument, usize)) -> [usize; 2] {
    [50, 200].map(|count| {
        let document = PdfDocument::from_bytes(tagged_form(count)).expect("open");
        work::reset();
        check(&document, count);
        work::count(Work::ObjectCopies)
    })
}

#[test]
fn test_a_ua_check_copies_no_field_and_no_element() {
    let [few, many] = copies(|document, count| {
        let result = validate_pdf_ua(document, PdfUaLevel::Ua1).expect("check");
        assert_eq!(result.stats.form_fields_checked, count);
        assert_eq!(result.stats.annotations_checked, count);
    });
    assert_eq!(few, many);
}

#[test]
fn test_an_archive_check_copies_no_annotation() {
    let [few, many] = copies(|document, count| {
        let result = validate_pdf_a(document, PdfALevel::A2a).expect("check");
        assert_eq!(result.stats.annotations_checked, count);
    });
    assert_eq!(few, many);
}

#[test]
fn test_a_print_check_copies_no_annotation() {
    let [few, many] = copies(|document, count| {
        let result = validate_pdf_x(document, PdfXLevel::X4).expect("check");
        assert_eq!(result.stats.annotations_checked, count);
    });
    assert_eq!(few, many);
}
