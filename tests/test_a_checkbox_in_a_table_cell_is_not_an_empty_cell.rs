//! A table cell whose content is a whole object, a checkbox widget, is not
//! an empty cell (ISO 32000-1:2008 §14.7.4.3).

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// A one-row table whose second cell holds a checked checkbox widget by
/// object reference.
fn checkbox_table() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /TD <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Accept) Tj EMC\nET\n",
        page_extra: "/Annots [13 0 R]",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /TR /P 8 0 R /K [10 0 R 11 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                11,
                "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R \
                 /K [<< /Type /OBJR /Pg 3 0 R /Obj 13 0 R >>] >>"
                    .into(),
            ),
            (
                13,
                "<< /Type /Annot /Subtype /Widget /FT /Btn /T (accept) /V /Yes /AS /Yes \
                 /Rect [200 695 214 709] /P 3 0 R /StructParent 1 /F 4 >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_checkbox_in_a_table_cell_is_not_an_empty_cell() {
    let doc = PdfDocument::from_bytes(checkbox_table()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(
        md.contains("Accept") && (md.contains("Yes") || md.contains("[x]") || md.contains('☑')),
        "the checkbox's state is missing from the cell: {md:?} / {text:?}"
    );
}
