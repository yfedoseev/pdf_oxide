//! A structure element's `/E` is data; the printed abbreviation stays in the
//! extracted text.
//!
//! `/E` (the expansion of an abbreviation, ISO 32000-1:2008 §14.9.5) is a
//! replacement only for a consumer that asks for expanded text. pdf.js, pdfium,
//! poppler and MuPDF leave the printed abbreviation in extracted text, and so
//! does this library; the expansion is kept in `StructElem::expansion`.

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

#[test]
fn test_an_expansion_is_data_and_the_printed_abbreviation_stays_in_the_text() {
    let doc = PdfDocument::from_bytes(build(&Doc {
        content: "BT /F1 12 Tf\n\
            /Span <</MCID 0>> BDC 1 0 0 1 72 700 Tm (The PDF format) Tj EMC\nET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /K 0 /E (Portable Document Format) >>".to_string()),
        ],
        ..Doc::default()
    }))
    .unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("The PDF format"), "{text:?}");
    assert!(!text.contains("Portable Document Format"), "{text:?}");
}
