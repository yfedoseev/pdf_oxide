//! The statistics a PDF/UA validation reports say what it looked at: the pages,
//! the figures (and how many carry alternative text), the tables and the
//! annotations of the document. They were declared and read zero for every
//! document.
//!
//! Hand-built tagged PDF (no third-party fixture): two pages, a structure tree
//! with two figures (one described), one table with a header cell, and a link
//! annotation on the first page.

use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel};
use pdf_oxide::document::PdfDocument;

fn tagged_pdf() -> Vec<u8> {
    let objects = [
        // 1 catalog
        "<</Type/Catalog/Pages 2 0 R/StructTreeRoot 6 0 R/MarkInfo<</Marked true>>/Lang(en)\
         /ViewerPreferences<</DisplayDocTitle true>>>>"
            .to_string(),
        // 2 pages
        "<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>".to_string(),
        // 3 page one, with a link annotation
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[5 0 R]/StructParents 0>>"
            .to_string(),
        // 4 page two
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]>>".to_string(),
        // 5 link annotation
        "<</Type/Annot/Subtype/Link/Rect[10 10 50 30]/Border[0 0 0]>>".to_string(),
        // 6 structure tree root
        "<</Type/StructTreeRoot/K 7 0 R>>".to_string(),
        // 7 document element
        "<</Type/StructElem/S/Document/P 6 0 R/K[8 0 R 9 0 R 10 0 R]>>".to_string(),
        // 8 described figure
        "<</Type/StructElem/S/Figure/P 7 0 R/Alt(A chart of sales)>>".to_string(),
        // 9 figure without alternative text
        "<</Type/StructElem/S/Figure/P 7 0 R>>".to_string(),
        // 10 table with a row holding a header cell
        "<</Type/StructElem/S/Table/P 7 0 R/K 11 0 R>>".to_string(),
        "<</Type/StructElem/S/TR/P 10 0 R/K 12 0 R>>".to_string(),
        "<</Type/StructElem/S/TH/P 11 0 R/A<</O/Table/Scope/Column>>>>".to_string(),
    ];
    let mut out = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for o in offsets {
        out.push_str(&format!("{o:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    out.into_bytes()
}

#[test]
fn test_the_pdf_ua_statistics_count_the_pages_figures_tables_and_annotations_checked() {
    let doc = PdfDocument::from_bytes(tagged_pdf()).expect("the synthetic PDF parses");
    let result = validate_pdf_ua(&doc, PdfUaLevel::Ua1).expect("validation runs");
    let stats = &result.stats;
    assert_eq!(stats.pages_checked, 2, "pages: {stats:?}");
    assert_eq!(stats.images_checked, 2, "figures: {stats:?}");
    assert_eq!(stats.images_with_alt, 1, "figures with alternative text: {stats:?}");
    assert_eq!(stats.tables_checked, 1, "tables: {stats:?}");
    assert_eq!(stats.annotations_checked, 1, "annotations: {stats:?}");
}

#[test]
fn test_the_pdf_a_statistics_count_the_pages_annotations_and_fonts_checked() {
    use pdf_oxide::compliance::{validate_pdf_a, PdfALevel};
    let doc = PdfDocument::from_bytes(tagged_pdf()).expect("the synthetic PDF parses");
    let result = validate_pdf_a(&doc, PdfALevel::A1b).expect("validation runs");
    assert_eq!(result.stats.pages_checked, 2, "pages: {:?}", result.stats);
    assert_eq!(result.stats.annotations_checked, 1, "annotations: {:?}", result.stats);

    // A page set in one unembedded Helvetica: one font checked, none embedded.
    let hello = std::fs::read("tests/fixtures/hello_structure.pdf").expect("fixture");
    let doc = PdfDocument::from_bytes(hello).expect("fixture parses");
    let result = validate_pdf_a(&doc, PdfALevel::A1b).expect("validation runs");
    assert_eq!(result.stats.fonts_checked, 1, "fonts: {:?}", result.stats);
    assert_eq!(result.stats.fonts_embedded, 0, "embedded: {:?}", result.stats);
}

#[test]
fn test_the_pdf_a_statistics_count_the_images_checked() {
    use pdf_oxide::compliance::{validate_pdf_a, PdfALevel};
    let scan = std::fs::read("tests/fixtures/ocr/auto_image_text_en.pdf").expect("fixture");
    let doc = PdfDocument::from_bytes(scan).expect("fixture parses");
    let result = validate_pdf_a(&doc, PdfALevel::A1b).expect("validation runs");
    assert!(result.stats.images_checked >= 1, "images: {:?}", result.stats);

    let doc = PdfDocument::from_bytes(tagged_pdf()).expect("the synthetic PDF parses");
    let result = validate_pdf_a(&doc, PdfALevel::A1b).expect("validation runs");
    assert_eq!(result.stats.images_checked, 0, "images: {:?}", result.stats);
}

#[test]
fn test_two_composite_fonts_sharing_one_unembedded_program_report_no_embedded_font() {
    use pdf_oxide::compliance::{validate_pdf_a, PdfALevel};
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>".to_string(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_string(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R\
         /Resources<</Font<</F1 5 0 R/F2 6 0 R>>>>>>"
            .to_string(),
        "<</Length 0>>stream\nendstream".to_string(),
        "<</Type/Font/Subtype/Type0/BaseFont/Shared/Encoding/Identity-H/DescendantFonts[7 0 R]>>"
            .to_string(),
        "<</Type/Font/Subtype/Type0/BaseFont/Shared/Encoding/Identity-H/DescendantFonts[7 0 R]>>"
            .to_string(),
        "<</Type/Font/Subtype/CIDFontType2/BaseFont/Shared\
         /CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>>>"
            .to_string(),
    ];
    let mut out = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for o in offsets {
        out.push_str(&format!("{o:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    let doc = PdfDocument::from_bytes(out.into_bytes()).expect("the synthetic PDF parses");
    let result = validate_pdf_a(&doc, PdfALevel::A1b).expect("validation runs");
    assert_eq!(result.stats.fonts_embedded, 0, "embedded: {:?}", result.stats);
    assert_eq!(result.stats.fonts_checked, 1, "one program was checked: {:?}", result.stats);
}
