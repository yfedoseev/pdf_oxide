//! A page tree whose nodes carry no `/Type` is read by the shape of its
//! nodes: one with `/Kids` is a page tree node, one without is a page.
//!
//! ISO 32000-1:2008 Tables 29 and 30 make `/Type` required on both kinds of
//! node, and its absence leaves nothing undetermined: a page tree node is the
//! one with `/Kids` (Table 29), and a page is a leaf. pdfium treats any node
//! without `/Kids` as a page and renders such a file as a blank page; we
//! failed the lookup with `Node missing Type`, so a document whose page count
//! was right had no page that could be opened. Four fuzzer-reduced
//! files in pdfium's corpus are shaped exactly like this fixture.
//!
//! The fixture is built in code: no `/Type` on the catalog, the page tree
//! node or the page, and no `/MediaBox`, so the page takes the Letter default.

use pdf_oxide::PdfDocument;

fn untyped_tree() -> Vec<u8> {
    let content = b"0 0 1 rg 10 10 50 50 re f\n";
    let objects = [
        "<< /Pages 2 0 R >>".to_string(),
        "<< /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Parent 2 0 R /Contents 4 0 R >>".to_string(),
        format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            content.len(),
            std::str::from_utf8(content).unwrap()
        ),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_the_page_is_found_and_counted() {
    let doc = PdfDocument::from_bytes(untyped_tree()).expect("open");
    assert_eq!(doc.page_count().expect("count"), 1);
    let page = doc.get_page(0).expect("the untyped leaf is the page");
    assert!(
        page.as_dict().and_then(|d| d.get("Contents")).is_some(),
        "the page dictionary is the leaf's"
    );
}

#[test]
fn test_the_page_extracts_without_error() {
    let doc = PdfDocument::from_bytes(untyped_tree()).expect("open");
    let text = doc
        .extract_text(0)
        .expect("a page with no text extracts as empty");
    assert!(text.trim().is_empty());
}

#[cfg(feature = "rendering")]
#[test]
fn test_the_page_renders_at_the_letter_default() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(untyped_tree()).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    let img = image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_rgb8();
    assert_eq!((img.width(), img.height()), (612, 792), "no /MediaBox: Letter");
    let p = img.get_pixel(30, 792 - 30);
    assert!(p[2] > 200 && p[0] < 50, "the blue square is painted: {:?}", p);
}

/// A stream that says nothing of its kind and has `/Kids` holds one slot of the tree, in
/// the count and in the pages that can be opened: each walk takes it for the same.
#[test]
fn test_an_untyped_stream_with_kids_holds_one_slot_in_every_walk() {
    let page = |width: u32| format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} 9] >>");
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] >>".to_string(),
        "<< /Kids [5 0 R 6 0 R] /Length 0 >>\nstream\n\nendstream".to_string(),
        page(40),
        page(50),
        page(60),
    ];
    for (number, object) in (1..).zip(objects) {
        pdf.extend_from_slice(format!("{number} 0 obj\n{object}\nendobj\n").as_bytes());
    }
    pdf.extend_from_slice(b"trailer\n<< /Size 7 /Root 1 0 R >>\n%%EOF\n");
    let doc = PdfDocument::from_bytes(pdf.clone()).expect("open");
    assert_eq!(doc.page_count().expect("count"), 2);
    let second = doc.get_page_media_box(1).expect("the page after it");
    assert_eq!(second, (0.0, 0.0, 40.0, 9.0));
    let editor = pdf_oxide::editor::DocumentEditor::from_bytes(pdf).expect("editor");
    assert_eq!(editor.current_page_count(), 2);
}
