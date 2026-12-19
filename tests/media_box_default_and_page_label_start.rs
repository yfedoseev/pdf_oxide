//! A page without a usable `/MediaBox` reads the same through every API, and
//! a page-label start value past 32 bits is kept.
//!
//! ISO 32000-1:2008 Table 30 makes `/MediaBox` required (inheritable). A page
//! without one, or with an array that is not a rectangle, is a broken file;
//! viewers lay such a page out as US Letter. `get_page_media_box` returned an
//! error for it while the renderer's `get_page_info` assumed Letter, and a
//! three-number array was filled in element by element.
//!
//! §12.4.2, Table 159: `/St` is "the value of the numeric portion for the
//! first page label in the range", an integer of at least 1 with no upper
//! bound. It was cast to 32 bits, and the label number was computed without
//! an overflow check.

use pdf_oxide::PdfDocument;

fn file(page: &str, catalog_extra: &str, pages: usize) -> Vec<u8> {
    let kids: String = (0..pages).map(|i| format!("{} 0 R ", 3 + i)).collect();
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"),
    ];
    for _ in 0..pages {
        objects.push(format!("<< /Type /Page /Parent 2 0 R {page} >>"));
    }
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

const LETTER: (f32, f32, f32, f32) = (0.0, 0.0, 612.0, 792.0);

#[test]
fn test_page_without_media_box_reads_as_letter() {
    let doc = PdfDocument::from_bytes(file("", "", 1)).unwrap();
    assert_eq!(doc.get_page_media_box(0).unwrap(), LETTER);
}

#[test]
fn test_media_box_of_three_numbers_reads_as_letter() {
    let doc = PdfDocument::from_bytes(file("/MediaBox [0 0 300]", "", 1)).unwrap();
    assert_eq!(doc.get_page_media_box(0).unwrap(), LETTER);
}

#[test]
fn test_well_formed_media_box_is_kept() {
    let doc = PdfDocument::from_bytes(file("/MediaBox [0 0 300 400]", "", 1)).unwrap();
    assert_eq!(doc.get_page_media_box(0).unwrap(), (0.0, 0.0, 300.0, 400.0));
}

#[cfg(feature = "rendering")]
#[test]
fn test_renderer_page_info_agrees_with_the_media_box_api() {
    for page in ["", "/MediaBox [0 0 300]", "/MediaBox [0 0 300 400]"] {
        let doc = PdfDocument::from_bytes(file(page, "", 1)).unwrap();
        let info = doc.get_page_info(0).unwrap();
        let (x0, y0, x1, y1) = doc.get_page_media_box(0).unwrap();
        assert_eq!(
            (info.media_box.x, info.media_box.y, info.media_box.width, info.media_box.height),
            (x0, y0, x1 - x0, y1 - y0),
            "{page:?}"
        );
    }
}

#[test]
fn test_page_label_start_past_32_bits_is_kept() {
    let mut doc = pdf_oxide::api::Pdf::from_bytes(file(
        "/MediaBox [0 0 612 792]",
        "/PageLabels << /Nums [0 << /S /D /St 5000000000 >>] >>",
        2,
    ))
    .unwrap();
    assert_eq!(doc.page_label(0).unwrap(), "5000000000");
    assert_eq!(doc.page_label(1).unwrap(), "5000000001");
}

#[test]
fn test_page_label_at_the_32_bit_limit_continues_past_it() {
    let mut doc = pdf_oxide::api::Pdf::from_bytes(file(
        "/MediaBox [0 0 612 792]",
        "/PageLabels << /Nums [0 << /S /D /St 4294967295 >>] >>",
        2,
    ))
    .unwrap();
    assert_eq!(doc.page_label(0).unwrap(), "4294967295");
    assert_eq!(doc.page_label(1).unwrap(), "4294967296");
}
