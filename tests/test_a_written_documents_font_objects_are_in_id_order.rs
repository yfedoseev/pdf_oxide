//! A document `PdfWriter` writes lists its Base-14 font objects in id order.
//!
//! The writer keeps its fonts in a `HashMap` by name and emitted the font
//! objects by iterating it, so two writes of the same document laid the
//! fonts out in two different orders: valid files both, with every offset
//! recorded in the cross-reference table, but not the same bytes. ISO
//! 32000-1:2008 §7.5.4 lets objects appear in any order, which is why the
//! output was correct; identical input producing identical output is what
//! the library promises its callers, and that is a property of the order
//! chosen, not of the spec. The fonts are emitted in ascending object id.

use pdf_oxide::writer::PdfWriter;

const FONTS: [&str; 8] = [
    "Helvetica",
    "Helvetica-Bold",
    "Times-Roman",
    "Times-Bold",
    "Courier",
    "Courier-Bold",
    "Symbol",
    "ZapfDingbats",
];

/// The object numbers of the `/Type /Font` objects, in the order they
/// appear in the file.
fn font_object_ids_in_file_order(pdf: &[u8]) -> Vec<u32> {
    let text = String::from_utf8_lossy(pdf);
    let mut ids = Vec::new();
    let mut pos = 0;
    while let Some(i) = text[pos..].find(" 0 obj") {
        let at = pos + i;
        let start = text[..at].rfind('\n').map(|n| n + 1).unwrap_or(0);
        let id: Option<u32> = text[start..at].trim().parse().ok();
        let body_end = text[at..]
            .find("endobj")
            .map(|e| at + e)
            .unwrap_or(text.len());
        if let Some(id) = id {
            if text[at..body_end].contains("/Type /Font")
                || text[at..body_end].contains("/Type/Font")
            {
                ids.push(id);
            }
        }
        pos = at + 6;
    }
    ids
}

#[test]
fn test_font_objects_appear_in_ascending_id_order() {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        for (k, font) in FONTS.iter().enumerate() {
            page.add_text("Sample", 72.0, 700.0 - 20.0 * k as f32, font, 12.0);
        }
    }
    let pdf = writer.finish().expect("write");
    let ids = font_object_ids_in_file_order(&pdf);
    // The writer registers the standard fourteen up front; at least the
    // eight used are there.
    assert!(ids.len() >= FONTS.len(), "at least eight font objects, got {ids:?}");
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(ids, sorted, "the font objects are written in id order");
}
