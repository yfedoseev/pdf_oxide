//! An embedded font's `/FontBBox` is written as its corners.
//!
//! Table 122: `/FontBBox` is "a rectangle ... expressed in the glyph coordinate
//! system, specifying the font bounding box", written `[llx lly urx ury]`. The
//! writer passed the font's corners `(xMin, yMin, xMax, yMax)` to a helper that
//! takes `(x, y, width, height)` and adds, so both upper corners came out as
//! sums: DejaVu Sans's box was written with its upper corners at 772 and 769
//! instead of 1793 and 1232, cutting off the tops of accented capitals for
//! any reader that clips to it.

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{DocumentBuilder, EmbeddedFont};
use pdf_oxide::PdfDocument;
use std::path::Path;

#[test]
fn test_the_font_bbox_is_the_fonts_own_corners() {
    let font = EmbeddedFont::from_file(Path::new("tests/fixtures/fonts/DejaVuSans.ttf"))
        .expect("fixture font parses");
    let (llx, lly, urx, ury) = font.bbox;
    let mut builder = DocumentBuilder::new().register_embedded_font("DejaVu", font);
    builder
        .a4_page()
        .font("DejaVu", 12.0)
        .at(72.0, 700.0)
        .text("ÉÖ")
        .done();
    let doc = PdfDocument::from_bytes(builder.build().expect("build")).expect("parse");

    let written: Vec<f64> = doc
        .all_object_ids()
        .into_iter()
        .filter_map(|id| doc.load_object(ObjectRef::new(id, 0)).ok())
        .find_map(|o| {
            let d = o.as_dict()?;
            (d.get("Type").and_then(|t| t.as_name()) == Some("FontDescriptor"))
                .then(|| d.get("FontBBox").cloned())?
        })
        .and_then(|b| match b {
            Object::Array(a) => Some(
                a.iter()
                    .filter_map(|v| v.as_real().or_else(|| v.as_integer().map(|i| i as f64)))
                    .collect(),
            ),
            _ => None,
        })
        .expect("a FontDescriptor with a FontBBox");
    assert_eq!(
        written,
        vec![llx as f64, lly as f64, urx as f64, ury as f64],
        "the FontBBox is not the font's [xMin yMin xMax yMax]"
    );
}
