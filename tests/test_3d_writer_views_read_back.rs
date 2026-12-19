//! A 3D annotation's views are written where a reader finds them.
//!
//! ISO 32000-1 §13.6.3, Tables 298, 300 and 304: the 3D stream's `/VA`
//! array holds the view dictionaries and `/DV` selects the default; the
//! annotation's `/3DV` may name one of them. `ThreeDAnnotation::add_view`
//! stored views that were never written, so a document built with three
//! views read back with none.

use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{PdfWriter, ThreeDAnnotation, ThreeDFormat, ThreeDStream, ThreeDView};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_annotation(
            ThreeDAnnotation::new(
                Rect::new(100.0, 400.0, 200.0, 150.0),
                ThreeDStream::new(vec![5u8; 8], ThreeDFormat::U3D),
            )
            .with_view(ThreeDView::front().with_name("Front"))
            .add_view(ThreeDView::top().with_name("Top"))
            .add_view(ThreeDView::right().with_name("Right")),
        );
    }
    writer.finish().expect("the writer finishes")
}

#[test]
fn test_written_views_read_back_in_order() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let art = doc.three_d(0).unwrap();
    assert_eq!(art.len(), 1);
    assert_eq!(art[0].views, vec!["Front", "Top", "Right"]);
    assert_eq!(art[0].default_view.as_deref(), Some("Front"));
    assert_eq!(art[0].default_view_index, Some(0));
    let front = &art[0].view_entries[0];
    assert_eq!(front.internal_name.as_deref(), Some("Front"));
    assert_eq!(front.matrix_source.as_deref(), Some("M"));
    assert!(front.camera_to_world.is_some());
}
