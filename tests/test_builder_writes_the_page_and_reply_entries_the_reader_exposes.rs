//! The builder writes the entries the reader exposes: a page's transition,
//! display duration and user unit (ISO 32000-1:2008 §12.4.4.1 and Table 30)
//! and a note's reply link (§12.5.6.2). Each is read back through the reader.

use pdf_oxide::annotation_types::ReplyType;
use pdf_oxide::geometry::Rect;
use pdf_oxide::presentation::{PageTransition, TransitionDirection, TransitionStyle};
use pdf_oxide::writer::{PdfWriter, TextAnnotation};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_page_transition_duration_and_user_unit_round_trip() {
    let mut w = PdfWriter::new();
    {
        let mut page = w.add_page(200.0, 200.0);
        page.set_page_transition(
            PageTransition::new(TransitionStyle::Wipe)
                .with_duration(2.5)
                .with_direction(TransitionDirection::Degrees(90.0)),
        );
        page.set_page_duration(7.0).unwrap();
        page.set_user_unit(2.0).unwrap();
    }
    w.add_page(200.0, 200.0);
    let doc = PdfDocument::from_bytes(w.finish().unwrap()).unwrap();

    let t = doc.page_transition(0).unwrap().expect("transition");
    assert_eq!(t.style, TransitionStyle::Wipe);
    assert_eq!(t.duration, 2.5);
    assert_eq!(t.direction, TransitionDirection::Degrees(90.0));
    assert_eq!(doc.page_display_duration(0).unwrap(), Some(7.0));
    assert_eq!(doc.page_user_unit(0).unwrap(), 2.0);

    // The second page says none of it.
    assert!(doc.page_transition(1).unwrap().is_none());
    assert_eq!(doc.page_display_duration(1).unwrap(), None);
    assert_eq!(doc.page_user_unit(1).unwrap(), 1.0);
}

#[test]
fn test_values_the_standard_does_not_allow_are_refused() {
    let mut w = PdfWriter::new();
    let mut page = w.add_page(100.0, 100.0);
    assert!(page.set_user_unit(0.0).is_err());
    assert!(page.set_user_unit(f32::NAN).is_err());
    assert!(page.set_page_duration(-1.0).is_err());
    assert!(page.set_page_duration(f32::INFINITY).is_err());
}

#[test]
fn test_a_note_names_the_annotation_it_replies_to() {
    let mut w = PdfWriter::new();
    {
        let mut page = w.add_page(200.0, 200.0);
        page.add_text_note(TextAnnotation::new(Rect::new(10.0, 10.0, 20.0, 20.0), "question"));
        page.add_text_note(
            TextAnnotation::new(Rect::new(40.0, 10.0, 20.0, 20.0), "answer")
                .with_reply_to(0, ReplyType::Reply),
        );
        page.add_text_note(
            TextAnnotation::new(Rect::new(70.0, 10.0, 20.0, 20.0), "grouped")
                .with_reply_to(0, ReplyType::Group),
        );
    }
    let doc = PdfDocument::from_bytes(w.finish().unwrap()).unwrap();
    let notes = doc.get_annotations(0).unwrap();
    assert_eq!(notes.len(), 3);
    assert!(notes[0].in_reply_to.is_none());
    let first_object = notes[1].in_reply_to.expect("reply names its parent");
    assert_eq!(notes[2].in_reply_to, Some(first_object), "both name the first note");
    assert_eq!(notes[1].reply_type, Some(ReplyType::Reply));
    assert_eq!(notes[2].reply_type, Some(ReplyType::Group));
}

#[test]
fn test_a_reply_to_nothing_or_to_itself_fails_the_write() {
    for parent in [0usize, 5] {
        let mut w = PdfWriter::new();
        {
            let mut page = w.add_page(100.0, 100.0);
            page.add_text_note(
                TextAnnotation::new(Rect::new(1.0, 1.0, 10.0, 10.0), "lost")
                    .with_reply_to(parent, ReplyType::Reply),
            );
        }
        assert!(w.finish().is_err(), "parent {parent}");
    }
}

/// A note with a reply link added through the page editor is written one
/// annotation at a time, without the link: that is said, not silent.
#[test]
fn test_a_reply_link_on_a_note_added_through_the_page_editor_is_reported() {
    use pdf_oxide::editor::DocumentEditor;
    use pdf_oxide::extractors::warnings::drain_global_warnings;

    let mut w = PdfWriter::new();
    w.add_page(100.0, 100.0);
    let mut editor =
        DocumentEditor::from_document(PdfDocument::from_bytes(w.finish().unwrap()).unwrap())
            .unwrap();
    let mut page = editor.get_page(0).unwrap();
    let _ = drain_global_warnings();
    page.add_annotation(
        TextAnnotation::new(Rect::new(1.0, 1.0, 10.0, 10.0), "answer")
            .with_reply_to(0, ReplyType::Reply),
    );
    let warnings = drain_global_warnings();
    assert!(warnings.iter().any(|w| w.message.contains("reply link")), "{warnings:?}");
}
