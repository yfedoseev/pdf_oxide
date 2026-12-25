//! An annotation just added to a page takes the same changes as one read from
//! the file: its text, its colour and its place.

use pdf_oxide::api::Pdf;
use pdf_oxide::editor::{AnnotationWrapper, PdfPage};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{
    Annotation, CaretAnnotation, FileAttachmentAnnotation, FreeTextAnnotation, InkAnnotation,
    LineAnnotation, LinkAnnotation, MovieAnnotation, PolygonAnnotation, PopupAnnotation,
    RedactAnnotation, RichMediaAnnotation, RichMediaContent, ScreenAnnotation, ShapeAnnotation,
    SoundAnnotation, StampAnnotation, StampType, TextAnnotation, TextMarkupAnnotation,
    ThreeDAnnotation, ThreeDFormat, ThreeDStream, WatermarkAnnotation,
};
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

const NEW_PLACE: Rect = Rect {
    x: 200.0,
    y: 300.0,
    width: 120.0,
    height: 60.0,
};

fn highlight(rect: Rect) -> TextMarkupAnnotation {
    TextMarkupAnnotation::highlight(rect, vec![quad(rect)])
}

fn quad(r: Rect) -> [f64; 8] {
    let (left, bottom) = (f64::from(r.x), f64::from(r.y));
    let (right, top) = (left + f64::from(r.width), bottom + f64::from(r.height));
    [left, bottom, right, bottom, right, top, left, top]
}

/// The dictionary saved for `annotation` once `change` has been made to it.
fn saved(
    annotation: impl Into<Annotation>,
    change: impl FnOnce(&mut AnnotationWrapper),
) -> HashMap<String, Object> {
    let mut pdf = Pdf::from_text("A page").unwrap();
    let mut page: PdfPage = pdf.page(0).unwrap();
    page.add_annotation(annotation);
    let index = page.annotations().len() - 1;
    change(page.annotation_mut(index).unwrap());
    pdf.save_page(page).unwrap();
    let bytes = pdf.to_bytes().unwrap();
    let document = PdfDocument::from_bytes(bytes).unwrap();
    let mut annotations = document.get_annotations(0).unwrap();
    assert_eq!(annotations.len(), 1);
    annotations.remove(0).raw_dict.unwrap()
}

fn numbers(dict: &HashMap<String, Object>, key: &str) -> Vec<f64> {
    let array = dict[key].as_array().unwrap();
    array
        .iter()
        .flat_map(|value| match value {
            Object::Array(inner) => inner.clone(),
            other => vec![other.clone()],
        })
        .map(|value| match value {
            Object::Integer(i) => i as f64,
            Object::Real(r) => r,
            other => panic!("{key} holds {other:?}"),
        })
        .collect()
}

fn assert_near(found: &[f64], expected: &[f64]) {
    assert_eq!(found.len(), expected.len(), "{found:?}");
    for (a, b) in found.iter().zip(expected) {
        assert!((a - b).abs() < 0.01, "{found:?} is not {expected:?}");
    }
}

const NEW_RECT: [f64; 4] = [200.0, 300.0, 320.0, 360.0];

#[test]
fn test_the_text_colour_and_place_of_a_new_note_are_saved_as_set() {
    let note = TextAnnotation::new(Rect::new(50.0, 50.0, 20.0, 20.0), "before");
    let dict = saved(note, |a| {
        assert_eq!(a.contents(), Some("before"));
        a.set_contents("after");
        a.set_color(1.0, 0.0, 0.5);
        a.set_rect(NEW_PLACE);
        assert_eq!(a.contents(), Some("after"));
        assert_eq!(a.color(), Some((1.0, 0.0, 0.5)));
        assert_eq!(a.rect(), NEW_PLACE);
    });
    assert_eq!(dict["Contents"].as_string(), Some(b"after".as_slice()));
    assert_near(&numbers(&dict, "C"), &[1.0, 0.0, 0.5]);
    assert_near(&numbers(&dict, "Rect"), &NEW_RECT);
}

#[test]
fn test_the_colour_of_a_new_highlight_can_be_taken_away() {
    let mark = highlight(Rect::new(50.0, 50.0, 60.0, 10.0));
    let dict = saved(mark, |a| {
        assert!(a.color().is_some());
        a.clear_color();
        assert_eq!(a.color(), None);
    });
    assert!(!dict.contains_key("C"), "{dict:?}");
}

/// §12.5.6.10: quadrilaterals outside `/Rect` are to be ignored, so a mark
/// whose quadrilaterals stayed behind would show nothing.
#[test]
fn test_the_marked_quadrilaterals_move_with_a_new_highlight() {
    let mark = highlight(Rect::new(50.0, 50.0, 60.0, 10.0));
    let dict = saved(mark, |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&dict, "Rect"), &NEW_RECT);
    assert_near(&numbers(&dict, "QuadPoints"), &quad(NEW_PLACE));
}

/// The rectangle of these keeps a margin around the points: 10 points for a
/// line, 5 for a polygon, the line width and 2 for ink.
#[test]
fn test_the_points_of_a_new_line_polygon_and_drawing_move_into_the_rectangle() {
    let line = saved(LineAnnotation::new((50.0, 50.0), (90.0, 70.0)), |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&line, "Rect"), &NEW_RECT);
    assert_near(&numbers(&line, "L"), &[210.0, 310.0, 310.0, 350.0]);

    let corners = vec![(50.0, 50.0), (90.0, 50.0), (70.0, 90.0)];
    let polygon = saved(PolygonAnnotation::polygon(corners), |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&polygon, "Rect"), &NEW_RECT);
    assert_near(&numbers(&polygon, "Vertices"), &[205.0, 305.0, 315.0, 305.0, 260.0, 355.0]);

    let stroke = vec![(50.0, 50.0), (90.0, 90.0)];
    let ink = InkAnnotation::with_stroke(stroke).with_line_width(1.0);
    let ink = saved(ink, |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&ink, "Rect"), &NEW_RECT);
    assert_near(&numbers(&ink, "InkList"), &[203.0, 303.0, 317.0, 357.0]);
}

#[test]
fn test_a_level_line_goes_to_the_middle_of_a_higher_rectangle() {
    let line = saved(LineAnnotation::new((50.0, 50.0), (90.0, 50.0)), |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&line, "L"), &[210.0, 330.0, 310.0, 330.0]);
}

/// A rectangle too small for the margins on both sides has the points in its
/// middle.
#[test]
fn test_a_line_moved_into_a_small_rectangle_stays_inside_it() {
    let line = LineAnnotation::new((50.0, 50.0), (90.0, 70.0));
    let line = saved(line, |a| a.set_rect(Rect::new(200.0, 300.0, 12.0, 60.0)));
    assert_near(&numbers(&line, "L"), &[206.0, 310.0, 206.0, 350.0]);
}

#[test]
fn test_a_change_a_new_annotation_cannot_take_is_refused() {
    let place = Rect::new(50.0, 50.0, 60.0, 20.0);
    let mut link = AnnotationWrapper::from_write(LinkAnnotation::uri(place, "https://example.com"));
    link.set_contents("text");
    assert_eq!(link.contents(), None);
    link.set_color(0.0, 0.0, 1.0);
    assert_eq!(link.color(), Some((0.0, 0.0, 1.0)));
    let mut stamp = AnnotationWrapper::from_write(StampAnnotation::new(place, StampType::Draft));
    stamp.set_color(0.0, 0.0, 1.0);
    assert_eq!(stamp.color(), None);
    stamp.set_contents("text");
    assert_eq!(stamp.contents(), Some("text"));
    let watermark = WatermarkAnnotation::new("COPY").with_rect(place);
    let mut watermark = AnnotationWrapper::from_write(watermark);
    watermark.set_color(0.0, 0.0, 1.0);
    watermark.clear_color();
    assert_eq!(watermark.color(), Some((0.0, 0.0, 1.0)));
}

/// One annotation of every kind, with whether it takes a text and a colour.
fn every_kind() -> Vec<(&'static str, Annotation, bool, bool)> {
    let place = Rect::new(50.0, 50.0, 60.0, 20.0);
    let data = || vec![0u8; 8];
    let clip = pdf_oxide::writer::MediaClip::new("a.mp4", data());
    let model = ThreeDStream::new(data(), ThreeDFormat::U3D);
    let drawn = vec![(50.0, 50.0), (90.0, 90.0)];
    vec![
        ("text", TextAnnotation::new(place, "old").into(), true, true),
        ("free text", FreeTextAnnotation::new(place, "old").into(), true, true),
        ("highlight", highlight(place).into(), true, true),
        ("line", LineAnnotation::new((50.0, 50.0), (90.0, 90.0)).into(), true, true),
        ("square", ShapeAnnotation::square(place).into(), true, true),
        ("polygon", PolygonAnnotation::polygon(drawn.clone()).into(), true, true),
        ("ink", InkAnnotation::with_stroke(drawn).into(), true, true),
        ("caret", CaretAnnotation::new(place).into(), true, true),
        ("file", FileAttachmentAnnotation::new(place, "a.txt").into(), true, true),
        (
            "watermark",
            WatermarkAnnotation::new("COPY").with_rect(place).into(),
            true,
            true,
        ),
        ("stamp", StampAnnotation::new(place, StampType::Draft).into(), true, false),
        ("redact", RedactAnnotation::new(place).into(), true, false),
        ("sound", SoundAnnotation::new(place, data(), 8000).into(), true, false),
        ("movie", MovieAnnotation::new(place, "a.mov", data()).into(), true, false),
        ("screen", ScreenAnnotation::from_clip(place, clip).into(), true, false),
        ("3d", ThreeDAnnotation::new(place, model).into(), true, false),
        (
            "media",
            RichMediaAnnotation::new(place, RichMediaContent::new()).into(),
            true,
            false,
        ),
        ("link", LinkAnnotation::uri(place, "https://example.com").into(), false, true),
        ("popup", PopupAnnotation::new(place).into(), false, false),
    ]
}

/// What a kind takes is read back as it was set; what it does not take leaves
/// it without one.
#[test]
fn test_every_kind_of_new_annotation_takes_what_it_is_written_with() {
    for (kind, annotation, has_text, has_colour) in every_kind() {
        let mut annotation = AnnotationWrapper::from_write(annotation);
        annotation.set_contents("new");
        assert_eq!(annotation.contents(), has_text.then_some("new"), "{kind}");
        annotation.set_color(0.25, 0.5, 0.75);
        assert_eq!(annotation.color(), has_colour.then_some((0.25, 0.5, 0.75)), "{kind}");
        annotation.set_rect(NEW_PLACE);
        let moved = annotation.rect();
        let corners = |r: Rect| [r.x, r.y, r.x + r.width, r.y + r.height].map(f64::from);
        assert_near(&corners(moved), &corners(NEW_PLACE));
    }
}

/// The colour of an annotation built in gray or CMYK is told as RGB (§10.3.2,
/// §10.3.5); one built transparent has none.
#[test]
fn test_the_colour_of_a_new_annotation_is_told_as_rgb() {
    use pdf_oxide::annotation_types::AnnotationColor;
    let place = Rect::new(50.0, 50.0, 60.0, 20.0);
    for (built, told) in [
        (AnnotationColor::Gray(0.5), Some((0.5, 0.5, 0.5))),
        (AnnotationColor::Cmyk(0.25, 0.5, 0.0, 0.25), Some((0.5, 0.25, 0.75))),
        (AnnotationColor::Cmyk(1.0, 0.0, 0.0, 0.5), Some((0.0, 0.5, 0.5))),
        (AnnotationColor::None, None),
    ] {
        let mut note = TextAnnotation::new(place, "note");
        note.color = Some(built);
        assert_eq!(AnnotationWrapper::from_write(note).color(), told);
    }
}

/// The parts of a mark that are not its rectangle go with it: the line of a
/// callout, the quadrilaterals of a link and of a redaction.
#[test]
fn test_the_parts_of_a_new_annotation_move_with_its_rectangle() {
    let place = Rect::new(50.0, 50.0, 60.0, 20.0);
    let callout = FreeTextAnnotation::new(place, "note")
        .with_callout_line(vec![50.0, 50.0, 80.0, 60.0, 110.0, 70.0]);
    let callout = saved(callout, |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&callout, "CL"), &[200.0, 300.0, 260.0, 330.0, 320.0, 360.0]);

    let mark = RedactAnnotation::with_quads(place, vec![quad(place)]);
    let mark = saved(mark, |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&mark, "QuadPoints"), &quad(NEW_PLACE));

    let link = LinkAnnotation::uri(place, "https://example.com")
        .with_quad_points(quad(place).map(|v| v as f32).to_vec());
    let link = saved(link, |a| a.set_rect(NEW_PLACE));
    assert_near(&numbers(&link, "QuadPoints"), &quad(NEW_PLACE));
}
