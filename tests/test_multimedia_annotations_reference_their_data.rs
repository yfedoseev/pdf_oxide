//! Multimedia annotations are written with the objects they must reference.
//!
//! ISO 32000-1: a sound annotation's `/Sound` stream (Table 185), a movie
//! annotation's `/Movie` dictionary and its file (Table 186), a screen
//! annotation's rendition action with its `/R` rendition and `/AN`
//! annotation (Tables 187 and 214), and a 3D annotation's `/3DD` stream
//! (Table 298) are all required. The builders left them "to be added by the
//! caller", and the writer never added them, so every one was written
//! without its data.

use pdf_oxide::annotations::{LinkAction, SubtypeEntries};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{
    MediaClip, MediaRendition, MovieAnnotation, PdfWriter, ScreenAnnotation, SoundAnnotation,
    ThreeDAnnotation, ThreeDFormat, ThreeDStream,
};
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_annotation(SoundAnnotation::new(
            Rect::new(72.0, 700.0, 20.0, 20.0),
            vec![0u8, 1, 2, 3],
            8000,
        ));
        page.add_annotation(MovieAnnotation::new(
            Rect::new(72.0, 600.0, 160.0, 90.0),
            "clip.mov",
            vec![9u8; 8],
        ));
        page.add_annotation(ScreenAnnotation::new(
            Rect::new(72.0, 400.0, 160.0, 90.0),
            MediaRendition::new(
                MediaClip::new("clip.mp4", vec![7u8; 8]).with_mime_type("video/mp4"),
            ),
        ));
        page.add_annotation(ThreeDAnnotation::new(
            Rect::new(300.0, 400.0, 160.0, 90.0),
            ThreeDStream::new(vec![5u8; 8], ThreeDFormat::U3D),
        ));
    }
    writer.finish().expect("the writer finishes")
}

fn stream_bytes(doc: &PdfDocument, object: &Object) -> Vec<u8> {
    let Object::Reference(r) = object else {
        panic!("not a reference: {object:?}");
    };
    doc.load_object(*r)
        .unwrap()
        .decode_stream_data()
        .expect("a stream")
}

#[test]
fn test_each_multimedia_annotation_references_its_data() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 4);

    let Some(SubtypeEntries::Sound {
        sound: Some(sound), ..
    }) = &annots[0].subtype_entries
    else {
        panic!("the sound annotation has no /Sound: {:?}", annots[0].subtype_entries);
    };
    assert_eq!(stream_bytes(&doc, &Object::Reference(*sound)), vec![0u8, 1, 2, 3]);

    let Some(SubtypeEntries::Movie {
        movie: Some(movie), ..
    }) = &annots[1].subtype_entries
    else {
        panic!("the movie annotation has no /Movie: {:?}", annots[1].subtype_entries);
    };
    let spec = movie
        .as_dict()
        .and_then(|m| m.get("F"))
        .expect("a movie file");
    let spec = doc.load_object(spec.as_reference().unwrap()).unwrap();
    let file = spec
        .as_dict()
        .unwrap()
        .get("EF")
        .and_then(|ef| ef.as_dict())
        .unwrap()["F"]
        .clone();
    assert_eq!(stream_bytes(&doc, &file), vec![9u8; 8]);

    let Some(SubtypeEntries::Screen {
        action: Some(LinkAction::Rendition { annotation, .. }),
        ..
    }) = &annots[2].subtype_entries
    else {
        panic!("the screen annotation has no rendition action: {:?}", annots[2].subtype_entries);
    };
    assert!(annotation.is_some(), "the rendition action has no /AN");
    let raw = annots[2].raw_dict.as_ref().expect("raw dictionary");
    let action = raw.get("A").and_then(|a| a.as_dict()).expect("an action");
    let rendition = doc
        .load_object(action["R"].as_reference().expect("/R"))
        .unwrap();
    let clip = doc
        .load_object(rendition.as_dict().unwrap()["C"].as_reference().unwrap())
        .unwrap();
    let spec = doc
        .load_object(clip.as_dict().unwrap()["D"].as_reference().unwrap())
        .unwrap();
    let file = spec
        .as_dict()
        .unwrap()
        .get("EF")
        .and_then(|ef| ef.as_dict())
        .unwrap()["F"]
        .clone();
    assert_eq!(stream_bytes(&doc, &file), vec![7u8; 8]);

    let Some(SubtypeEntries::ThreeD {
        artwork: Some(artwork),
        ..
    }) = &annots[3].subtype_entries
    else {
        panic!("the 3D annotation has no /3DD: {:?}", annots[3].subtype_entries);
    };
    assert_eq!(stream_bytes(&doc, &Object::Reference(*artwork)), vec![5u8; 8]);
}
