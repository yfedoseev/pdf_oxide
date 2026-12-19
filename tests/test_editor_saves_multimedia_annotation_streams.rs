//! New sound, movie, 3D and link-with-sound annotations added through the
//! editor are saved together with the stream objects their dictionaries
//! point at.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{
    LinkAction, LinkAnnotation, MovieAnnotation, SoundAnnotation, SoundData, ThreeDAnnotation,
    ThreeDFormat, ThreeDStream,
};

const SOUND_MARKER: &[u8] = b"SOUND-PAYLOAD-MARKER";
const MOVIE_MARKER: &[u8] = b"MOVIE-PAYLOAD-MARKER";
const THREED_MARKER: &[u8] = b"THREED-PAYLOAD-MARKER";
const LINK_SOUND_MARKER: &[u8] = b"LINKSOUND-PAYLOAD-MARKER";

fn one_page_document() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R >>".to_vec(),
        ),
        (4, 0, stream_body("", b"0 g")),
    ])
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// The data of the stream `obj` names, loaded from `doc`.
fn stream_data(doc: &PdfDocument, obj: &Object) -> Vec<u8> {
    let resolved = doc.resolve_object(obj).expect("reference resolves");
    match &resolved {
        Object::Stream { .. } => resolved.decode_stream_data().expect("stream decodes"),
        other => panic!("expected a stream, found {}", other.type_name()),
    }
}

fn saved_annotations(
    with: impl FnOnce(&mut pdf_oxide::editor::dom::PdfPage),
) -> (PdfDocument, Vec<u8>) {
    let mut editor = DocumentEditor::from_bytes(one_page_document()).unwrap();
    let mut page = editor.get_page(0).unwrap();
    with(&mut page);
    editor.save_page(page).unwrap();
    let bytes = editor.save_to_bytes().unwrap();
    (PdfDocument::from_bytes(bytes.clone()).unwrap(), bytes)
}

fn raw_entry(doc: &PdfDocument, subtype: &str, key: &str) -> Object {
    let annots = doc.get_annotations(0).unwrap();
    let annot = annots
        .iter()
        .find(|a| a.subtype.as_deref() == Some(subtype))
        .unwrap_or_else(|| panic!("a {subtype} annotation is saved"));
    annot
        .raw_dict
        .as_ref()
        .and_then(|d| d.get(key))
        .cloned()
        .unwrap_or_else(|| panic!("the {subtype} annotation has /{key}"))
}

#[test]
fn test_editor_saves_sound_annotation_with_its_sound_stream() {
    let (doc, bytes) = saved_annotations(|page| {
        page.add_annotation(SoundAnnotation::new(
            Rect::new(10.0, 10.0, 20.0, 20.0),
            SOUND_MARKER.to_vec(),
            8000,
        ));
    });
    let sound = raw_entry(&doc, "Sound", "Sound");
    assert_eq!(stream_data(&doc, &sound), SOUND_MARKER);
    assert!(contains(&bytes, b"/Sound"));
}

#[test]
fn test_editor_saves_movie_annotation_with_its_embedded_file() {
    let (doc, _) = saved_annotations(|page| {
        page.add_annotation(MovieAnnotation::new(
            Rect::new(10.0, 40.0, 60.0, 60.0),
            "clip.mov",
            MOVIE_MARKER.to_vec(),
        ));
    });
    let movie = raw_entry(&doc, "Movie", "Movie");
    let movie = doc.resolve_object(&movie).unwrap();
    let spec = movie
        .as_dict()
        .and_then(|d| d.get("F"))
        .expect("the movie dictionary names a file specification");
    let spec = doc.resolve_object(spec).unwrap();
    let embedded = spec
        .as_dict()
        .and_then(|d| d.get("EF"))
        .and_then(|ef| ef.as_dict())
        .and_then(|ef| ef.get("F"))
        .expect("the file specification embeds the file");
    assert_eq!(stream_data(&doc, embedded), MOVIE_MARKER);
}

#[test]
fn test_editor_saves_three_d_annotation_with_its_scene_stream() {
    let (doc, _) = saved_annotations(|page| {
        page.add_annotation(ThreeDAnnotation::new(
            Rect::new(80.0, 10.0, 100.0, 100.0),
            ThreeDStream::new(THREED_MARKER.to_vec(), ThreeDFormat::U3D),
        ));
    });
    let scene = raw_entry(&doc, "3D", "3DD");
    assert_eq!(stream_data(&doc, &scene), THREED_MARKER);
}

#[test]
fn test_editor_saves_link_with_sound_action_and_its_stream() {
    let (doc, _) = saved_annotations(|page| {
        page.add_annotation(LinkAnnotation::with_action(
            Rect::new(10.0, 200.0, 50.0, 20.0),
            LinkAction::Sound(SoundData::new(LINK_SOUND_MARKER.to_vec(), 8000)),
        ));
    });
    let action = raw_entry(&doc, "Link", "A");
    let action = doc.resolve_object(&action).unwrap();
    let sound = action
        .as_dict()
        .and_then(|d| d.get("Sound"))
        .expect("the sound action names its stream");
    assert_eq!(stream_data(&doc, sound), LINK_SOUND_MARKER);
}

/// An ordinary annotation with nothing outside its dictionary saves as it did.
#[test]
fn test_editor_saves_plain_link_annotation_without_extra_objects() {
    let (plain, plain_bytes) = saved_annotations(|page| {
        page.add_annotation(LinkAnnotation::uri(
            Rect::new(10.0, 10.0, 50.0, 20.0),
            "https://example.com/",
        ));
    });
    let annots = plain.get_annotations(0).unwrap();
    assert_eq!(annots.len(), 1);
    assert!(!contains(&plain_bytes, b"/Sound"));
    assert_eq!(annots[0].subtype.as_deref(), Some("Link"));
}
