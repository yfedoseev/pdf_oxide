//! A movie's poster image and a screen annotation's appearance stream reach
//! the output (ISO 32000-1 Table 295, §12.5.5, §12.5.6.18) instead of being
//! accepted and dropped.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{
    MediaClip, MediaRendition, MovieAnnotation, MovieData, PdfWriter, ScreenAnnotation,
};
use pdf_oxide::PdfDocument;

fn jpeg_1x1() -> Vec<u8> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new(&mut out)
        .encode(&[200, 30, 30], 1, 1, image::ExtendedColorType::Rgb8)
        .expect("encodes a 1x1 JPEG");
    out
}

const MARKER: &str = "0.2 0.4 0.6 rg 0 0 5 5 re f % screen-appearance-marker";

fn build(poster: Option<Vec<u8>>) -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(200.0, 200.0);
        let mut movie = MovieData::new("clip.mov", vec![1, 2, 3, 4]);
        if let Some(poster) = poster {
            movie = movie.with_poster(poster).expect("a JPEG is a valid poster");
        }
        page.add_annotation(MovieAnnotation::from_movie_data(
            Rect::new(10.0, 100.0, 80.0, 60.0),
            movie,
        ));
        let mut screen = ScreenAnnotation::new(
            Rect::new(100.0, 100.0, 80.0, 60.0),
            MediaRendition::new(MediaClip::new("clip.mp4", vec![5, 6, 7, 8])),
        );
        screen.appearance = Some(MARKER.as_bytes().to_vec());
        page.add_annotation(screen);
    }
    writer.finish().expect("builds")
}

fn annotation(doc: &PdfDocument, subtype: &str) -> std::collections::HashMap<String, Object> {
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(|s| s.as_integer())
        .unwrap_or(0) as u32;
    (1..size)
        .filter_map(|id| doc.load_object(ObjectRef::new(id, 0)).ok())
        .filter_map(|o| o.as_dict().cloned())
        .find(|d| {
            d.get("Type").and_then(|t| t.as_name()) == Some("Annot")
                && d.get("Subtype").and_then(|s| s.as_name()) == Some(subtype)
        })
        .unwrap_or_else(|| panic!("no {subtype} annotation"))
}

#[test]
fn test_a_movie_poster_is_written_as_an_image_xobject() {
    let doc = PdfDocument::from_bytes(build(Some(jpeg_1x1()))).expect("parses");
    let movie = annotation(&doc, "Movie");
    let Some(Object::Dictionary(movie_dict)) = movie.get("Movie") else {
        panic!("no /Movie dictionary");
    };
    let Some(Object::Reference(poster)) = movie_dict.get("Poster") else {
        panic!("/Poster is not a reference: {:?}", movie_dict.get("Poster"));
    };
    let Object::Stream { dict, .. } = doc.load_object(*poster).expect("loads") else {
        panic!("/Poster is not a stream");
    };
    assert_eq!(dict.get("Subtype").and_then(|s| s.as_name()), Some("Image"));
}

#[test]
fn test_a_movie_without_a_poster_writes_no_poster_entry() {
    let doc = PdfDocument::from_bytes(build(None)).expect("parses");
    let movie = annotation(&doc, "Movie");
    let Some(Object::Dictionary(movie_dict)) = movie.get("Movie") else {
        panic!("no /Movie dictionary");
    };
    assert!(!movie_dict.contains_key("Poster"));
}

#[test]
fn test_a_poster_that_is_not_an_image_is_refused() {
    let result = MovieData::new("clip.mov", vec![1]).with_poster(b"not an image".to_vec());
    assert!(result.is_err());
}

#[test]
fn test_a_screen_annotation_appearance_becomes_its_normal_appearance() {
    let doc = PdfDocument::from_bytes(build(None)).expect("parses");
    let screen = annotation(&doc, "Screen");
    let Some(Object::Dictionary(ap)) = screen.get("AP") else {
        panic!("no /AP");
    };
    let Some(Object::Reference(n)) = ap.get("N") else {
        panic!("/AP /N is not a reference");
    };
    let stream = doc.load_object(*n).expect("loads");
    let content = stream.decode_stream_data().expect("decodes");
    assert!(String::from_utf8_lossy(&content).contains("screen-appearance-marker"));
    assert!(!screen.contains_key("MK"), "the stand-in background is not also written");
}
