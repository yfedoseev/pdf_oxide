//! A poster image that has an alpha channel (a PNG with transparency) keeps it:
//! the image XObject carries an `/SMask` (ISO 32000-1 §11.6.5.3) that points at
//! a DeviceGray image of the same size, for a movie's `/Poster` (Table 295) and
//! for the poster a 3D or RichMedia annotation shows as its appearance. The
//! alpha used to be dropped, so a transparent poster was painted as an opaque
//! rectangle of whatever colour lay under the transparent pixels.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{
    MovieAnnotation, MovieData, PdfWriter, RichMediaAnnotation, ThreeDAnnotation, ThreeDFormat,
    ThreeDStream,
};
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

/// A 2 x 2 RGBA PNG whose pixels are red with alpha 0, 85, 170 and 255.
fn rgba_png() -> Vec<u8> {
    let mut img = image::RgbaImage::new(2, 2);
    for (i, p) in img.pixels_mut().enumerate() {
        *p = image::Rgba([255, 0, 0, (i as u8) * 85]);
    }
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode");
    out
}

fn document() -> Vec<u8> {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(300.0, 300.0);
        let movie = MovieData::new("clip.mov", vec![1, 2, 3, 4])
            .with_poster(rgba_png())
            .expect("a PNG is a valid poster");
        page.add_annotation(MovieAnnotation::from_movie_data(
            Rect::new(10.0, 10.0, 80.0, 60.0),
            movie,
        ));
        let three_d = ThreeDAnnotation::new(
            Rect::new(10.0, 100.0, 80.0, 60.0),
            ThreeDStream::new(vec![5u8; 8], ThreeDFormat::U3D),
        )
        .with_poster(rgba_png())
        .expect("a PNG");
        page.add_annotation(three_d);
        let rich =
            RichMediaAnnotation::video(Rect::new(10.0, 200.0, 80.0, 60.0), "a.mp4", vec![7u8; 8])
                .with_poster(rgba_png())
                .expect("a PNG");
        page.add_annotation(rich);
    }
    writer.finish().expect("builds")
}

fn objects(doc: &PdfDocument) -> Vec<(u32, Object)> {
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(Object::as_integer)
        .unwrap_or(0) as u32;
    (1..size)
        .filter_map(|id| doc.load_object(ObjectRef::new(id, 0)).ok().map(|o| (id, o)))
        .collect()
}

fn image_dicts(all: &[(u32, Object)]) -> HashMap<u32, HashMap<String, Object>> {
    all.iter()
        .filter_map(|(id, o)| match o {
            Object::Stream { dict, .. }
                if dict.get("Subtype").and_then(Object::as_name) == Some("Image") =>
            {
                Some((*id, dict.clone()))
            },
            _ => None,
        })
        .collect()
}

#[test]
fn test_every_poster_with_alpha_carries_a_gray_soft_mask_of_its_own_size() {
    let doc = PdfDocument::from_bytes(document()).expect("parses");
    let images = image_dicts(&objects(&doc));
    let posters: Vec<_> = images
        .iter()
        .filter(|(_, d)| d.get("ColorSpace").and_then(Object::as_name) == Some("DeviceRGB"))
        .collect();
    assert_eq!(posters.len(), 3, "movie, 3D and RichMedia posters: {images:?}");
    for (id, dict) in posters {
        let Some(Object::Reference(mask)) = dict.get("SMask") else {
            panic!("poster object {id} has no /SMask: {dict:?}");
        };
        let mask_dict = images
            .get(&mask.id)
            .unwrap_or_else(|| panic!("/SMask {mask:?} is no image"));
        assert_eq!(mask_dict.get("ColorSpace").and_then(Object::as_name), Some("DeviceGray"));
        assert_eq!(mask_dict.get("Width"), dict.get("Width"));
        assert_eq!(mask_dict.get("Height"), dict.get("Height"));
        // The mask is the alpha, one byte per pixel: 0, 85, 170, 255.
        let loaded = doc.load_object(*mask).expect("mask loads");
        let samples = loaded.decode_stream_data().expect("mask decodes");
        assert_eq!(samples, vec![0, 85, 170, 255]);
    }
}

#[test]
fn test_a_poster_without_alpha_gets_no_soft_mask() {
    // Guard: an opaque poster is not given a mask.
    let mut img = image::RgbImage::new(2, 2);
    for p in img.pixels_mut() {
        *p = image::Rgb([0, 128, 255]);
    }
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode");
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(100.0, 100.0);
        let movie = MovieData::new("clip.mov", vec![1])
            .with_poster(png)
            .expect("PNG");
        page.add_annotation(MovieAnnotation::from_movie_data(
            Rect::new(0.0, 0.0, 50.0, 50.0),
            movie,
        ));
    }
    let doc = PdfDocument::from_bytes(writer.finish().unwrap()).expect("parses");
    let images = image_dicts(&objects(&doc));
    assert!(images.values().all(|d| !d.contains_key("SMask")), "{images:?}");
}
