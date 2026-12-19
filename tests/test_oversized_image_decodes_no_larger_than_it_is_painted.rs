//! A decoder that is told how large an image will be painted does not decode
//! samples that cannot reach the page.
//!
//! ISO 32000-1:2008 §8.9.5.2 (`docs/spec/pdf.md`:8475) fixes what a painted
//! image can carry:
//!
//! > ... shall be mapped to a region of the page by temporarily altering the
//! > CTM ... regardless of the number of samples in the image.
//!
//! "Regardless of the number of samples" is the whole point: a 20000x20000
//! image painted into a 100x100 pt box on a 72 dpi raster can contribute at
//! most 100x100 pixels, and the other 399,990,000 samples are decoded, stored
//! and then discarded by the resampler.
//!
//! An earlier report added the bound and plumbed a `target` footprint into
//! `extract_image_from_xobject_at`, but only the JPEG 2000 path can act on it
//! — a JPX codestream stores successive resolution levels, so the decoder can
//! stop early. Every other format ignores the hint. That makes the memory
//! guarantee narrower than it reads: no document in the corpus reaches it
//! today, but a hostile or careless file can.
//!
//! **This file is the L1 half**: it asserts the decoded sample count, which is
//! deterministic, rather than peak RSS, which is not.

use pdf_oxide::extractors::images::extract_image_from_xobject_at;
use pdf_oxide::object::Object;
use std::collections::HashMap;

/// A baseline JPEG of `w` x `h`, mid-grey with a coarse pattern so the encoder
/// cannot collapse it to nothing.
fn jpeg_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut img = image::RgbImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels_mut() {
        let v = if ((x / 64) + (y / 64)) % 2 == 0 {
            60u8
        } else {
            200
        };
        *p = image::Rgb([v, v / 2, 255 - v]);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut out, image::ImageFormat::Jpeg)
        .expect("JPEG encodes");
    out.into_inner()
}

/// An image XObject whose stream is `jpeg`, declared at `w` x `h`.
fn jpeg_xobject(jpeg: Vec<u8>, w: u32, h: u32) -> Object {
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("Type".into(), Object::Name("XObject".into()));
    dict.insert("Subtype".into(), Object::Name("Image".into()));
    dict.insert("Width".into(), Object::Integer(i64::from(w)));
    dict.insert("Height".into(), Object::Integer(i64::from(h)));
    dict.insert("BitsPerComponent".into(), Object::Integer(8));
    dict.insert("ColorSpace".into(), Object::Name("DeviceRGB".into()));
    dict.insert("Filter".into(), Object::Name("DCTDecode".into()));
    dict.insert("Length".into(), Object::Integer(jpeg.len() as i64));
    Object::Stream {
        dict,
        data: jpeg.into(),
    }
}

/// Decode `w` x `h` with the given painted footprint, and report the sample
/// dimensions that came back.
fn decoded_dims(w: u32, h: u32, target: Option<(u32, u32)>) -> (u32, u32) {
    let xobj = jpeg_xobject(jpeg_bytes(w, h), w, h);
    let img =
        extract_image_from_xobject_at(None, &xobj, None, None, target).expect("the image decodes");
    let dyn_img = img.to_dynamic_image().expect("the samples form an image");
    (
        image::GenericImageView::dimensions(&dyn_img).0,
        image::GenericImageView::dimensions(&dyn_img).1,
    )
}

// ---------------------------------------------------------------------------
// The premise. If a full-size decode ever stops returning full size, every
// assertion below is measuring the wrong thing.
// ---------------------------------------------------------------------------

#[test]
fn test_image_with_no_footprint_hint_decodes_at_full_size() {
    assert_eq!(
        decoded_dims(1024, 768, None),
        (1024, 768),
        "with no hint the decoder must not guess a smaller size"
    );
}

#[test]
fn test_image_painted_at_its_own_size_is_not_reduced() {
    assert_eq!(
        decoded_dims(512, 512, Some((512, 512))),
        (512, 512),
        "a footprint equal to the image is not a reason to drop detail"
    );
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_large_jpeg_painted_small_decodes_at_a_reduced_scale() {
    let (w, h) = decoded_dims(1024, 1024, Some((64, 64)));
    assert!(
        w < 1024 && h < 1024,
        "a 1024x1024 JPEG painted into 64x64 device pixels decoded at {w}x{h}; \
         every sample past the footprint is decoded and then discarded"
    );
    // The footprint is the floor, not the target: the decoder scales by
    // halves, so the result must still cover what is painted.
    assert!(
        w >= 64 && h >= 64,
        "the reduced decode must still cover the painted footprint, got {w}x{h}"
    );
}

// ---------------------------------------------------------------------------
// Negative cases: a reduction that loses the picture is not a fix.
// ---------------------------------------------------------------------------

#[test]
fn test_reduced_decode_keeps_the_image_content() {
    // The fixture is a coarse 64-pixel checker in three channels. A decode
    // that returned a blank, single-colour or wrongly-ordered buffer would
    // satisfy the size assertion above and still be useless, so assert the
    // picture survived: both checker tones, and a red channel that is not
    // equal to the blue one.
    let xobj = jpeg_xobject(jpeg_bytes(1024, 1024), 1024, 1024);
    let img = extract_image_from_xobject_at(None, &xobj, None, None, Some((128, 128)))
        .expect("the image decodes");
    let rgb = img
        .to_dynamic_image()
        .expect("the samples form an image")
        .to_rgb8();
    let dark = rgb.pixels().filter(|p| p[0] < 110).count();
    let light = rgb.pixels().filter(|p| p[0] > 150).count();
    assert!(
        dark > 0 && light > 0,
        "the checker's two tones must both survive the reduced decode \
         ({dark} dark, {light} light)"
    );
    let channel_separated = rgb.pixels().filter(|p| p[0].abs_diff(p[2]) > 30).count();
    assert!(
        channel_separated * 2 > rgb.pixels().len(),
        "the reduced decode must keep the channels distinct, not average them \
         to grey ({channel_separated} of {} separated)",
        rgb.pixels().len()
    );
}

#[test]
fn test_tiny_image_is_never_enlarged() {
    // A footprint larger than the image must not upscale it: that would add
    // no detail and multiply the memory the bound exists to limit.
    assert_eq!(
        decoded_dims(32, 32, Some((2048, 2048))),
        (32, 32),
        "a small image painted large stays small"
    );
}
