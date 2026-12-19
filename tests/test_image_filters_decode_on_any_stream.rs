//! The image filters restore their samples on any stream, not only on images.
//!
//! ISO 32000-1:2008 §7.4.1 and Table 6: `/DCTDecode`, `/CCITTFaxDecode`,
//! `/JPXDecode` and `/JBIG2Decode` are filters like any other, and a reader
//! "shall" decode a stream through the filters it names. The stream decoder
//! passed those four through untouched so that the image path could decode
//! them with the image's own dictionary, which left every other stream that
//! names them undecoded: its consumer got the compressed bytes as the data.
//! An image keeps the pass-through; the image path decodes it.

use pdf_oxide::object::Object;
use std::collections::HashMap;

fn stream(entries: Vec<(&str, Object)>, data: Vec<u8>) -> Object {
    let dict: HashMap<String, Object> = entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    Object::Stream {
        dict,
        data: data.into(),
    }
}

/// An 8 × 8 JPEG of one grey level.
fn grey_jpeg(level: u8) -> Vec<u8> {
    let img = image::GrayImage::from_pixel(8, 8, image::Luma([level]));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 100)
        .encode_image(&img)
        .expect("encode");
    out
}

#[test]
fn test_dct_stream_that_is_not_an_image_decodes_to_samples() {
    let s = stream(vec![("Filter", Object::Name("DCTDecode".to_string()))], grey_jpeg(200));
    let samples = s.decode_stream_data().unwrap();
    assert_eq!(samples.len(), 64, "one byte per sample of the 8 × 8 grey JPEG");
    assert!(samples.iter().all(|v| v.abs_diff(200) <= 2), "{samples:?}");
}

#[test]
fn test_ccitt_stream_that_is_not_an_image_decodes_to_rows() {
    // Group 4 (/K -1), two all-white rows of 8: each row is the vertical
    // code V0 against the white reference line, "1" — two bits, 0xC0.
    let params = Object::Dictionary(
        [
            ("K".to_string(), Object::Integer(-1)),
            ("Columns".to_string(), Object::Integer(8)),
            ("Rows".to_string(), Object::Integer(2)),
        ]
        .into_iter()
        .collect(),
    );
    let s = stream(
        vec![
            ("Filter", Object::Name("CCITTFaxDecode".to_string())),
            ("DecodeParms", params),
        ],
        vec![0xC0],
    );
    // Table 11: with /BlackIs1 false a 1 bit is white.
    assert_eq!(s.decode_stream_data().unwrap(), vec![0xFF, 0xFF]);
}

#[test]
fn test_an_image_stream_still_passes_the_codestream_to_the_image_path() {
    let jpeg = grey_jpeg(200);
    let s = stream(
        vec![
            ("Filter", Object::Name("DCTDecode".to_string())),
            ("Subtype", Object::Name("Image".to_string())),
            ("Width", Object::Integer(8)),
            ("Height", Object::Integer(8)),
        ],
        jpeg.clone(),
    );
    assert_eq!(s.decode_stream_data().unwrap(), jpeg);
}
