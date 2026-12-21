use super::{image_dictionary_flags, parse_filter_chain, PdfFilter};
use crate::object::Object;
use std::collections::HashMap;

fn dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
    entries
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

fn name(n: &str) -> Object {
    Object::Name(n.to_string())
}

#[test]
fn test_only_the_four_image_codecs_are_codecs() {
    for f in [
        PdfFilter::DCTDecode,
        PdfFilter::JPXDecode,
        PdfFilter::JBIG2Decode,
        PdfFilter::CCITTFaxDecode,
    ] {
        assert!(f.is_image_codec(), "{f:?}");
    }
    for f in [
        PdfFilter::FlateDecode,
        PdfFilter::LZWDecode,
        PdfFilter::ASCII85Decode,
        PdfFilter::ASCIIHexDecode,
        PdfFilter::RunLengthDecode,
        PdfFilter::Crypt,
        PdfFilter::Other("X".into()),
    ] {
        assert!(!f.is_image_codec(), "{f:?}");
    }
}

#[test]
fn test_a_leading_crypt_filter_is_left_out_of_the_chain() {
    let d = dict(&[(
        "Filter",
        Object::Array(vec![name("Crypt"), name("FlateDecode"), name("DCTDecode")]),
    )]);
    assert_eq!(parse_filter_chain(&d, None), vec![PdfFilter::FlateDecode, PdfFilter::DCTDecode]);
    let single = dict(&[("Filter", name("DCTDecode"))]);
    assert_eq!(parse_filter_chain(&single, None), vec![PdfFilter::DCTDecode]);
    assert!(parse_filter_chain(&dict(&[]), None).is_empty());
}

#[test]
fn test_decode_and_mask_entries_are_read_from_the_dictionary() {
    let d = dict(&[
        ("Decode", Object::Array(vec![Object::Integer(1), Object::Real(0.0)])),
        ("SMask", Object::Reference(crate::object::ObjectRef::new(9, 0))),
        ("ImageMask", Object::Boolean(true)),
    ]);
    let (decode, has_smask, has_mask, image_mask) = image_dictionary_flags(&d, None);
    assert_eq!(decode, Some(vec![1.0, 0.0]));
    assert!(has_smask && !has_mask && image_mask);

    let null_smask = dict(&[("SMask", Object::Null), ("Mask", Object::Array(vec![]))]);
    let (decode, has_smask, has_mask, image_mask) = image_dictionary_flags(&null_smask, None);
    assert_eq!(decode, None);
    assert!(!has_smask && has_mask && !image_mask);
}
