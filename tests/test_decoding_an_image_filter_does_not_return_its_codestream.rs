//! Decoding a stream whose last filter is an image codec does not return the
//! codestream as if it were samples.
//!
//! ISO 32000-1:2008 §7.4.1, Table 6: `DCTDecode`, `JBIG2Decode`, `JPXDecode`
//! and `CCITTFaxDecode` restore sample data. The public `decode_stream*`
//! functions passed those four through and returned `Ok` with the still
//! encoded bytes, which a caller took for samples. They now return
//! `Error::UnsupportedFilter`, pointing to the image API, which decodes them.

use pdf_oxide::decoders::decode_stream;
use pdf_oxide::error::Error;

#[test]
fn test_decoding_an_image_filter_does_not_return_its_codestream() {
    for filter in ["DCTDecode", "JBIG2Decode", "JPXDecode", "CCITTFaxDecode"] {
        let got = decode_stream(&[0xFF, 0xD8, 0xFF, 0xD9], &[filter.to_string()]);
        assert!(matches!(got, Err(Error::UnsupportedFilter(_))), "{filter} returned {got:?}");
    }
}

#[test]
fn test_a_stream_without_an_image_filter_still_decodes() {
    // Only an image codec is refused; a stream without one decodes as before.
    let got = decode_stream(b"68656c6c6f>", &["ASCIIHexDecode".to_string()]).unwrap();
    assert_eq!(got, b"hello");
}

#[test]
fn test_a_chain_that_ends_in_an_image_filter_is_refused_whole() {
    // A general filter ahead of the codec does not make the bytes samples.
    let chain = ["ASCIIHexDecode".to_string(), "DCTDecode".to_string()];
    let got = decode_stream(b"ffd8ffd9>", &chain);
    assert!(matches!(got, Err(Error::UnsupportedFilter(_))), "{got:?}");
}
