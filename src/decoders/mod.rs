//! Stream decoder implementations for PDF filters.
//!
//! This module provides decoders for various PDF compression and encoding filters:
//! - FlateDecode (zlib/deflate) - most common
//! - ASCIIHexDecode - hexadecimal encoding
//! - ASCII85Decode - base85 encoding
//! - LZWDecode - LZW compression
//! - RunLengthDecode - run-length encoding
//! - DCTDecode - JPEG (image codec: its decoder passes the codestream through)
//! - CCITTFaxDecode - CCITT Fax compression (image codec, pass-through)
//! - JBIG2Decode - JBIG2 compression (image codec, pass-through)
//! - JPXDecode - JPEG 2000 (image codec, pass-through)
//!
//! The image codecs restore samples (§7.4.1, Table 6), which the byte-level
//! `decode_stream*` functions do not produce, so they refuse a chain that
//! names one with `UnsupportedFilter`; the image path decodes them
//! (`PdfDocument::extract_images`).
//!
//! Decoders can be chained together in a filter pipeline.

use crate::error::{Error, Result};
use crate::parser_config::ParserOptions;

mod ascii85;
mod ascii_hex;
mod brotli;
pub(crate) mod ccitt;
mod dct;
mod flate;
mod jbig2;
pub(crate) mod jpx;
mod lzw;
mod predictor;
mod runlength;

pub use ascii85::Ascii85Decoder;
pub use ascii_hex::AsciiHexDecoder;
pub use brotli::BrotliDecoder;
pub use ccitt::CcittFaxDecoder;
pub use dct::DctDecoder;
pub(crate) use flate::decompression_limit;
pub use flate::FlateDecoder;
pub use jbig2::Jbig2Decoder;
pub use lzw::LzwDecoder;
pub use predictor::{decode_predictor, CcittParams, DecodeParams, PngPredictor};
pub use runlength::RunLengthDecoder;

/// Security limits for decompression (decompression bomb protection).
///
/// PDF Spec: ISO 32000-1:2008 does not specify decompression limits, but these
/// are necessary security measures to prevent memory exhaustion attacks.
///
/// Default values:
/// - Max decompression ratio: 100:1 (compressed:decompressed)
/// - Max decompressed size: 100 MB
const DEFAULT_MAX_DECOMPRESSION_RATIO: u32 = 100;
const DEFAULT_MAX_DECOMPRESSED_SIZE: usize = 100 * 1024 * 1024;

/// PDF stream filter types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    /// FlateDecode (deflate/zlib compression)
    FlateDecode,
    /// ASCIIHexDecode (hexadecimal encoding)
    ASCIIHexDecode,
    /// ASCII85Decode (base-85 encoding)
    ASCII85Decode,
    /// LZWDecode (Lempel-Ziv-Welch compression)
    LZWDecode,
    /// RunLengthDecode (run-length encoding)
    RunLengthDecode,
    /// DCTDecode (JPEG compression)
    DCTDecode,
    /// CCITTFaxDecode (CCITT Fax compression)
    CCITTFaxDecode,
    /// JBIG2Decode (JBIG2 compression)
    JBIG2Decode,
    /// JPXDecode (JPEG 2000 compression)
    JPXDecode,
    /// BrotliDecode (Brotli compression, PDF 2.0)
    BrotliDecode,
}

/// Trait for PDF stream decoders.
///
/// Each decoder implements a specific PDF filter algorithm and can decode
/// compressed or encoded stream data.
pub trait StreamDecoder {
    /// Decode the input data.
    ///
    /// # Arguments
    ///
    /// * `input` - The encoded/compressed data
    ///
    /// # Returns
    ///
    /// The decoded data or an error if decoding fails.
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>>;

    /// Get the name of this decoder (e.g., "FlateDecode").
    fn name(&self) -> &str;
}

/// Normalize a PDF filter name, handling spec abbreviations and case variations.
///
/// PDF Spec: ISO 32000-1:2008, Table 6 — Standard filter abbreviations.
fn normalize_filter_name(name: &str) -> Result<&'static str> {
    // Fast path: exact match
    match name {
        "FlateDecode" => return Ok("FlateDecode"),
        "ASCIIHexDecode" => return Ok("ASCIIHexDecode"),
        "ASCII85Decode" => return Ok("ASCII85Decode"),
        "LZWDecode" => return Ok("LZWDecode"),
        "RunLengthDecode" => return Ok("RunLengthDecode"),
        "DCTDecode" => return Ok("DCTDecode"),
        "CCITTFaxDecode" => return Ok("CCITTFaxDecode"),
        "JBIG2Decode" => return Ok("JBIG2Decode"),
        "JPXDecode" => return Ok("JPXDecode"),
        "BrotliDecode" => return Ok("BrotliDecode"),
        _ => {},
    }

    // PDF spec abbreviations (Table 6)
    match name {
        "Fl" => return Ok("FlateDecode"),
        "AHx" => return Ok("ASCIIHexDecode"),
        "A85" => return Ok("ASCII85Decode"),
        "LZW" => return Ok("LZWDecode"),
        "RL" => return Ok("RunLengthDecode"),
        "DCT" => return Ok("DCTDecode"),
        "CCF" => return Ok("CCITTFaxDecode"),
        _ => {},
    }

    // Case-insensitive fallback
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "flatedecode" => Ok("FlateDecode"),
        "asciihexdecode" => Ok("ASCIIHexDecode"),
        "ascii85decode" => Ok("ASCII85Decode"),
        "lzwdecode" => Ok("LZWDecode"),
        "runlengthdecode" => Ok("RunLengthDecode"),
        "dctdecode" => Ok("DCTDecode"),
        "ccittfaxdecode" => Ok("CCITTFaxDecode"),
        "jbig2decode" => Ok("JBIG2Decode"),
        "jpxdecode" => Ok("JPXDecode"),
        "brotlidecode" => Ok("BrotliDecode"),
        _ => Err(Error::UnsupportedFilter(name.to_string())),
    }
}

fn create_decoder(filter_name: &str) -> Result<Box<dyn StreamDecoder>> {
    let canonical = normalize_filter_name(filter_name)?;
    Ok(match canonical {
        "FlateDecode" => Box::new(FlateDecoder::default()),
        "ASCIIHexDecode" => Box::new(AsciiHexDecoder),
        "ASCII85Decode" => Box::new(Ascii85Decoder),
        "LZWDecode" => Box::new(LzwDecoder),
        "RunLengthDecode" => Box::new(RunLengthDecoder),
        "DCTDecode" => Box::new(DctDecoder),
        "CCITTFaxDecode" => Box::new(CcittFaxDecoder),
        "JBIG2Decode" => Box::new(Jbig2Decoder),
        "JPXDecode" => Box::new(jpx::JpxDecoder),
        "BrotliDecode" => Box::new(BrotliDecoder),
        // normalize_filter_name already returns Err for unknown filters
        _ => unreachable!(),
    })
}

/// Refuse an image codec in a chain decoded for its bytes. `DCTDecode`,
/// `JBIG2Decode`, `JPXDecode` and `CCITTFaxDecode` restore sample data (§7.4.1,
/// Table 6), which these functions do not produce: their decoders pass the
/// codestream through for the image path, which decodes it. Returned here, the
/// codestream would be taken for samples.
fn refuse_image_codec<'a>(filters: impl IntoIterator<Item = &'a String>) -> Result<()> {
    for name in filters {
        let canonical = normalize_filter_name(name)?;
        if matches!(canonical, "DCTDecode" | "JBIG2Decode" | "JPXDecode" | "CCITTFaxDecode") {
            return Err(Error::UnsupportedFilter(format!(
                "{canonical} is an image codec: its samples come from the image API \
                 (PdfDocument::extract_images), not from decoding the stream's bytes"
            )));
        }
    }
    Ok(())
}

/// Decode stream data using a filter pipeline.
///
/// PDF streams can have multiple filters applied in sequence. This function
/// applies each filter in order to decode the data.
///
/// # Arguments
///
/// * `data` - The raw stream data
/// * `filters` - List of filter names to apply in order
///
/// # Returns
///
/// The fully decoded data or an error if any filter fails.
///
/// # Examples
///
/// ```rust,no_run
/// use pdf_oxide::decoders::decode_stream;
///
/// let compressed_data = vec![/* compressed bytes */];
/// let filters = vec!["FlateDecode".to_string()];
/// let decoded = decode_stream(&compressed_data, &filters).unwrap();
/// ```
pub fn decode_stream(data: &[u8], filters: &[String]) -> Result<Vec<u8>> {
    decode_stream_with_params(data, filters, None)
}

/// Decode stream data with parser options (includes decompression bomb protection).
///
/// This function extends `decode_stream` by supporting parser options for
/// security limits and strict mode behavior.
///
/// # Arguments
///
/// * `data` - The raw stream data
/// * `filters` - List of filter names to apply in order
/// * `params` - Optional decode parameters (for predictors, etc.)
/// * `options` - Parser options for security limits
///
/// # Returns
///
/// The fully decoded data or an error if any filter fails or security limits are exceeded.
///
/// # Security
///
/// This function includes decompression bomb protection:
/// - Checks decompression ratio before decompressing
/// - Checks output size limit after decompression
/// - Uses limits from `options` or defaults if None
pub fn decode_stream_with_options(
    data: &[u8],
    filters: &[String],
    params: Option<&DecodeParams>,
    options: Option<&ParserOptions>,
) -> Result<Vec<u8>> {
    // Get security limits from options or use defaults
    let max_ratio = options
        .map(|o| o.max_decompression_ratio)
        .unwrap_or(DEFAULT_MAX_DECOMPRESSION_RATIO);
    let max_size = options
        .map(|o| o.max_decompressed_size)
        .unwrap_or(DEFAULT_MAX_DECOMPRESSED_SIZE);

    refuse_image_codec(filters)?;
    let compressed_size = data.len();
    // The chain's own bounds (its length, and what its intermediate layers
    // may expand to) hold first; the caller's limits are then checked on
    // what the chain produced.
    let chain: Vec<(String, Option<DecodeParams>)> =
        filters.iter().map(|f| (f.clone(), None)).collect();
    let mut current = decode_chain_within(data, &chain, &[], flate::decompression_limit())?;
    // SECURITY: Check the decompression ratio of the result
    // PDF Spec: ISO 32000-1:2008 does not specify limits, but this is a
    // critical security measure to prevent decompression bomb attacks.
    if max_ratio > 0 && compressed_size > 0 {
        let ratio = current.len() as u64 / compressed_size.max(1) as u64;
        if ratio > max_ratio as u64 {
            return Err(Error::Decode(format!(
                    "Decompression bomb detected: ratio {}:1 exceeds limit {}:1 (compressed: {} bytes, decompressed: {} bytes)",
                    ratio,
                    max_ratio,
                    compressed_size,
                    current.len()
                )));
        }
    }

    // SECURITY: Check maximum decompressed size
    if max_size > 0 && current.len() > max_size {
        return Err(Error::Decode(format!(
            "Decompression bomb detected: decompressed size {} bytes exceeds limit {} bytes",
            current.len(),
            max_size
        )));
    }

    // Apply predictor if specified
    if let Some(params) = params {
        if params.predictor != 1 {
            current = decode_predictor(&current, params)?;
        }
    }

    Ok(current)
}

/// Decode stream data through a filter pipeline whose filters each carry
/// their own parameters.
///
/// ISO 32000-1:2008 Table 5: `/DecodeParms` holds one parameter dictionary
/// per filter, in the filters' order. A predictor (Table 8) belongs to the
/// Flate or LZW filter it is paired with and is undone right after that
/// filter, before the next one runs.
pub fn decode_stream_chain(
    data: &[u8],
    chain: &[(String, Option<DecodeParams>)],
) -> Result<Vec<u8>> {
    refuse_image_codec(chain.iter().map(|(name, _)| name))?;
    decode_stream_chain_with_early_change(data, chain, &[])
}

/// [`decode_stream_chain`] with each filter's `/EarlyChange` (Table 8):
/// `early_change[i]` belongs to `chain[i]` and is read only by an LZW
/// filter; a filter past the end of the slice takes the default, 1.
pub(crate) fn decode_stream_chain_with_early_change(
    data: &[u8],
    chain: &[(String, Option<DecodeParams>)],
    early_change: &[bool],
) -> Result<Vec<u8>> {
    decode_chain_within(data, chain, early_change, flate::decompression_limit())
}

/// The most filters one stream's `/Filter` may chain. ISO 32000-1:2008 §7.4
/// sets no length; real streams name one or two (an ASCII armour before
/// `FlateDecode`), and a fixed cap of 16, as other readers use, refuses a
/// crafted chain before any of it runs.
const MAX_FILTER_CHAIN: usize = 16;

/// [`decode_stream_chain_with_early_change`] with the chain's output budget
/// `limit`, in bytes.
fn decode_chain_within(
    data: &[u8],
    chain: &[(String, Option<DecodeParams>)],
    early_change: &[bool],
    limit: u64,
) -> Result<Vec<u8>> {
    // Each filter bounds its own output, the last one's included. The chain
    // also bounds the sum of its intermediate layers, each the input of the
    // next: a stack of filters that each stay under the limit (ISO
    // 32000-1:2008 §7.4 sets no length for a chain) cannot multiply the work
    // or the memory a stream costs. A real chain's intermediate layers are
    // the compressed or encoded forms of its output, so they are small next
    // to it, and the output itself keeps the whole limit. Running out is an
    // error, not a truncated stream.
    if chain.len() > MAX_FILTER_CHAIN {
        return Err(Error::Decode(format!(
            "filter chain of {} filters is longer than the {MAX_FILTER_CHAIN} a stream may name",
            chain.len()
        )));
    }
    let mut produced: u64 = 0;
    // The first filter reads the caller's bytes where they are; only a chain
    // of no filters copies them, as its result.
    let mut current = std::borrow::Cow::Borrowed(data);
    for (i, (filter_name, params)) in chain.iter().enumerate() {
        current = std::borrow::Cow::Owned(if normalize_filter_name(filter_name)? == "LZWDecode" {
            lzw::decode_lzw(&current, early_change.get(i).copied().unwrap_or(true))?
        } else {
            create_decoder(filter_name)?.decode(&current)?
        });
        if let Some(params) = params.as_ref().filter(|p| p.predictor != 1) {
            if matches!(normalize_filter_name(filter_name)?, "FlateDecode" | "LZWDecode") {
                current = std::borrow::Cow::Owned(decode_predictor(&current, params)?);
            }
        }
        if i + 1 == chain.len() {
            break;
        }
        produced = produced.saturating_add(current.len() as u64);
        if produced > limit {
            return Err(Error::Decode(format!(
                "filter chain of {} filters produced {produced} bytes of intermediate layers by \
                 filter {} ({filter_name}), over its decompression budget of {limit} bytes \
                 (PDF_OXIDE_MAX_DECOMPRESS_MB)",
                chain.len(),
                i + 1
            )));
        }
    }
    Ok(current.into_owned())
}

/// Decode stream data using a filter pipeline with optional decode parameters.
///
/// This function extends `decode_stream` by supporting decode parameters
/// (e.g., PNG predictors) that are applied after the main filters.
///
/// # Arguments
///
/// * `data` - The raw stream data
/// * `filters` - List of filter names to apply in order
/// * `params` - Optional decode parameters (for predictors, etc.)
///
/// # Returns
///
/// The fully decoded data or an error if any filter fails.
pub fn decode_stream_with_params(
    data: &[u8],
    filters: &[String],
    params: Option<&DecodeParams>,
) -> Result<Vec<u8>> {
    refuse_image_codec(filters)?;
    let chain: Vec<(String, Option<DecodeParams>)> =
        filters.iter().map(|f| (f.clone(), None)).collect();
    let mut current = decode_chain_within(data, &chain, &[], flate::decompression_limit())?;

    // Apply predictor if specified
    if let Some(params) = params {
        if params.predictor != 1 {
            current = decode_predictor(&current, params)?;
        }
    }

    Ok(current)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deflate(data: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(data).unwrap();
        e.finish().unwrap()
    }

    /// `n` bytes no deflate can shrink (xorshift output has no repeats to
    /// find), so every layer is as large as the one it expands into.
    fn incompressible(n: usize) -> Vec<u8> {
        let mut state: u32 = 0x9E37_79B9;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 24) as u8
            })
            .collect()
    }

    /// `data` deflated `layers` times, and the chain that undoes it.
    fn flate_layers(data: &[u8], layers: usize) -> (Vec<u8>, Vec<(String, Option<DecodeParams>)>) {
        let mut out = data.to_vec();
        for _ in 0..layers {
            out = deflate(&out);
        }
        (
            out,
            (0..layers)
                .map(|_| ("FlateDecode".to_string(), None))
                .collect(),
        )
    }

    /// A chain's intermediate layers share one budget: layers that each stay
    /// under it but together exceed it fail loudly, rather than decode on.
    /// Three layers of 64 KiB have two intermediate layers, 128 KiB in all,
    /// over a 100 KiB budget.
    #[test]
    fn test_a_filter_chain_shares_one_budget_for_its_intermediate_layers() {
        let (data, chain) = flate_layers(&incompressible(65536), 3);
        let err = decode_chain_within(&data, &chain, &[], 100 * 1024)
            .expect_err("two intermediate layers of 64 KiB exceed a 100 KiB budget");
        assert!(format!("{err}").contains("budget"), "the error names the budget: {err}");
        let ok = decode_chain_within(&data, &chain, &[], 1 << 20).expect("well within budget");
        assert_eq!(ok.len(), 65536);
    }

    /// The output of a chain keeps the whole limit, as a single filter's
    /// does: an encoded layer and the output it decodes to may together
    /// exceed the limit. Two layers of 64 KiB, one intermediate, decode under
    /// a 100 KiB budget.
    #[test]
    fn test_a_chain_output_keeps_the_whole_limit_beside_its_encoded_layer() {
        let (data, chain) = flate_layers(&incompressible(65536), 2);
        let out = decode_chain_within(&data, &chain, &[], 100 * 1024)
            .expect("one 64 KiB intermediate layer");
        assert_eq!(out.len(), 65536);
    }

    /// The public decode functions run the same chain: its length cap holds
    /// for each of them.
    #[test]
    fn test_every_public_decode_function_refuses_an_over_long_chain() {
        let filters: Vec<String> = (0..=MAX_FILTER_CHAIN)
            .map(|_| "FlateDecode".to_string())
            .collect();
        let data = deflate(b"x");
        for (what, r) in [
            ("decode_stream", decode_stream(&data, &filters)),
            ("decode_stream_with_params", decode_stream_with_params(&data, &filters, None)),
            (
                "decode_stream_with_options",
                decode_stream_with_options(&data, &filters, None, None),
            ),
        ] {
            let err = r.expect_err(what);
            assert!(format!("{err}").contains("longer than"), "{what}: {err}");
        }
    }

    /// A chain of more filters than the cap is refused before any is run;
    /// one at the cap decodes. Hex-encoding a byte 17 times and naming
    /// `ASCIIHexDecode` 17 times gives a chain every filter of which is valid.
    #[test]
    fn test_a_filter_chain_longer_than_the_cap_is_refused() {
        let hex = |d: &[u8]| -> Vec<u8> {
            let mut out: Vec<u8> = d
                .iter()
                .flat_map(|b| format!("{b:02X}").into_bytes())
                .collect();
            out.push(b'>');
            out
        };
        let mut data = b"x".to_vec();
        for _ in 0..17 {
            data = hex(&data);
        }
        let chain = |n: usize| -> Vec<(String, Option<DecodeParams>)> {
            (0..n)
                .map(|_| ("ASCIIHexDecode".to_string(), None))
                .collect()
        };
        let err = decode_chain_within(&data, &chain(17), &[], 1 << 30)
            .expect_err("17 filters exceed the cap of 16");
        assert!(format!("{err}").contains("filters"), "the error names the chain length: {err}");
        let mut sixteen = b"x".to_vec();
        for _ in 0..16 {
            sixteen = hex(&sixteen);
        }
        assert_eq!(decode_chain_within(&sixteen, &chain(16), &[], 1 << 30).unwrap(), b"x");
    }

    /// A single filter keeps its own limit as before: the chain budget only
    /// adds a bound on the whole.
    #[test]
    fn test_one_filter_within_the_budget_decodes_as_before() {
        let data = vec![b'x'; 50_000];
        let chain = vec![("FlateDecode".to_string(), None)];
        let out = decode_chain_within(&deflate(&data), &chain, &[], 1 << 20).unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn test_decode_stream_no_filters() {
        let data = b"Hello, World!";
        let result = decode_stream(data, &[]).unwrap();
        assert_eq!(result, data);
    }

    #[test]
    fn test_decode_stream_unsupported_filter() {
        let data = b"test";
        let filters = vec!["UnsupportedFilter".to_string()];
        let result = decode_stream(data, &filters);
        assert!(result.is_err());
        match result {
            Err(crate::error::Error::UnsupportedFilter(name)) => {
                assert_eq!(name, "UnsupportedFilter");
            },
            _ => panic!("Expected UnsupportedFilter error"),
        }
    }

    #[test]
    fn test_decode_stream_pipeline() {
        // Test with ASCIIHexDecode
        let data = b"48656C6C6F"; // "Hello" in hex
        let filters = vec!["ASCIIHexDecode".to_string()];
        let result = decode_stream(data, &filters).unwrap();
        assert_eq!(result, b"Hello");
    }

    #[test]
    fn test_normalize_filter_abbreviations() {
        assert_eq!(normalize_filter_name("A85").unwrap(), "ASCII85Decode");
        assert_eq!(normalize_filter_name("AHx").unwrap(), "ASCIIHexDecode");
        assert_eq!(normalize_filter_name("LZW").unwrap(), "LZWDecode");
        assert_eq!(normalize_filter_name("Fl").unwrap(), "FlateDecode");
        assert_eq!(normalize_filter_name("RL").unwrap(), "RunLengthDecode");
        assert_eq!(normalize_filter_name("CCF").unwrap(), "CCITTFaxDecode");
        assert_eq!(normalize_filter_name("DCT").unwrap(), "DCTDecode");
    }

    #[test]
    fn test_normalize_filter_case_insensitive() {
        assert_eq!(normalize_filter_name("Flatedecode").unwrap(), "FlateDecode");
        assert_eq!(normalize_filter_name("FLATEDECODE").unwrap(), "FlateDecode");
        assert_eq!(normalize_filter_name("flatedecode").unwrap(), "FlateDecode");
        assert_eq!(normalize_filter_name("ascii85decode").unwrap(), "ASCII85Decode");
        assert_eq!(normalize_filter_name("ASCIIHEXDECODE").unwrap(), "ASCIIHexDecode");
    }

    #[test]
    fn test_normalize_filter_unknown() {
        let result = normalize_filter_name("BogusFilter");
        assert!(result.is_err());
        match result {
            Err(crate::error::Error::UnsupportedFilter(name)) => {
                assert_eq!(name, "BogusFilter");
            },
            _ => panic!("Expected UnsupportedFilter error"),
        }
    }

    #[test]
    fn test_decode_stream_with_abbreviation() {
        let data = b"48656C6C6F"; // "Hello" in hex
        let filters = vec!["AHx".to_string()];
        let result = decode_stream(data, &filters).unwrap();
        assert_eq!(result, b"Hello");
    }
}
