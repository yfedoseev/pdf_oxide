//! BrotliDecode filter.
//!
//! Not a standard filter of ISO 32000-1:2008 (Table 6) or of ISO 32000-2:2020
//! as published; it is a later extension to PDF 2.0, supported here for
//! documents that use it.

use crate::error::{Error, Result};
use std::io::Read;

use super::StreamDecoder;

/// Decoder for BrotliDecode filter (PDF 2.0).
pub struct BrotliDecoder;

impl StreamDecoder for BrotliDecoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        // Stopped at the decompression limit while decoding, as FlateDecode
        // is: a few kilobytes of Brotli can ask for gigabytes.
        let limit = super::flate::decompression_limit();
        let mut output = Vec::new();
        let mut reader = brotli::Decompressor::new(input, 4096).take(limit.saturating_add(1));
        reader
            .read_to_end(&mut output)
            .map_err(|e| Error::Decode(format!("BrotliDecode: {}", e)))?;
        if output.len() as u64 > limit {
            return Err(super::flate::limit_reached("BrotliDecode", limit));
        }
        Ok(output)
    }

    fn name(&self) -> &str {
        "BrotliDecode"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_brotli_roundtrip() {
        let original = b"Hello, PDF 2.0 BrotliDecode filter! This is a test.";

        // Compress with brotli
        let mut compressed = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 6, 22);
            std::io::Write::write_all(&mut writer, original).unwrap();
        }

        // Decompress with our decoder
        let decoder = BrotliDecoder;
        let decoded = decoder.decode(&compressed).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_brotli_empty_input() {
        // Brotli-compressed empty data
        let mut compressed = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 6, 22);
            std::io::Write::write_all(&mut writer, b"").unwrap();
        }
        let decoder = BrotliDecoder;
        let decoded = decoder.decode(&compressed).unwrap();
        assert!(decoded.is_empty());
    }
}
