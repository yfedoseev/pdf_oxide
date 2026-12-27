//! FlateDecode compression (ISO 32000-1:2008 §7.4.4) of the many streams of
//! one file.

use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;

/// Compresses one stream after another with the same encoder. An encoder's
/// tables take longer to set up than a short content stream takes to compress,
/// so a writer keeps one for the whole file.
pub(crate) struct StreamCompressor {
    encoder: ZlibEncoder<Vec<u8>>,
}

impl StreamCompressor {
    pub(crate) fn new() -> Self {
        crate::work::add(crate::work::Work::CompressorSetups, 1);
        Self {
            encoder: ZlibEncoder::new(Vec::new(), Compression::default()),
        }
    }

    /// `data` as a FlateDecode stream of its own: the bytes a new encoder
    /// gives.
    pub(crate) fn compress(&mut self, data: &[u8]) -> std::io::Result<Vec<u8>> {
        self.encoder.write_all(data)?;
        self.encoder.reset(Vec::new())
    }
}

#[cfg(test)]
#[path = "_tests/stream_compressor__tests.rs"]
mod tests;
