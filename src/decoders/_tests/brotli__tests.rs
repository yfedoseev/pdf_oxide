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

/// RFC 7932 has windows of 2^10 to 2^24 bytes.
#[test]
fn test_brotli_reads_every_standard_window() {
    let original = b"the same words, the same words, the same words".repeat(50);
    for window in 10..=24 {
        let mut compressed = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut compressed, 4096, 6, window);
            std::io::Write::write_all(&mut writer, &original).unwrap();
        }
        assert_eq!(BrotliDecoder.decode(&compressed).unwrap(), original, "window {window}");
    }
}

/// The large-window extension is not Brotli of RFC 7932: its window is memory
/// that the decompression limit does not count.
#[test]
fn test_brotli_refuses_a_window_outside_the_standard() {
    let original = b"the same words, the same words, the same words".repeat(50);
    let params = brotli::enc::BrotliEncoderParams {
        large_window: true,
        lgwin: 28,
        ..Default::default()
    };
    let mut compressed = Vec::new();
    brotli::BrotliCompress(&mut original.as_slice(), &mut compressed, &params).unwrap();
    assert!(BrotliDecoder.decode(&compressed).is_err());
}
