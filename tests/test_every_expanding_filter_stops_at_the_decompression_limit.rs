//! Every filter that can expand its input stops at the decompression limit.
//!
//! `FlateDecode` stops at 256 MiB (overridable with
//! `PDF_OXIDE_MAX_DECOMPRESS_MB`) while it decodes, and reports the stream as a
//! likely bomb. The other filters whose output can outgrow their input had no
//! such bound: `LZWDecode` (both the `weezl` path and the fallback decoder),
//! `BrotliDecode` and `RunLengthDecode` decoded to the end, so a stream of a few
//! hundred kilobytes could ask for gigabytes. A size check written for this,
//! `decode_stream_with_options`, ran only after the whole stream was decoded,
//! and nothing called it.
//!
//! Each of those filters now stops at the same limit as it decodes. Each
//! fixture here is 300 MB of zeros, just past the 256 MiB default, encoded with
//! the filter it tests.

use pdf_oxide::decoders::decode_stream;

const OVER_THE_LIMIT: usize = 300 * 1024 * 1024;

fn decoded(data: &[u8], filter: &str) -> pdf_oxide::Result<Vec<u8>> {
    decode_stream(data, &[filter.to_string()])
}

fn assert_refused(result: pdf_oxide::Result<Vec<u8>>, filter: &str) {
    match result {
        Ok(out) => panic!("{filter} decoded {} bytes past the limit", out.len()),
        Err(e) => assert!(e.to_string().contains("limit"), "{filter}: {e}"),
    }
}

#[test]
fn test_brotli_stops_at_the_limit() {
    let mut compressed = Vec::new();
    {
        let mut w = brotli::CompressorWriter::new(&mut compressed, 1 << 16, 1, 22);
        let chunk = vec![0u8; 1 << 20];
        for _ in 0..OVER_THE_LIMIT >> 20 {
            std::io::Write::write_all(&mut w, &chunk).unwrap();
        }
    }
    assert_refused(decoded(&compressed, "BrotliDecode"), "BrotliDecode");
}

#[test]
fn test_lzw_stops_at_the_limit() {
    let zeros = vec![0u8; OVER_THE_LIMIT];
    let compressed = weezl::encode::Encoder::new(weezl::BitOrder::Msb, 8)
        .encode(&zeros)
        .unwrap();
    drop(zeros);
    assert_refused(decoded(&compressed, "LZWDecode"), "LZWDecode");
}

#[test]
fn test_run_length_stops_at_the_limit() {
    // 257 - 129 = 128 copies of the next byte per two-byte run (§7.4.5).
    let runs = OVER_THE_LIMIT / 128;
    let mut compressed = Vec::with_capacity(runs * 2 + 1);
    for _ in 0..runs {
        compressed.extend([129u8, 0]);
    }
    compressed.push(128); // EOD
    assert_refused(decoded(&compressed, "RunLengthDecode"), "RunLengthDecode");
}

/// **The control.** A stream well under the limit decodes whole through each.
#[test]
fn test_streams_under_the_limit_decode_whole() {
    let original = vec![7u8; 1 << 20];

    let mut brotli_data = Vec::new();
    {
        let mut w = brotli::CompressorWriter::new(&mut brotli_data, 4096, 5, 22);
        std::io::Write::write_all(&mut w, &original).unwrap();
    }
    assert_eq!(decoded(&brotli_data, "BrotliDecode").unwrap(), original);

    let lzw = weezl::encode::Encoder::new(weezl::BitOrder::Msb, 8)
        .encode(&original)
        .unwrap();
    assert_eq!(decoded(&lzw, "LZWDecode").unwrap(), original);

    let mut rle = Vec::new();
    for _ in 0..(1 << 20) / 128 {
        rle.extend([129u8, 7]);
    }
    rle.push(128);
    assert_eq!(decoded(&rle, "RunLengthDecode").unwrap(), original);
}

/// A RunLength stream of `bytes` zeros: repeat runs of 128 (`129, 0`).
fn runlength_zeros(bytes: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes / 64 + 1);
    for _ in 0..bytes / 128 {
        out.extend_from_slice(&[129, 0]);
    }
    out.push(128);
    out
}

#[test]
fn test_a_page_whose_content_expands_past_the_limit_is_read_within_it() {
    // The same bound holds when the stream is a page's content, opened and
    // read through the document rather than handed to the decoder.
    let content = runlength_zeros(OVER_THE_LIMIT);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut object = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    object(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    object(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    object(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    let mut stream =
        format!("<< /Length {} /Filter /RunLengthDecode >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    object(&mut pdf, &stream);
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            offsets.len() + 1
        )
        .as_bytes(),
    );
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf).expect("open");
    // Reading the page either fails naming the limit or reads it without the
    // stream's expansion; it never decodes the whole 300 MB.
    match doc.extract_text(0) {
        Err(e) => assert!(e.to_string().contains("limit"), "{e}"),
        Ok(text) => assert!(text.trim().is_empty(), "zeros are no text: {text:?}"),
    }
    match doc.get_page_content_data(0) {
        Err(e) => assert!(e.to_string().contains("limit"), "{e}"),
        Ok(bytes) => assert!(
            bytes.len() as u64 <= 256 * 1024 * 1024,
            "the page's content was decoded past the limit: {} bytes",
            bytes.len()
        ),
    }
}
