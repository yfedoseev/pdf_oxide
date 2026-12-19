//! A cross-reference stream is decoded through all of its filters.
//!
//! §7.5.8.2 makes a cross-reference stream an ordinary stream, and §7.4.1 has
//! a stream's `/Filter` array applied in order. The xref parser took the first
//! filter of an array and ignored the rest, so `[/ASCII85Decode /FlateDecode]`
//! decoded the ASCII85 layer only and read deflate bytes as xref entries.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::PdfDocument;
use std::io::Write;

fn ascii85(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(4) {
        let mut block = [0u8; 4];
        block[..chunk.len()].copy_from_slice(chunk);
        let mut n = u32::from_be_bytes(block);
        if chunk.len() == 4 && n == 0 {
            out.push(b'z');
            continue;
        }
        let mut digits = [0u8; 5];
        for d in digits.iter_mut().rev() {
            *d = (n % 85) as u8 + b'!';
            n /= 85;
        }
        out.extend_from_slice(&digits[..chunk.len() + 1]);
    }
    out.extend_from_slice(b"~>");
    out
}

/// A file whose only cross-reference is an xref stream filtered
/// `[/ASCII85Decode /FlateDecode]`.
fn chained() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Chained filters) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref_offset = pdf.len();
    // /W [1 4 2]: type, offset, generation, for objects 0–5 (5 is the stream).
    let mut rows = vec![0u8, 0, 0, 0, 0, 0xFF, 0xFF];
    for off in offsets.iter().copied().chain([xref_offset]) {
        rows.push(1);
        rows.extend_from_slice(&(off as u32).to_be_bytes());
        rows.extend_from_slice(&[0, 0]);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&rows).unwrap();
    let data = ascii85(&enc.finish().unwrap());
    pdf.extend_from_slice(
        format!(
            "5 0 obj\n<< /Type /XRef /Size 6 /W [1 4 2] /Root 1 0 R \
             /Filter [/ASCII85Decode /FlateDecode] /Length {} >>\nstream\n",
            data.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&data);
    pdf.extend_from_slice(
        format!("\nendstream\nendobj\nstartxref\n{xref_offset}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_filter_chained_xref_stream_is_read_without_recovery() {
    let doc = PdfDocument::from_bytes(chained()).unwrap();
    assert!(doc.extract_text(0).unwrap().contains("Chained filters"));
    let rebuilt = doc
        .structured_warnings()
        .into_iter()
        .any(|w| format!("{:?}", w.category).contains("XrefRecovery"));
    assert!(!rebuilt, "the xref stream was not read; the file was reconstructed");
}
