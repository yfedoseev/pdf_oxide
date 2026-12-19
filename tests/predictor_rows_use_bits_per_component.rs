//! The PNG and TIFF predictors work in units of the pixel and component size
//! that `/Colors` and `/BitsPerComponent` give.
//!
//! ISO 32000-1:2008 §7.4.4.4: a PNG predictor predicts each byte from the
//! corresponding byte of the previous pixel, ceil(Colors × BitsPerComponent / 8)
//! bytes back; TIFF Predictor 2 predicts each colour component from the same
//! component of the previous pixel, "taking into account the number of bits
//! per component". The decoder used `/Colors` as the byte distance and added
//! whole bytes, which is right only at 8 bits per component.
//!
//! The predicted stream here is the page's content stream: the decoded bytes
//! are the operators, so a mis-decoded row shows up as missing text.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::PdfDocument;
use std::io::Write;

const CONTENT: &[u8] = b"BT /F1 24 Tf 72 700 Td (Predicted rows) Tj ET";

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    enc.finish().unwrap()
}

/// CONTENT padded with spaces to whole rows of `row` bytes.
fn rows_of(row: usize) -> Vec<u8> {
    let mut raw = CONTENT.to_vec();
    while !raw.len().is_multiple_of(row) {
        raw.push(b' ');
    }
    raw
}

/// PNG Sub (filter type 1) on every row, `bpp` bytes per pixel.
fn png_sub(raw: &[u8], row: usize, bpp: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for line in raw.chunks(row) {
        out.push(1);
        for i in 0..line.len() {
            let left = if i >= bpp { line[i - bpp] } else { 0 };
            out.push(line[i].wrapping_sub(left));
        }
    }
    out
}

/// TIFF Predictor 2 on 16-bit big-endian components, `colors` per pixel.
fn tiff_16(raw: &[u8], row: usize, colors: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for line in raw.chunks(row) {
        let samples: Vec<u16> = line
            .chunks(2)
            .map(|p| u16::from_be_bytes([p[0], p[1]]))
            .collect();
        for k in 0..samples.len() {
            let left = if k >= colors { samples[k - colors] } else { 0 };
            out.extend_from_slice(&samples[k].wrapping_sub(left).to_be_bytes());
        }
    }
    out
}

fn page(data: &[u8], parms: &str) -> Vec<u8> {
    let mut stream = format!(
        "<< /Filter /FlateDecode /DecodeParms << {parms} >> /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    stream.extend_from_slice(data);
    stream.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>"
            .to_vec(),
        stream,
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_png_sub_with_16_bit_components_steps_back_a_whole_pixel() {
    // Colors 3 × 16 bits: 6 bytes per pixel; Columns 4: 24 bytes per row.
    let raw = rows_of(24);
    let pdf = page(
        &zlib(&png_sub(&raw, 24, 6)),
        "/Predictor 11 /Colors 3 /BitsPerComponent 16 /Columns 4",
    );
    let got = text(pdf);
    assert!(got.contains("Predicted rows"), "{got:?}");
}

#[test]
fn test_png_sub_with_4_bit_components_steps_back_two_bytes() {
    // Colors 3 × 4 bits: 12 bits, so 2 bytes per pixel; Columns 16: 24 bytes.
    let raw = rows_of(24);
    let pdf = page(
        &zlib(&png_sub(&raw, 24, 2)),
        "/Predictor 11 /Colors 3 /BitsPerComponent 4 /Columns 16",
    );
    let got = text(pdf);
    assert!(got.contains("Predicted rows"), "{got:?}");
}

#[test]
fn test_png_sub_at_8_bits_is_unchanged() {
    // The control: Colors 3 × 8 bits, 3 bytes per pixel.
    let raw = rows_of(24);
    let pdf = page(
        &zlib(&png_sub(&raw, 24, 3)),
        "/Predictor 11 /Colors 3 /BitsPerComponent 8 /Columns 8",
    );
    let got = text(pdf);
    assert!(got.contains("Predicted rows"), "{got:?}");
}

#[test]
fn test_tiff_predictor_adds_16_bit_components_with_carry() {
    // Colors 3 × 16 bits, Columns 4: 24 bytes per row.
    let raw = rows_of(24);
    let pdf = page(
        &zlib(&tiff_16(&raw, 24, 3)),
        "/Predictor 2 /Colors 3 /BitsPerComponent 16 /Columns 4",
    );
    let got = text(pdf);
    assert!(got.contains("Predicted rows"), "{got:?}");
}

/// TIFF Predictor 2 on 4-bit components, `colors` per pixel.
fn tiff_4(raw: &[u8], row: usize, colors: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for line in raw.chunks(row) {
        let nibbles: Vec<u8> = line.iter().flat_map(|b| [b >> 4, b & 0x0F]).collect();
        let diffs: Vec<u8> = (0..nibbles.len())
            .map(|k| {
                let left = if k >= colors { nibbles[k - colors] } else { 0 };
                nibbles[k].wrapping_sub(left) & 0x0F
            })
            .collect();
        out.extend(diffs.chunks(2).map(|p| (p[0] << 4) | p[1]));
    }
    out
}

#[test]
fn test_tiff_predictor_adds_4_bit_components() {
    // Colors 1 × 4 bits, Columns 48: 24 bytes per row.
    let raw = rows_of(24);
    let pdf = page(
        &zlib(&tiff_4(&raw, 24, 1)),
        "/Predictor 2 /Colors 1 /BitsPerComponent 4 /Columns 48",
    );
    let got = text(pdf);
    assert!(got.contains("Predicted rows"), "{got:?}");
}
