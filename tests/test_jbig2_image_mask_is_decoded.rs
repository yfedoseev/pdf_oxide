//! An image mask compressed with JBIG2 is decoded before it is painted.
//!
//! ISO 32000-1 §7.4.1, Table 6: JBIG2Decode restores the original samples,
//! and §8.9.6.2 paints an image mask where its sample is 0 (default
//! /Decode). The `/ImageMask true` path decoded only CCITT; a JBIG2 stencil
//! was sampled as its still-compressed bitstream, so the paint fell where
//! the segment bytes happened to have zero bits.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// Minimal MSB-first bit writer, so the MMR codes below read as codes.
struct Bits {
    out: Vec<u8>,
    n: u32,
}

impl Bits {
    fn new() -> Self {
        Bits {
            out: Vec::new(),
            n: 0,
        }
    }

    fn push(&mut self, code: &str) {
        for c in code.chars() {
            if self.n.is_multiple_of(8) {
                self.out.push(0);
            }
            if c == '1' {
                let last = self.out.len() - 1;
                self.out[last] |= 0x80 >> (self.n % 8);
            }
            self.n += 1;
        }
    }
}

// ITU-T T.4 codes. Horizontal mode is reference-line independent: it names two
// run lengths starting at a0, which is why every row here can be written the
// same way whatever the row above it was.
const H: &str = "001";
const WHITE_0: &str = "00110101";
const WHITE_8: &str = "10011";
const BLACK_0: &str = "0000110111";
const BLACK_8: &str = "000101";

/// T.6 (MMR) data for an 8x8 bilevel image: `black_rows` all-black rows at the
/// top, the rest all white.
fn mmr_8x8(black_rows: usize) -> Vec<u8> {
    let mut b = Bits::new();
    for row in 0..8 {
        b.push(H);
        if row < black_rows {
            b.push(WHITE_0);
            b.push(BLACK_8);
        } else {
            b.push(WHITE_8);
            b.push(BLACK_0);
        }
    }
    b.out
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// An embedded-organisation JBIG2 bitstream: a page-information segment and
/// one immediate generic region coded with MMR.
fn jbig2_8x8(black_rows: usize) -> Vec<u8> {
    let mut page_data = Vec::new();
    page_data.extend_from_slice(&be32(8)); // page width
    page_data.extend_from_slice(&be32(8)); // page height
    page_data.extend_from_slice(&be32(0)); // x resolution
    page_data.extend_from_slice(&be32(0)); // y resolution
    page_data.push(0); // page segment flags
    page_data.extend_from_slice(&[0, 0]); // striping information

    let mmr = mmr_8x8(black_rows);
    let mut region = Vec::new();
    region.extend_from_slice(&be32(8)); // region width
    region.extend_from_slice(&be32(8)); // region height
    region.extend_from_slice(&be32(0)); // region x
    region.extend_from_slice(&be32(0)); // region y
    region.push(0); // external combination operator OR
    region.push(0x01); // generic region flags: MMR = 1
    region.extend_from_slice(&mmr);

    let mut out = Vec::new();
    // segment header: number, flags (type in the low 6 bits), referred-to
    // count/retain byte, one-byte page association, data length.
    for (number, seg_type, data) in [(0u32, 48u8, page_data), (1u32, 38u8, region)] {
        out.extend_from_slice(&be32(number));
        out.push(seg_type);
        out.push(0x00);
        out.push(0x01);
        out.extend_from_slice(&be32(data.len() as u32));
        out.extend_from_slice(&data);
    }
    out
}

fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

fn stream_obj(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut v = format!("<< {} /Length {} >>\nstream\n", dict, data.len()).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\nendstream");
    v
}

fn obj(s: &str) -> Vec<u8> {
    s.as_bytes().to_vec()
}

/// A 100x100 page painting black through an 8x8 JBIG2 image mask whose top
/// four rows are black (sample 0, painted).
fn page() -> Vec<u8> {
    build_pdf(&[
        obj("<< /Type /Catalog /Pages 2 0 R >>"),
        obj("<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        obj("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
               /Resources << /XObject << /M 5 0 R >> >> >>"),
        stream_obj("", b"0 g q 100 0 0 100 0 0 cm /M Do Q"),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ImageMask true \
             /Filter /JBIG2Decode",
            &jbig2_8x8(4),
        ),
    ])
}

#[test]
fn test_jbig2_image_mask_paints_its_black_rows() {
    let doc = PdfDocument::from_bytes(page()).expect("parses");
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).expect("renders");
    let (w, h) = (img.width as usize, img.height as usize);
    let ink = |y0: usize, y1: usize| {
        let mut dark = 0usize;
        for y in y0..y1 {
            for x in 0..w {
                if img.data[(y * w + x) * 4] < 128 {
                    dark += 1;
                }
            }
        }
        dark as f64 / ((y1 - y0) * w) as f64
    };
    // Image row 0 is the top of the page.
    let top = ink(0, h * 2 / 5);
    let bottom = ink(h - h * 2 / 5, h);
    assert!(top > 0.95, "black rows paint: {top}");
    assert!(bottom < 0.05, "white rows leave the page: {bottom}");
}
