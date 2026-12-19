//! Regression test: JBIG2-compressed scanner PDFs must render non-blank.
//!
//! Scanned documents using JBIG2Decode produced blank pages
//! because the pass-through decoder returned compressed bytes as "raw" pixels.
//!
//! This used to open a scanned book from an absolute path outside the
//! repository and return quietly when it was missing, so it never ran anywhere
//! but one machine. The scan is now built here: an embedded-organisation
//! JBIG2 bitstream — page-information segment plus one MMR-coded immediate
//! generic region — drawn as a 1-bit `/DeviceGray` image, the shape Table 12's
//! own JBIG2 example uses and the one a scanner PDF carries.
//!
//! The image's top half is black and its bottom half white, and **both halves
//! are asserted**. "Non-blank" alone would not catch the original defect on a
//! synthetic this small: read as raw 1-bit samples, the JBIG2 segment headers
//! are mostly zero bytes, which in `/DeviceGray` are black pixels, so the broken
//! path renders plenty of ink — just not where the image puts it. A white
//! bottom half is what the compressed bytes cannot produce by accident.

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

/// A 100x100 page filled by one JBIG2-coded 1-bit `/DeviceGray` image whose
/// top four rows are black and bottom four white — a scanner page in
/// miniature.
fn scanned_page() -> Vec<u8> {
    build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", b"q 100 0 0 100 0 0 cm /Im Do Q"),
        stream_obj(
            "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
             /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode",
            &jbig2_8x8(4),
        ),
    ])
}

/// Non-white pixel counts for the whole page and for its top and bottom 40%
/// bands, from a raw premultiplied-RGBA render — the only reliable way to
/// check for blank (PNG bytes cannot be scanned for blank detection).
///
/// The bands stop short of the halfway line because the 8x8 source is scaled
/// up with interpolation, so a band reaching the middle would straddle the
/// black/white boundary and pin a resampling detail rather than the decode.
fn ink(pdf: &[u8]) -> (usize, usize, usize) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("synthetic PDF parses");
    let opts = RenderOptions::with_dpi(72).as_raw();
    let rendered = render_page(&doc, 0, &opts).expect("render page 0");
    let (w, h) = (rendered.width as usize, rendered.height as usize);
    assert_eq!(rendered.data.len(), w * h * 4, "raw render is RGBA8888");
    let band = (h * 2) / 5;
    let (mut all, mut top, mut bot) = (0, 0, 0);
    for (i, px) in rendered.data.chunks(4).enumerate() {
        // White background is (255, 255, 255, 255) in premultiplied RGBA.
        if px[0] != 255 || px[1] != 255 || px[2] != 255 {
            all += 1;
            let y = i / w;
            if y < band {
                top += 1;
            } else if y >= h - band {
                bot += 1;
            }
        }
    }
    (all, top, bot)
}

#[test]
fn jbig2_scanner_pdf_renders_non_blank() {
    let (all, _, _) = ink(&scanned_page());
    assert!(
        all > 100,
        "Expected non-blank JBIG2 render, got {all} non-white pixels (page is blank)"
    );
}

#[test]
fn jbig2_scanner_pdf_renders_the_decoded_bitmap_not_the_compressed_bytes() {
    let (_, top, bot) = ink(&scanned_page());
    // 100x100 at 72 dpi: each band is 40 rows of 100 pixels.
    assert!(
        top > 3_600,
        "the black top half of the JBIG2 image rendered only {top} of 4000 band \
         pixels as ink; the bitstream was not decoded"
    );
    assert!(
        bot < 200,
        "the white bottom half of the JBIG2 image rendered {bot} band pixels as \
         ink; compressed bytes read as raw 1-bit samples put ink where the \
         decoded bitmap has none"
    );
}
