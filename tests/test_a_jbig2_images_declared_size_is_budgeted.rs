//! A JBIG2 image's declared size cannot size an unbounded buffer.
//!
//! The JBIG2 decode reserved its sample buffer from the image dictionary's
//! `/Width` × `/Height`, multiplied in `u32` — an overflow in a debug build and
//! a wrapped size in a release one — and the stencil path padded its packed
//! mask to the same declared size, whatever the bitstream held. A dictionary
//! declaring 300,000 × 300,000 over a valid 8 × 8 bitstream asked for tens of
//! gigabytes, and the allocation aborted the process.
//!
//! Both buffers now ask the crate's image-sample budget first, and so does the
//! region the bitstream's own page-information segment declares. This test
//! drives the extraction path, which overflowed before the fix; the renderer's
//! stencil path does not reach its buffer with this fixture. The bitstream is
//! a page-information segment and one MMR-coded immediate generic region, as
//! in the `/Decode` tests beside this one.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;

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

/// A 100 × 100 page drawing one JBIG2 XObject whose dictionary declares
/// `width` × `height`.
fn page(width: u32, height: u32) -> Vec<u8> {
    page_of(width, height, &jbig2_8x8(4))
}

/// As [`page`], with the bitstream given.
fn page_of(width: u32, height: u32, bitstream: &[u8]) -> Vec<u8> {
    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q".to_vec();
    let dict = format!(
        "/Type /XObject /Subtype /Image /Width {width} /Height {height} \
         /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /JBIG2Decode"
    );
    build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
           /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        stream_obj(&dict, bitstream),
    ])
}

/// Far past any real image and any machine: 9 × 10^10 samples.
const HUGE: u32 = 300_000;

#[test]
fn test_extracting_an_image_declared_far_larger_than_its_bitstream_does_not_abort() {
    let doc = PdfDocument::from_bytes(page(HUGE, HUGE)).expect("fixture parses");
    for img in doc.extract_images(0).unwrap_or_default() {
        assert!(img.to_dynamic_image().is_err(), "a 9e10-sample image must not decode");
    }
}

/// **The control.** The same bitstream under its own size still decodes.
#[test]
fn test_the_same_bitstream_at_its_own_size_decodes() {
    let doc = PdfDocument::from_bytes(page(8, 8)).expect("fixture parses");
    let images = doc.extract_images(0).expect("page extracts");
    assert_eq!(images.len(), 1);
    let img = images[0]
        .to_dynamic_image()
        .expect("the 8 x 8 image decodes");
    assert_eq!((img.width(), img.height()), (8, 8));
}

/// A page of 2048 x 2048 pixels showing a halftone of `cells` x `cells` cells
/// that all lie in its corner, each drawing the same pattern of 255 x 255 pixels
/// (ITU-T T.88 §7.4.4, §7.4.5). The pattern dictionary comes after the halftone;
/// segments are decoded by their numbers.
fn jbig2_halftone(cells: u32) -> Vec<u8> {
    let side = be32(2_048);
    let page = [&side[..], &side, &[0; 11]].concat();
    // MMR, the size of a pattern, one pattern; each row is as the one above it.
    let patterns = [&[1, 255, 255, 0, 0, 0, 0][..], &[0xFF; 32]].concat();
    let region = [&side[..], &side, &[0; 9]].concat();
    // MMR; the grid's size, then its place and vector.
    let grid = [&[1][..], &be32(cells), &be32(cells), &[0; 12]].concat();
    let halftone = [region, grid].concat();
    segments(&[
        (0, 48, &[], page),
        (2, 22, &[1], halftone),
        (1, 16, &[], patterns),
    ])
}

/// Segments of page 1: the number, the type, the segments referred to, the data.
fn segments(all: &[(u32, u8, &[u8], Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (number, kind, refers_to, data) in all {
        out.extend_from_slice(&be32(*number));
        out.push(*kind);
        out.push((refers_to.len() as u8) << 5);
        out.extend_from_slice(refers_to);
        out.push(1);
        out.extend_from_slice(&be32(data.len() as u32));
        out.extend_from_slice(data);
    }
    out
}

/// Each part is within its limit, and together they are the work of thousands of
/// pages from some hundred bytes.
#[test]
fn test_a_halftone_that_draws_a_large_pattern_millions_of_times_is_not_decoded() {
    for (cells, decodes) in [(16, true), (2_048, false)] {
        let pdf = page_of(2_048, 2_048, &jbig2_halftone(cells));
        let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
        let images = doc.extract_images(0).expect("page extracts");
        let decoded = images.iter().any(|image| image.to_dynamic_image().is_ok());
        assert_eq!(decoded, decodes, "{cells} x {cells} cells");
    }
}

/// A strip chart has few pixels and many rows, all coded as the one above them.
#[test]
fn test_a_long_narrow_fax_coded_strip_is_decoded() {
    let (width, height) = (64, 60_000);
    let size = [be32(width), be32(height)].concat();
    let page = [&size[..], &[0; 11]].concat();
    let region = [&size[..], &[0; 9], &[1], &[0xFF; 60_000 / 8]].concat();
    let bitstream = segments(&[(0, 48, &[], page), (1, 38, &[], region)]);
    let doc = PdfDocument::from_bytes(page_of(width, height, &bitstream)).expect("fixture parses");
    let images = doc.extract_images(0).expect("page extracts");
    let image = images[0].to_dynamic_image().expect("the strip decodes");
    assert_eq!((image.width(), image.height()), (width, height));
}

/// Some seventy bytes that state a page of 117 million pixels, at once or by the
/// end of its last stripe, for an image of 64: each size fits the budget of one
/// image. The image is reported as left out, and one whose page is only rounded
/// up is decoded.
#[test]
fn test_a_page_far_larger_than_the_image_it_is_the_data_of_is_not_decoded() {
    let read = |width: u32, height: u32, last_row: Option<u32>| {
        let page = [&be32(width)[..], &be32(height), &[0; 9], &[0x80, 0]].concat();
        let region = [&be32(8)[..], &be32(8), &[0; 9], &[1], &mmr_8x8(4)].concat();
        let mut all: Vec<(u32, u8, &[u8], Vec<u8>)> =
            vec![(0, 48, &[], page), (1, 38, &[], region)];
        all.extend(last_row.map(|row| (2, 50, &[][..], be32(row).to_vec())));
        let pdf = page_of(8, 8, &segments(&all));
        let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
        let images = doc.extract_images(0).expect("page extracts").len();
        let warnings = doc.structured_warnings().into_iter();
        (images, warnings.map(|warning| warning.message).collect::<Vec<_>>())
    };
    let left_out = "image at 5 0 R was not extracted: Stream decoding error: JBIG2 page of \
                    65544x1792 pixels is far larger than its 64-pixel image";
    assert_eq!(read(16, 8, None), (1, vec![]));
    assert_eq!(read(16, u32::MAX, Some(7)), (1, vec![]));
    assert_eq!(read(65_544, 1_792, None), (0, vec![left_out.to_string()]));
    assert_eq!(read(65_544, u32::MAX, Some(1_791)), (0, vec![left_out.to_string()]));
}
