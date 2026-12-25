//! A CFF font converted from Type 1 keeps the `dotsection` operator before the
//! dot of its `i`. Adobe TN #5177 says to treat it as no operation; the glyph
//! was not drawn, and pages lost every `i`.
#![cfg(feature = "rendering")]

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A CFF INDEX with offsets of one byte.
fn index(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0, items.len() as u8];
    if !items.is_empty() {
        out.extend([1, 1]);
    }
    let mut offset = 1;
    for item in items {
        offset += item.len() as u8;
        out.push(offset);
    }
    out.extend(items.concat());
    out
}

/// A CFF program of `.notdef` and `i`, whose charstring is `glyph`.
fn program(glyph: Vec<u8>) -> Vec<u8> {
    // The top DICT gives the offsets of the charset and the charstrings.
    let head = |charset: u8, glyphs: u8| {
        let top = vec![28, 0, charset, 15, 28, 0, glyphs, 17];
        let mut out = vec![1, 0, 4, 1];
        for items in [&[b"F".to_vec()][..], &[top], &[], &[]] {
            out.extend(index(items));
        }
        out
    };
    let charset = head(0, 0).len() as u8;
    // `i` is string 74 of the standard ones.
    let mut out = head(charset, charset + 3);
    out.extend([0, 0, 74]);
    out.extend(index(&[vec![14], glyph]));
    out
}

/// The dark pixels of the lower and of the upper half of a page showing `i`.
fn dark_halves(program: &[u8]) -> (usize, usize) {
    let widths = "1000 ".repeat(256);
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /Font << /F 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"BT /F 100 Tf (i) Tj ET")),
        (
            5,
            0,
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Dotted /FirstChar 0 /LastChar 255 \
                 /Widths [{widths}] /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
            )
            .into_bytes(),
        ),
        (
            6,
            0,
            b"<< /Type /FontDescriptor /FontName /Dotted /Flags 32 /FontBBox [0 0 1000 1000] \
              /ItalicAngle 0 /Ascent 1000 /Descent 0 /CapHeight 700 /StemV 80 \
              /FontFile3 7 0 R >>"
                .to_vec(),
        ),
        (7, 0, stream_body("/Subtype /Type1C", program)),
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    assert_eq!((page.width, page.height), (100, 100));
    let dark = |rows: std::ops::Range<usize>| {
        let (pixels, _) = page.data[rows.start * 400..rows.end * 400].as_chunks::<4>();
        pixels.iter().filter(|p| p[0] == 0).count()
    };
    (dark(50..100), dark(0..50))
}

#[test]
fn test_an_i_with_a_dotsection_shows_its_stem_and_its_dot() {
    let number = |n: i16| [vec![28], n.to_be_bytes().to_vec()].concat();
    // A box of `w` by `h` from (`dx`, `dy`) past the last point: `rmoveto`,
    // then `hlineto`.
    let square = |dx, dy, w: i16, h| {
        let lines = [number(w), number(h), number(-w), vec![6]].concat();
        [number(dx), number(dy), vec![21], lines].concat()
    };
    // The stem ends at its upper left corner, (400, 400).
    let (stem, dot) = (square(400, 0, 200, 400), square(0, 200, 200, 200));
    let with = |mark: &[u8]| program([&stem, mark, &dot, &[14]].concat());
    assert_eq!(dark_halves(&with(&[])), (800, 400));
    assert_eq!(dark_halves(&with(&[12, 0])), (800, 400));
}
