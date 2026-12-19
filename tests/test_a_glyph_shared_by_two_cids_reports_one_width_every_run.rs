//! A glyph shared by two CIDs reports the same width on every run.
//!
//! `extract_embedded_fonts_with_unicode_maps_and_widths` keys each font's
//! widths by glyph. It built that map by walking the CID-keyed `/W` widths in
//! hash order and inserting each at its glyph, so when a `/CIDToGIDMap` sends
//! two CIDs to one glyph with different widths, the width reported for that
//! glyph was whichever CID the walk met last — a different one on each run.
//! ISO 32000-1:2008 §9.7.4.3: the map is from CIDs to glyph indices and need
//! not be one-to-one.
//!
//! The fixture is one Type0 font embedding a real TrueType program, whose
//! `/CIDToGIDMap` sends CIDs 1 and 2 to glyph 36 at widths 500 and 700.

use pdf_oxide::PdfDocument;

const PROGRAM: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn shared_glyph() -> Vec<u8> {
    // CID 0 -> 0, CIDs 1 and 2 -> 36, CID 3 -> 37 (two bytes per CID).
    let cid_to_gid: &[u8] = &[0, 0, 0, 36, 0, 36, 0, 37];
    let content: &[u8] = b"BT /F1 12 Tf 40 100 Td <000100020003> Tj ET\n";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let last = 9usize;
    let mut off = vec![0usize; last + 1];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+DejaVuSans /Encoding /Identity-H \
         /DescendantFonts [6 0 R] >>",
        None,
    );
    obj(
        &mut pdf,
        6,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+DejaVuSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 600 /W [1 [500 700 600]] /CIDToGIDMap 9 0 R /FontDescriptor 7 0 R >>",
        None,
    );
    obj(
        &mut pdf,
        7,
        "<< /Type /FontDescriptor /FontName /ABCDEF+DejaVuSans /Flags 32 \
         /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
         /CapHeight 700 /StemV 80 /FontFile2 8 0 R >>",
        None,
    );
    obj(&mut pdf, 8, "", Some(PROGRAM));
    obj(&mut pdf, 9, "", Some(cid_to_gid));
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

fn width_of_the_shared_glyph() -> Option<u16> {
    let doc = PdfDocument::from_bytes(shared_glyph()).expect("open");
    let fonts = doc
        .extract_embedded_fonts_with_unicode_maps_and_widths()
        .expect("fonts");
    assert_eq!(fonts.len(), 1, "one embedded font");
    fonts[0].3.get(&36).copied()
}

#[test]
fn test_a_glyph_shared_by_two_cids_reports_one_width_every_run() {
    let first = width_of_the_shared_glyph();
    assert!(first.is_some(), "the shared glyph has a width");
    for run in 1..24 {
        assert_eq!(width_of_the_shared_glyph(), first, "run {run} reported another width");
    }
}
