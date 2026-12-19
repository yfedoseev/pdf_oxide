//! A Type0 font's embedded `/Encoding` CMap stream maps character codes to
//! CIDs before `/CIDToGIDMap` and `/W` are consulted.
//!
//! ISO 32000-1:2008 §9.7.5: the CMap "defines the mapping from character
//! codes to a character selector (CID)"; §9.7.4.2: `/CIDToGIDMap` maps CIDs
//! to glyph indices, and Table 117's `/W` is indexed by CID. A reader that
//! keeps no code → CID mapping for an embedded CMap stream indexes both with
//! the raw code, and draws whichever glyph happens to sit at that index: on
//! one file `THANN` came out as `ˆ x □ □`.
//!
//! The fixture makes the two readings paint different things: the CMap sends
//! code 0x41 to CID 7, `/CIDToGIDMap` sends CID 7 to `A` and CID 0x41 to a
//! full stop, and `/W` gives CID 7 the width of `A` while `/DW` is far wider.
//! A control document says the same thing in Identity-H — code 0x0007 — and
//! the two must render identically.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");
/// DejaVu Sans glyph indices.
const GID_A: u16 = 36;
const GID_PERIOD: u16 = 17;

enum Coding {
    /// `/Encoding` is an embedded CMap stream: code 0x41 → CID 7 by
    /// `cidrange`, code 0x42 → CID 7 by `cidchar`.
    EmbeddedCMap,
    /// `/Encoding /Identity-H`: the code is the CID.
    IdentityH,
}

/// A page showing `text` (raw two-byte codes) at 40 pt.
fn page(coding: Coding, text: &[u8]) -> Vec<u8> {
    let cmap: &[u8] = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
        /CMapName /Custom-H def /CMapType 1 def\n\
        1 begincodespacerange <0000> <ffff> endcodespacerange\n\
        1 begincidrange <0041> <0041> 7 endcidrange\n\
        1 begincidchar <0042> 7 endcidchar\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    // CIDToGIDMap: CID 7 → A, CID 0x41 and 0x42 → full stop, the rest → 0.
    let mut c2g = vec![0u8; 512];
    for (cid, gid) in [(7usize, GID_A), (0x41, GID_PERIOD), (0x42, GID_PERIOD)] {
        c2g[2 * cid..2 * cid + 2].copy_from_slice(&gid.to_be_bytes());
    }
    let mut hex = String::new();
    for b in text {
        hex.push_str(&format!("{b:02x}"));
    }
    let content = format!("BT /F1 40 Tf 20 40 Td <{hex}> Tj ET\n");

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
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content.as_bytes()));
    let encoding = match coding {
        Coding::EmbeddedCMap => "9 0 R",
        Coding::IdentityH => "/Identity-H",
    };
    obj(
        &mut pdf,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /DejaVuSans /Encoding {encoding} \
             /DescendantFonts [6 0 R] >>"
        ),
        None,
    );
    // A is 1401/2048 em = 684; /DW 1000 is what a code-keyed lookup would get.
    obj(
        &mut pdf,
        6,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /DejaVuSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 /W [7 [684]] /CIDToGIDMap 8 0 R >>",
        None,
    );
    obj(
        &mut pdf,
        7,
        "<< /Type /FontDescriptor /FontName /DejaVuSans /Flags 4 \
         /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
         /CapHeight 700 /StemV 80 /FontFile2 10 0 R >>",
        None,
    );
    obj(&mut pdf, 8, "", Some(&c2g));
    obj(&mut pdf, 9, "/CMapName /Custom-H /Type /CMap", Some(cmap));
    off.push(pdf.len());
    pdf.extend_from_slice(
        format!("10 0 obj\n<< /Length {} /Length1 {} >>\nstream\n", FONT.len(), FONT.len())
            .as_bytes(),
    );
    pdf.extend_from_slice(FONT);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
    for id in 1..=10 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn render(coding: Coding, text: &[u8]) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(page(coding, text)).expect("fixture parses");
    render_page(&doc, 0, &RenderOptions::default())
        .expect("renders")
        .data
}

/// Dark pixels in the rendered page.
fn ink(png: &[u8]) -> usize {
    image::load_from_memory(png)
        .expect("PNG decodes")
        .to_luma8()
        .pixels()
        .filter(|p| p[0] < 128)
        .count()
}

#[test]
fn test_a_cidrange_code_paints_the_glyph_of_its_cid() {
    let via_cmap = render(Coding::EmbeddedCMap, &[0x00, 0x41]);
    let control = render(Coding::IdentityH, &[0x00, 0x07]);
    let period = render(Coding::IdentityH, &[0x00, 0x41]);
    assert!(
        ink(&period) * 4 < ink(&control),
        "the control glyphs differ: a full stop is small"
    );
    assert!(via_cmap == control, "code 0x41 paints CID 7's glyph, an A");
}

#[test]
fn test_a_cidchar_code_paints_the_glyph_of_its_cid() {
    let via_cmap = render(Coding::EmbeddedCMap, &[0x00, 0x42]);
    let control = render(Coding::IdentityH, &[0x00, 0x07]);
    assert!(via_cmap == control, "code 0x42 paints CID 7's glyph, an A");
}

#[test]
fn test_the_advance_is_the_cids_width() {
    // Two As: the second sits at W[7] = 684/1000 em, not at /DW.
    let via_cmap = render(Coding::EmbeddedCMap, &[0x00, 0x41, 0x00, 0x41]);
    let control = render(Coding::IdentityH, &[0x00, 0x07, 0x00, 0x07]);
    assert!(via_cmap == control, "the second A is advanced by CID 7's width");
}
