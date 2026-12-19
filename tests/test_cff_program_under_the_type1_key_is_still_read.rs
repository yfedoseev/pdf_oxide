//! A bare CFF program is read whichever `/FontFile*` key the descriptor
//! stores it under.
//!
//! ISO 32000-1:2008 Table 126 gives `/FontFile` to a Type 1 program and
//! `/FontFile3` to a CFF one, but a producer that files its CFF under
//! `/FontFile` has still embedded a CFF: the stream begins with the CFF
//! header (major version 1, TN #5176 §6), which no Type 1 program does. The
//! loaders wrapped a bare CFF in an OpenType container only for `/FontFile3`;
//! under `/FontFile` the bytes were kept as a Type 1 program nothing could
//! open, and the page fell to a substitute face whose glyphs overran the
//! `/W` advances the page was set with.
//!
//! The fixture takes the `CFF ` table out of the repo's own
//! `StandardSymbolsPS.otf` and embeds it twice: under `/FontFile3` (the
//! conforming shape, the control) and under `/FontFile`. The two pages must
//! render identically, and unlike a page with no program at all.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

const OTF: &[u8] = include_bytes!("fixtures/fonts/StandardSymbolsPS.otf");

/// The bare `CFF ` table of the OTF.
fn bare_cff() -> &'static [u8] {
    let n = u16::from_be_bytes([OTF[4], OTF[5]]) as usize;
    for i in 0..n {
        let rec = &OTF[12 + 16 * i..12 + 16 * (i + 1)];
        if &rec[0..4] == b"CFF " {
            let off = u32::from_be_bytes([rec[8], rec[9], rec[10], rec[11]]) as usize;
            let len = u32::from_be_bytes([rec[12], rec[13], rec[14], rec[15]]) as usize;
            return &OTF[off..off + len];
        }
    }
    panic!("the fixture OTF has a CFF table");
}

enum Key {
    /// `/FontFile3 /Subtype /CIDFontType0C`: Table 126's key for a CFF.
    FontFile3,
    /// `/FontFile`: Table 126's key for a Type 1 program, holding a CFF.
    FontFile,
    /// No program at all.
    None,
}

fn page(key: Key) -> Vec<u8> {
    let content = b"BT /F1 36 Tf 20 40 Td <0001000200030004> Tj ET\n";
    let cff = bare_cff();
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = [0usize; 9];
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
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /StandardSymbolsPS \
         /Encoding /Identity-H /DescendantFonts [6 0 R] >>",
        None,
    );
    obj(
        &mut pdf,
        6,
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /StandardSymbolsPS \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 >>",
        None,
    );
    let program = match key {
        Key::FontFile3 => "/FontFile3 8 0 R",
        Key::FontFile => "/FontFile 8 0 R",
        Key::None => "",
    };
    obj(
        &mut pdf,
        7,
        &format!(
            "<< /Type /FontDescriptor /FontName /StandardSymbolsPS /Flags 4 \
             /FontBBox [-200 -300 1200 1000] /ItalicAngle 0 /Ascent 900 /Descent -200 \
             /CapHeight 700 /StemV 80 {program} >>"
        ),
        None,
    );
    let stream_dict = match key {
        Key::FontFile3 => "/Subtype /CIDFontType0C",
        _ => "",
    };
    obj(&mut pdf, 8, stream_dict, Some(cff));
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 9\n0000000000 65535 f \n");
    for id in 1..=8 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn render(key: Key) -> Vec<u8> {
    let doc = PdfDocument::from_bytes(page(key)).expect("fixture parses");
    render_page(&doc, 0, &RenderOptions::default())
        .expect("renders")
        .data
}

#[test]
fn test_premise_the_program_changes_the_picture() {
    assert!(bare_cff().starts_with(&[1, 0]), "the table is a CFF (major version 1)");
    let with = render(Key::FontFile3);
    let without = render(Key::None);
    assert!(with != without, "the embedded CFF is what gets drawn under /FontFile3");
}

#[test]
fn test_a_cff_under_the_type1_key_renders_as_under_its_own_key() {
    let under_type1_key = render(Key::FontFile);
    let control = render(Key::FontFile3);
    assert!(under_type1_key == control, "the bytes say CFF, and the CFF is drawn");
}
