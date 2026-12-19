//! A non-embedded CIDFont takes a substitute for the script its character
//! collection names, whatever the font is called.
//!
//! ISO 32000-1:2008 §9.7.4.2: a Type 2 CIDFont that is not embedded selects
//! glyphs "by translating characters from the encoding specified by the
//! predefined CMap to one of the encodings in the TrueType font's cmap
//! table", and Table 118 ties each predefined CMap to a character
//! collection; the CIDFont's `/CIDSystemInfo` `/Ordering` names the same
//! collection. The substitute was chosen from the font's *name* against a
//! short list, so an Adobe-GB1 font called `STKaiti` fell to a Latin serif
//! face and painted notdef boxes where pdfium and poppler paint the
//! characters.
//!
//! The fixture is built in code: a Type 0 font with a made-up name, no font
//! program, `/GBK-EUC-H` and `Adobe-GB1`, showing 华 (GBK `BB AA`).
//!
//! The test needs a Simplified Chinese face on the host; it is skipped when
//! fontconfig has none.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn page(base_font: &str) -> Vec<u8> {
    let content = "BT /Fz 72 Tf 14 20 Td <BBAA> Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
         /Resources << /Font << /Fz 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /{base_font} /Encoding /GBK-EUC-H \
             /DescendantFonts [6 0 R] >>"
        ),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{base_font} \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> \
             /FontDescriptor 7 0 R /DW 1000 >>"
        ),
        format!(
            "<< /Type /FontDescriptor /FontName /{base_font} /Flags 32 \
             /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
             /CapHeight 700 /StemV 80 >>"
        ),
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{obj}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn render(base_font: &str) -> image::GrayImage {
    let doc = PdfDocument::from_bytes(page(base_font)).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_luma8()
}

/// Whether a Simplified Chinese face paints: the render of a font whose
/// name is on the substitution list reaches one.
fn host_has_a_chinese_face() -> bool {
    let img = render("SimSun");
    img.pixels().filter(|p| p[0] < 128).count() > 0
}

/// The horizontal extent of the ink, in pixels.
fn ink_width(img: &image::GrayImage) -> u32 {
    let xs: Vec<u32> = img
        .enumerate_pixels()
        .filter(|(_, _, p)| p[0] < 128)
        .map(|(x, _, _)| x)
        .collect();
    match (xs.iter().min(), xs.iter().max()) {
        (Some(a), Some(b)) => b - a + 1,
        _ => 0,
    }
}

/// Painted with the bundled CJK face (`cjk-render-fallback`), so the result
/// does not depend on the fonts a host has installed.
#[test]
#[cfg_attr(not(feature = "cjk-render-fallback"), ignore)]
fn test_an_adobe_gb1_font_with_an_unlisted_name_paints_the_character() {
    assert!(host_has_a_chinese_face(), "a listed name paints with the bundled CJK face");
    let listed = render("SimSun");
    let unlisted = render("XyzzyKai");
    // 华 is a full-width character: at 72 pt its ink spans most of the em.
    // A Latin face's notdef box is about half an em wide, and a face with
    // no glyph at all paints nothing.
    let (a, b) = (ink_width(&listed), ink_width(&unlisted));
    assert!(a >= 55, "the listed name reaches a Chinese face: ink {a} px wide");
    assert!(
        b >= 55,
        "so does the unlisted one, by its character collection: ink {b} px wide"
    );
}
