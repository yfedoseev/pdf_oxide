//! Text under a legacy mixed-width predefined CMap is read one code at a
//! time and advanced by the `/W` width of each code's CID.
//!
//! ISO 32000-1:2008 §9.7.5.2: a predefined CMap's codespace decides how many
//! bytes each code takes — `GBK-EUC-H` is one byte for `00`–`80` and two for
//! a lead byte in `81`–`FE`; §9.7.4.3: `/W` is keyed by CID, and Table 117
//! gives `/DW` the default 1000. `<D5FD 31 32 33>` (正123) was read as the
//! three codes `D5FD 3132 33`, and `/W` was looked up by code rather than
//! CID, so 正 advanced by a proportional 500 and the `1` landed on it — a
//! pdfium fixture reads `亚23` where pdfium and poppler read `正123`.
//!
//! The fixture is built in code: non-embedded SimSun under `GBK-EUC-H`,
//! `/W [814 907 500]` for the proportional Latin CIDs and no `/DW`, showing
//! 正123 at 40 pt from x = 10.
//!
//! The rendering assertions need a Simplified Chinese face on the host.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /Fz 40 Tf 10 30 Td <D5FD313233> Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /Font << /Fz 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SimSun /Encoding /GBK-EUC-H \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SimSun \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> \
         /FontDescriptor 7 0 R /W [7716 7716 500 814 907 500] >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SimSun /Flags 32 /FontBBox [0 -200 1000 900] \
         /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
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

#[test]
fn test_the_text_still_extracts_as_four_characters() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    assert_eq!(doc.extract_text(0).expect("extract").trim(), "正123");
}

#[test]
fn test_each_character_has_its_own_glyph_box() {
    // Four codes, four glyphs: the ideograph a 1000-unit em wide (40 pt),
    // each digit 500 (20 pt), laid end to end from x = 10.
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let xs: Vec<(char, f32, f32)> = chars
        .iter()
        .map(|c| (c.char, c.bbox.x, c.bbox.x + c.bbox.width))
        .collect();
    assert_eq!(xs.len(), 4, "{xs:?}");
    let near = |a: f32, b: f32| (a - b).abs() < 2.0;
    assert!(near(xs[0].1, 10.0) && near(xs[0].2, 50.0), "正 spans 10..50: {xs:?}");
    assert!(near(xs[1].1, 50.0) && near(xs[1].2, 70.0), "1 spans 50..70: {xs:?}");
    assert!(near(xs[3].1, 90.0) && near(xs[3].2, 110.0), "3 spans 90..110: {xs:?}");
}

#[cfg(feature = "rendering")]
/// Painted with the bundled CJK face (`cjk-render-fallback`), so the result
/// does not depend on the fonts a host has installed.
#[test]
#[cfg_attr(not(feature = "cjk-render-fallback"), ignore)]
fn test_the_digits_are_painted_after_the_ideograph() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let png = render_page(&doc, 0, &opts).expect("render").data;
    let img = image::load_from_memory(&png)
        .expect("PNG decodes")
        .to_luma8();
    let dark_cols: Vec<u32> = (0..img.width())
        .filter(|&x| (0..img.height()).any(|y| img.get_pixel(x, y)[0] < 128))
        .collect();
    let &right = dark_cols
        .last()
        .expect("the run is painted (the bundled CJK face)");
    // 正 to x = 50, then three 20-wide digits: the ink of the 3 ends near 108;
    // with every advance at 500 it ended near 88.
    assert!(right >= 96, "the last digit ends where four advances put it: {right}");
    // The 1's stem stands clear of the ideograph: a column just right of 50
    // with ink, and a gap between 正's right edge and the stem.
    let gap = (49..53).any(|x| !dark_cols.contains(&x));
    assert!(gap, "a gap between 正 and 1: {dark_cols:?}");
}
