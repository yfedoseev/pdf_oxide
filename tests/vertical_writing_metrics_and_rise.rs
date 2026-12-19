//! Vertical writing: advances come from `/W2` by CID, rise moves along y, and
//! a glyph's box is placed by its position vector.
//!
//! ISO 32000-1:2008:
//! - §9.7.4.3: `/W2` and `/DW2` give each CID's vertical displacement `w1y`
//!   and position vector `v`; they are keyed by CID, which an embedded CMap
//!   maps from the code. The vertical metrics were looked up by the code.
//! - §9.3.7: "Text rise shall apply to the vertical coordinate in text space,
//!   regardless of the writing mode." The renderer moved vertical text
//!   sideways by the rise.
//! - §9.7.4.3, Figure 40: in vertical writing the glyph origin is the current
//!   point minus `v`, so a glyph is centred on the vertical line it is set on.
//!   Character boxes were placed at the current point itself.

use pdf_oxide::PdfDocument;

/// A page in a vertical Type0 font whose embedded Encoding CMap (WMode 1)
/// maps codes `<01>` and `<02>` to CIDs 843 and 845, with `w2` as the
/// descendant's `/W2`; `content` is the page's content stream.
fn page(w2: &str, content: &str) -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> def\n\
        /CMapName /Test-V def\n/CMapType 1 def\n/WMode 1 def\n\
        1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
        2 begincidchar\n<01> 843\n<02> 845\nendcidchar\n\
        endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SerifCJK-Regular /Encoding 8 0 R \
         /DescendantFonts [6 0 R] >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SerifCJK-Regular \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
             /FontDescriptor 7 0 R /DW 1000 {w2} >>"
        ),
        "<< /Type /FontDescriptor /FontName /SerifCJK-Regular /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!(
            "<< /Type /CMap /CMapName /Test-V /WMode 1 \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 0 >> \
             /Length {} >>\nstream\n{cmap}\nendstream",
            cmap.len()
        ),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn chars(pdf: Vec<u8>) -> Vec<pdf_oxide::layout::TextChar> {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap()
}

#[test]
fn test_vertical_advance_comes_from_w2_by_cid() {
    // CID 843 advances 2000/1000 em downward; code 0x01 has no W2 entry of
    // its own, and the default is 1000.
    let c = chars(page("/W2 [843 [-2000 500 880]]", "BT /F0 12 Tf 200 300 Td <0102> Tj ET"));
    assert_eq!(c.len(), 2, "{c:?}");
    let step = c[0].origin_y - c[1].origin_y;
    assert!((step - 24.0).abs() < 0.5, "CID 843's W2 advance is 24 pt at 12 pt, got {step}");
}

#[test]
fn test_vertical_advance_defaults_to_dw2() {
    // The control: no W2, DW2 [880 -1000], one em per glyph.
    let c = chars(page("", "BT /F0 12 Tf 200 300 Td <0102> Tj ET"));
    assert_eq!(c.len(), 2, "{c:?}");
    let step = c[0].origin_y - c[1].origin_y;
    assert!((step - 12.0).abs() < 0.5, "{step}");
}

#[test]
fn test_vertical_glyph_box_is_centred_on_its_line() {
    // v = (w0/2, 880): the glyph's box runs from 6 pt left of the line to 6
    // pt right of it at 12 pt.
    let c = chars(page("", "BT /F0 12 Tf 200 300 Td <01> Tj ET"));
    assert_eq!(c.len(), 1, "{c:?}");
    let centre = c[0].bbox.x + c[0].bbox.width / 2.0;
    assert!(
        (centre - 200.0).abs() < 1.5,
        "box centre {centre}, line at 200: {:?}",
        c[0].bbox
    );
}

#[test]
fn test_rise_moves_vertical_text_along_y_in_extraction() {
    let flat = chars(page("", "BT /F0 12 Tf 200 300 Td <01> Tj ET"));
    let raised = chars(page("", "BT /F0 12 Tf 200 300 Td 10 Ts <01> Tj ET"));
    let dx = raised[0].origin_x - flat[0].origin_x;
    let dy = raised[0].origin_y - flat[0].origin_y;
    assert!(dx.abs() < 0.5 && (dy - 10.0).abs() < 0.5, "rise moved by ({dx}, {dy})");
}

/// §9.3.7 in the renderer: a vertical run drawn with `Ts 10` moves up the
/// page, not sideways. The font is a non-embedded Adobe-Japan1 CIDFont under
/// Identity-V, drawn with the bundled substitute face.
#[cfg(all(feature = "rendering", feature = "cjk-render-fallback"))]
#[test]
fn test_rise_moves_vertical_text_along_y_in_rendering() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let identity_v = |content: &str| {
        let pdf = page("", content);
        // Same page, the font's /Encoding Identity-V instead of the CMap.
        let text =
            String::from_utf8_lossy(&pdf).replace("/Encoding 8 0 R", "/Encoding /Identity-V");
        // The xref offsets shift by the length difference; rebuild them.
        rebuild_xref(text.into_bytes())
    };
    let centroid = |pdf: Vec<u8>| {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let (w, h) = (img.width as usize, img.height as usize);
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0.0);
        for y in 0..h {
            for x in 0..w {
                if img.data[(y * w + x) * 4] < 128 {
                    sx += x as f64;
                    sy += y as f64;
                    n += 1.0;
                }
            }
        }
        assert!(n > 0.0, "the glyph is drawn");
        (sx / n, sy / n)
    };
    let flat = centroid(identity_v("BT /F0 40 Tf 200 300 Td <034B> Tj ET"));
    let raised = centroid(identity_v("BT /F0 40 Tf 200 300 Td 10 Ts <034B> Tj ET"));
    let (dx, dy) = (raised.0 - flat.0, raised.1 - flat.1);
    assert!(dx.abs() < 1.0 && (dy + 10.0).abs() < 1.0, "rise moved the ink by ({dx}, {dy})");
}

/// `pdf` with its xref table recomputed from where each object now starts.
#[cfg(all(feature = "rendering", feature = "cjk-render-fallback"))]
fn rebuild_xref(pdf: Vec<u8>) -> Vec<u8> {
    let body_end = pdf.windows(5).position(|w| w == b"xref\n").unwrap();
    let mut out = pdf[..body_end].to_vec();
    let mut offsets = Vec::new();
    let mut i = 0;
    while let Some(p) = out[i..].windows(7).position(|w| w == b" 0 obj\n") {
        let at = i + p;
        let start = out[..at]
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |n| n + 1);
        offsets.push(start);
        i = at + 7;
    }
    let xref = out.len();
    let n = offsets.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}
