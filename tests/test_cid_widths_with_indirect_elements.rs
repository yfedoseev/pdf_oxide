//! A CIDFont's `/W` and `/W2` arrays may hold indirect objects.
//!
//! ISO 32000-1:2008 §7.3.10: any object in an array may be an indirect
//! reference; §9.7.4.3 puts no restriction on the elements of `/W` or `/W2`.
//! Producers that store each widths array as its own object write
//! `/W [0 12 0 R]`. Only a `/W` entry that was itself a reference was
//! resolved, so every element reference was skipped and each glyph took
//! `/DW`.

use pdf_oxide::PdfDocument;

/// A page showing codes 0, 1, 0 at 10 pt in an Identity CIDFont under
/// `/Encoding encoding`, with `cid_font_extra` entries in the CIDFont
/// dictionary; `extra` objects follow as 9, 10, ….
fn page(encoding: &str, cid_font_extra: &str, extra: &[&str]) -> Vec<u8> {
    let content = "BT /F1 10 Tf 72 700 Td <000000010000> Tj ET";
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def \
                /CMapName /Adobe-Identity-UCS def /CMapType 2 def \
                1 begincodespacerange <0000> <FFFF> endcodespacerange \
                2 beginbfchar <0000> <0041> <0001> <0042> endbfchar endcmap \
                CMapName currentdict /CMap defineresource pop end end";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /SynthCID /Encoding {encoding} \
             /DescendantFonts [6 0 R] /ToUnicode 8 0 R >>"
        ),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthCID \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 7 0 R {cid_font_extra} >>"
        ),
        "<< /Type /FontDescriptor /FontName /SynthCID /Flags 4 /FontBBox [0 -200 1000 800] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

/// Successive origin differences, along x and along y.
fn steps(pdf: Vec<u8>) -> Vec<(f32, f32)> {
    let chars = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap();
    chars
        .windows(2)
        .map(|w| (w[1].origin_x - w[0].origin_x, w[1].origin_y - w[0].origin_y))
        .collect()
}

fn assert_horizontal(s: &[(f32, f32)], expected: [f32; 2]) {
    assert_eq!(s.len(), 2, "{s:?}");
    for (step, want) in s.iter().zip(expected) {
        assert!((step.0 - want).abs() < 0.01, "expected {expected:?}: {s:?}");
    }
}

#[test]
fn test_an_indirect_widths_array_inside_w() {
    let s = steps(page("/Identity-H", "/W [0 9 0 R]", &["[500 250]"]));
    assert_horizontal(&s, [5.0, 2.5]);
}

#[test]
fn test_an_indirect_width_number_inside_w() {
    let s = steps(page("/Identity-H", "/W [0 [9 0 R 250]]", &["500"]));
    assert_horizontal(&s, [5.0, 2.5]);
}

#[test]
fn test_an_indirect_w_whose_elements_are_indirect() {
    let s = steps(page("/Identity-H", "/W 9 0 R", &["[0 10 0 R]", "[500 250]"]));
    assert_horizontal(&s, [5.0, 2.5]);
}

#[test]
fn test_an_indirect_range_width_inside_w() {
    // The `c_first c_last w` form, with w indirect.
    let s = steps(page("/Identity-H", "/W [0 1 9 0 R]", &["400"]));
    assert_horizontal(&s, [4.0, 4.0]);
}

#[test]
fn test_an_indirect_metrics_array_inside_w2() {
    // CID 0 advances 600 units down the page, CID 1 the default 1000.
    let s = steps(page("/Identity-V", "/W2 [0 9 0 R]", &["[-600 500 880]"]));
    assert_eq!(s.len(), 2, "{s:?}");
    assert!((s[0].1 + 6.0).abs() < 0.01, "CID 0 advances 6 pt: {s:?}");
    assert!((s[1].1 + 10.0).abs() < 0.01, "CID 1 takes DW2: {s:?}");
}

/// A page showing `ABC` at 10 pt in a TrueType font with the given
/// `/FirstChar` and `/Widths`; `extra` objects follow as 7, 8, ….
fn simple_page(first_char: &str, widths: &str, extra: &[&str]) -> Vec<u8> {
    let content = "BT /F1 10 Tf 72 700 Td (ABC) Tj ET";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /SynthSans /FirstChar {first_char} \
             /LastChar 67 /Widths {widths} /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
        ),
        "<< /Type /FontDescriptor /FontName /SynthSans /Flags 32 /FontBBox [0 -200 1000 800] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
    let mut pdf = b"%PDF-1.7\n".to_vec();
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

#[test]
fn test_an_indirect_width_inside_a_simple_fonts_widths() {
    // `B`'s width is an indirect object; `C`'s must stay `C`'s, not shift.
    let s = steps(simple_page("65", "[600 7 0 R 400]", &["500"]));
    assert_horizontal(&s, [6.0, 5.0]);
}

#[test]
fn test_an_indirect_first_char() {
    let s = steps(simple_page("7 0 R", "[600 500 400]", &["65"]));
    assert_horizontal(&s, [6.0, 5.0]);
}
