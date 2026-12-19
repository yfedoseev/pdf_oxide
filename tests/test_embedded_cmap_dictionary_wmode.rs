//! An embedded CMap's writing mode is read from its dictionary too.
//!
//! ISO 32000-1 §9.7.5.3, Table 120: an embedded CMap stream's dictionary
//! carries /WMode, which shall be the same as the program's. The writing
//! mode was taken only from `/WMode n def` in the program, so a producer
//! that declared `/WMode 1` in the dictionary alone was read as horizontal.

use pdf_oxide::PdfDocument;

/// Two glyphs of a Type0 font whose /Encoding is an embedded identity CMap
/// with `dict_wmode` in its dictionary and no /WMode in its program.
fn pdf(dict_wmode: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 100 700 Td <00010002> Tj ET";
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                /CMapName /Test-V def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                1 begincidrange <0000> <FFFF> 0 endcidrange\n\
                endcmap CMapName currentdict /CMap defineresource pop end end";
    let tounicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                     1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                     2 beginbfchar\n<0001> <4E00>\n<0002> <4E8C>\nendbfchar\n\
                     endcmap CMapName currentdict /CMap defineresource pop end end";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /Cjk /Encoding 6 0 R \
         /DescendantFonts [7 0 R] /ToUnicode 8 0 R >>"
            .to_string(),
        format!(
            "<< /Type /CMap /CMapName /Test {dict_wmode} \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /Length {} >>\nstream\n{cmap}\nendstream",
            cmap.len()
        ),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Cjk \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 9 0 R /DW 1000 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{tounicode}\nendstream", tounicode.len()),
        "<< /Type /FontDescriptor /FontName /Cjk /Flags 4 /FontBBox [0 -120 1000 880] \
         /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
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

fn wmodes(dict_wmode: &str) -> Vec<u8> {
    PdfDocument::from_bytes(pdf(dict_wmode))
        .unwrap()
        .extract_spans(0)
        .unwrap()
        .iter()
        .map(|s| s.wmode)
        .collect()
}

#[test]
fn test_dictionary_wmode_1_is_vertical() {
    let w = wmodes("/WMode 1");
    assert!(!w.is_empty() && w.iter().all(|&m| m == 1), "{w:?}");
}

/// **The control.** Without /WMode anywhere the CMap is horizontal.
#[test]
fn test_no_wmode_is_horizontal() {
    let w = wmodes("");
    assert!(!w.is_empty() && w.iter().all(|&m| m == 0), "{w:?}");
}
