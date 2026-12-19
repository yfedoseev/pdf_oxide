//! A CMap that names a base with `/UseCMap` inherits the base's mappings.
//!
//! ISO 32000-1 Table 120: with `UseCMap` present, "the referencing CMap
//! shall specify only the character mappings that differ from the
//! referenced CMap." The embedded CMap was read on its own, so every code
//! it inherited had no CID: the widths `/W` gives by CID were not found, and
//! the glyphs advanced by the default width instead.

use pdf_oxide::PdfDocument;

fn cmap(name: &str, extra: &str, body: &str) -> String {
    let data = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /{name} def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {body}\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    format!(
        "<< /Type /CMap /CMapName /{name} /CIDSystemInfo << /Registry (Adobe) \
         /Ordering (Identity) /Supplement 0 >> {extra} /Length {} >>\nstream\n{data}\nendstream",
        data.len() + 1
    )
}

fn page(use_base: bool) -> Vec<u8> {
    let content = "BT /F1 10 Tf 72 700 Td <00420042> Tj ET";
    let to_unicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
        1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
        1 beginbfchar <0042> <0042> endbfchar\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let use_cmap = if use_base { "/UseCMap 7 0 R" } else { "" };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1),
        "<< /Type /Font /Subtype /Type0 /BaseFont /Test /Encoding 6 0 R \
         /DescendantFonts [8 0 R] /ToUnicode 9 0 R >>"
            .to_string(),
        // Only the code that differs from the base.
        cmap("Override", use_cmap, "1 begincidrange <0041> <0041> 100 endcidrange"),
        cmap("Base", "", "1 begincidrange <0041> <005A> 1 endcidrange"),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Test /CIDSystemInfo \
         << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 10 0 R /DW 1000 /W [2 [300]] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{to_unicode}\nendstream", to_unicode.len() + 1),
        "<< /Type /FontDescriptor /FontName /Test /Flags 4 /FontBBox [0 0 1000 1000] \
         /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn run_width(use_base: bool) -> f32 {
    let doc = PdfDocument::from_bytes(page(use_base)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    spans
        .iter()
        .filter(|s| s.text.contains('B'))
        .map(|s| s.bbox.width)
        .sum()
}

#[test]
fn test_an_inherited_code_takes_the_base_cmaps_cid() {
    // Two glyphs at CID 2, 300/1000 em each at 10 pt: 6 pt.
    let w = run_width(true);
    assert!((w - 6.0).abs() < 0.5, "width {w}");
}
