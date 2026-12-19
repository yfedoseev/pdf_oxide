//! A font whose `/FontDescriptor` is a direct dictionary (malformed, but
//! common enough in the wild) still gives its weight and slant to the text.

fn obj(buf: &mut Vec<u8>, off: &mut [usize], n: usize, body: &str) {
    off[n] = buf.len();
    buf.extend_from_slice(format!("{n} 0 obj\n{body}\nendobj\n").as_bytes());
}

fn page(font: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (Sample) Tj ET";
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    );
    obj(&mut buf, &mut off, 5, font);
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", off.len()).as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", off.len())
            .as_bytes(),
    );
    buf
}

fn style_of(font: &str) -> (bool, bool) {
    let doc = pdf_oxide::PdfDocument::from_bytes(page(font)).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let s = spans
        .iter()
        .find(|s| s.text.contains("Sample"))
        .expect("span");
    (s.font_weight.is_bold(), s.is_italic)
}

const DESCRIPTOR: &str = "<< /Type /FontDescriptor /FontName /Opaque /Flags 96 /FontWeight 700 \
     /FontBBox [0 -200 1000 900] /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>";

#[test]
fn test_a_direct_descriptor_gives_the_weight_and_slant() {
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Opaque /FirstChar 32 /LastChar 32 \
         /Widths [250] /FontDescriptor {DESCRIPTOR} /Encoding /WinAnsiEncoding >>"
    );
    assert_eq!(style_of(&font), (true, true));
}

#[test]
fn test_a_font_without_a_descriptor_stays_regular() {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Opaque /FirstChar 32 /LastChar 32 \
                /Widths [250] /Encoding /WinAnsiEncoding >>";
    assert_eq!(style_of(font), (false, false));
}

/// A Type 0 font keeps its descriptor on the descendant CIDFont.
#[test]
fn test_a_type0_font_takes_its_weight_and_slant_from_its_descendant() {
    let content = "BT /F1 12 Tf 72 700 Td <0001> Tj ET";
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 9];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /Opaque /Encoding /Identity-H \
         /ToUnicode 8 0 R /DescendantFonts [6 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Opaque \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 500 >>",
    );
    obj(&mut buf, &mut off, 7, DESCRIPTOR);
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
        1 begincodespacerange <0000> <FFFF> endcodespacerange \
        1 beginbfchar <0001> <0041> endbfchar endcmap end end";
    obj(
        &mut buf,
        &mut off,
        8,
        &format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    );
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", off.len()).as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", off.len())
            .as_bytes(),
    );
    let doc = pdf_oxide::PdfDocument::from_bytes(buf).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let s = spans.first().expect("a span");
    assert!(s.font_weight.is_bold() && s.is_italic, "{:?} {}", s.font_weight, s.is_italic);
}
