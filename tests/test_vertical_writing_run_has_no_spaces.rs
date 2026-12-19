//! A column of vertical-writing glyphs reads without spaces on every surface.
//!
//! A producer that shows vertical Japanese one glyph per `Tj` in an
//! `/Identity-V` font (ISO 32000-1 §9.7.4.3, writing mode 1) leaves each glyph
//! a span of its own, one below the other. The converters treated each step
//! down the column as a new line and put a space there: `日 本 語` for `日本語`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Three columns of three glyphs, right to left, each glyph directly below the
/// one before it (18 pt glyphs on an 18 pt pitch).
fn vertical_pdf() -> Vec<u8> {
    let mut content = String::from("BT /F1 18 Tf\n");
    for (col, x) in [116, 89, 62].iter().enumerate() {
        for row in 0..3 {
            let code = col * 3 + row + 1;
            content.push_str(&format!("1 0 0 1 {x} {} Tm <{code:04X}> Tj\n", 719 - 18 * row));
        }
    }
    content.push_str("ET\n");
    identity_v_pdf(&content, CJK_MAP)
}

const CJK_MAP: &str = "<0001> <4E00>\n<0002> <4E8C>\n<0003> <4E09>\n\
    <0004> <56DB>\n<0005> <4E94>\n<0006> <516D>\n\
    <0007> <4E03>\n<0008> <516B>\n<0009> <4E5D>\n";

/// `HEARING` in an `/Identity-V` font whose glyphs are set along one
/// baseline, each moved sideways by a Latin letter's width, and shown right to
/// left: `G` first at the right, `H` last at the left.
fn vertical_font_row_pdf() -> Vec<u8> {
    let map = "<0001> <0048>\n<0002> <0045>\n<0003> <0041>\n<0004> <0052>\n\
               <0005> <0049>\n<0006> <004E>\n<0007> <0047>\n";
    // H E A R I N G at x 100, 110, 119, 128, 138, 143, 153; shown G..H.
    let xs = [100, 110, 119, 128, 138, 143, 153];
    let mut content = String::from("BT /F1 14 Tf\n");
    for i in (0..7).rev() {
        content.push_str(&format!("1 0 0 1 {} 700 Tm <{:04X}> Tj\n", xs[i], i + 1));
    }
    content.push_str("ET\n");
    identity_v_pdf(&content, map)
}

fn identity_v_pdf(content: &str, map: &str) -> Vec<u8> {
    let count = map
        .lines()
        .filter(|l| l.trim_start().starts_with('<'))
        .count();
    let tounicode = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {count} beginbfchar\n{map}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    );

    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /KozMinPr6N-Regular /Encoding /Identity-V \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /KozMinPr6N-Regular \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 1000 /DW2 [880 -1000] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{tounicode}\nendstream", tounicode.len() + 1),
        "<< /Type /FontDescriptor /FontName /KozMinPr6N-Regular /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 740 /StemV 80 >>"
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

/// A vertical-mode font's glyphs laid along a baseline are a line of text,
/// read left to right: taken as one-glyph columns read right to left, the
/// line came out reversed (`GNIRAEH`).
#[test]
fn test_vertical_font_glyphs_set_in_a_row_read_as_a_line() {
    let doc = PdfDocument::from_bytes(vertical_font_row_pdf()).expect("open");
    let options = ConversionOptions::default();
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        ("plain", doc.to_plain_text(0, &options).expect("plain")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ];
    for (name, out) in &surfaces {
        assert!(out.contains("HEARING"), "{name}: {out:?}");
    }
}

#[test]
fn test_a_vertical_column_reads_without_spaces_on_every_surface() {
    let doc = PdfDocument::from_bytes(vertical_pdf()).expect("open");
    let options = ConversionOptions::default();
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        ("plain", doc.to_plain_text(0, &options).expect("plain")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ];
    for (name, out) in &surfaces {
        for column in [
            "\u{4E00}\u{4E8C}\u{4E09}",
            "\u{56DB}\u{4E94}\u{516D}",
            "\u{4E03}\u{516B}\u{4E5D}",
        ] {
            assert!(out.contains(column), "{name}: column {column} is not contiguous in {out:?}");
        }
    }
}
