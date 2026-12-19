//! Vertical writing set in two tiers stacked down the page (段組), each a
//! block of two columns, with the columns of both tiers at the same x. The
//! upper tier is read right to left, then the lower tier; a column of the
//! upper tier is never joined to the column under it in the lower tier.
//!
//! Each glyph is shown in its own text object with `Tm` so the synthetic
//! positions are exact. The font is `/Identity-V` with a ToUnicode CMap
//! mapping CIDs 1–12 to `A`–`L`.

use pdf_oxide::PdfDocument;

/// One page showing CIDs 1, 2, … (`A`, `B`, …) at `glyphs`, in order.
fn page(glyphs: &[(f32, f32)]) -> Vec<u8> {
    let mut bf = String::new();
    for cid in 1..=12u32 {
        bf.push_str(&format!("<{cid:04X}> <{:04X}>\n", 0x40 + cid));
    }
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         12 beginbfchar\n{bf}endbfchar\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend"
    );
    let mut content = String::from("BT /F1 12 Tf\n");
    for (cid, (x, y)) in glyphs.iter().enumerate() {
        content.push_str(&format!("1 0 0 1 {x} {y} Tm <{:04X}> Tj\n", cid + 1));
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /TestFont /Encoding /Identity-V \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestFont \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 1000 /DW2 [880 -1000] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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

/// Two tiers of two columns, three characters each: the upper tier at
/// y 700..660, the lower at y 600..560; right column x = 500, left x = 480.
fn tiers() -> Vec<(f32, f32)> {
    let mut g = Vec::new();
    for top in [700.0, 600.0] {
        for x in [500.0, 480.0] {
            for k in 0..3 {
                g.push((x, top - 20.0 * k as f32));
            }
        }
    }
    g
}

#[test]
fn test_the_upper_tier_is_read_before_the_lower_one() {
    let doc = PdfDocument::from_bytes(page(&tiers())).unwrap();
    let text = doc.extract_text(0).unwrap();
    let letters: String = text.chars().filter(char::is_ascii_alphabetic).collect();
    assert_eq!(letters, "ABCDEFGHIJKL", "{text:?}");
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines, ["ABC", "DEF", "GHI", "JKL"], "{text:?}");
}

/// A vertical table of contents: each column two characters of a title at
/// the top and one of a page number at the foot, the band between them
/// empty. Each column is read whole, title then number.
#[test]
fn test_a_contents_column_is_read_title_then_number() {
    let mut g = Vec::new();
    for x in [500.0, 480.0, 460.0] {
        g.extend([(x, 700.0), (x, 680.0), (x, 300.0)]);
    }
    let doc = PdfDocument::from_bytes(page(&g)).unwrap();
    let text = doc.extract_text(0).unwrap();
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.chars().filter(char::is_ascii_alphabetic).collect())
        .filter(|l: &String| !l.is_empty())
        .collect();
    assert_eq!(lines, ["ABC", "DEF", "GHI"], "{text:?}");
}
