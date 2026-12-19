//! Two figure labels in ideographs: one ends at 94.5 pt, the next is set 11.6 pt
//! lower and starts 111 pt further right. Writing without word spaces joins a
//! line with nothing only where it wraps, the next line going on from the
//! left; a run set on far to the right of where the last one ended is no
//! wrap of it, so the two labels keep a space between them. HTML joined them
//! as one word. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const FIRST: &str = "甲乙丙";
const SECOND: &str = "丁戊己庚";

fn to_unicode() -> String {
    let mut highs: Vec<u32> = FIRST
        .chars()
        .chain(SECOND.chars())
        .map(|c| c as u32 >> 8)
        .collect();
    highs.sort_unstable();
    highs.dedup();
    let ranges: String = highs
        .iter()
        .map(|h| format!("<{h:02X}00> <{h:02X}FF> <{h:02X}00>\n"))
        .collect();
    format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n         /CMapName /Synthetic-UCS def\n/CMapType 2 def\n         1 begincodespacerange <0000> <FFFF> endcodespacerange\n         {} beginbfrange\n{ranges}endbfrange\n         endcmap CMapName currentdict /CMap defineresource pop end end",
        highs.len()
    )
}

fn hex(text: &str) -> String {
    text.chars().map(|c| format!("{:04X}", c as u32)).collect()
}

fn page() -> Vec<u8> {
    let content = format!(
        "BT /F1 8 Tf 1 0 0 1 70.50 215.76 Tm <{}> Tj ET\n         BT /F1 8 Tf 1 0 0 1 206.16 204.14 Tm <{}> Tj ET\n",
        hex(FIRST),
        hex(SECOND)
    );
    let tu = to_unicode();
    let type0 = "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEE+SampleSans /Encoding /Identity-H                  /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
        .to_string();
    let cid = "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEE+SampleSans                /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>                /FontDescriptor 8 0 R /DW 1000 /CIDToGIDMap /Identity >>"
        .to_string();
    let tus = format!("<< /Length {} >>\nstream\n{tu}\nendstream", tu.len());
    let desc = "<< /Type /FontDescriptor /FontName /ABCDEE+SampleSans /Flags 4                 /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120                 /CapHeight 700 /StemV 80 >>"
        .to_string();
    build(&content, &[&type0, &cid, &tus, &desc])
}

fn build(content: &str, fonts: &[&str]) -> Vec<u8> {
    let font_refs: String = (0..fonts.len())
        .map(|i| format!("/F{} {} 0 R ", i + 1, i + 5))
        .collect();
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << {font_refs}>> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    objects.extend(fonts.iter().map(|f| f.to_string()));
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_two_ideograph_labels_far_apart_are_two_words_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        assert!(!read.contains("丙丁"), "{surface}: the labels are glued: {read:?}");
        assert!(read.contains(FIRST) && read.contains(SECOND), "{surface}: {read:?}");
    }
}
