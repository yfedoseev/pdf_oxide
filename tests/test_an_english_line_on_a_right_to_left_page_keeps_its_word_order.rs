//! A left-to-right line holding one Arabic word, on a page where most lines
//! are Arabic, keeps its own reading order: its base direction comes from
//! the line itself, not from the page's majority.
//!
//! The page holds six right-aligned lines of Arabic letters and, below them,
//! one English line `The word … means peace` with a single Arabic word drawn
//! in the middle. Expected: in the extracted text `The word` comes before
//! `means peace`, as it is drawn and read.
//!
//! ISO 32000-1:2008 §14.8.2.3.3 leaves the logical order of right-to-left
//! text to the reader; the Unicode Bidirectional Algorithm (UAX #9, rules P2
//! and P3) sets the base direction per paragraph from its first strong
//! character, which on the English line is the Latin `T`.

use pdf_oxide::PdfDocument;

/// F2 maps nine bytes whose Helvetica width is 667 to Arabic letters, and
/// the space to a space.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
10 beginbfchar\n<41> <0627>\n<42> <0628>\n<45> <062A>\n<4B> <0633>\n<50> <0644>\n\
<53> <0645>\n<56> <0646>\n<58> <0647>\n<59> <064A>\n<20> <0020>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

/// Arabic lines, as F2 byte strings in drawing (visual) order.
const ARABIC_LINES: [&str; 6] = [
    "SPKA XPBE YVA KPXB APYV",
    "BEYA SVXP KABY PEAS VYXB",
    "XAPS YBKE ABVS EPYA KXSB",
    "PYAB SEKV BXAP YSEA VKBP",
    "AKYS EBPX VSAY KPEB XABY",
    "YEBK ASXV PBYE SAKP BVXS",
];

fn width_667_and_space(s: &str, size: f32) -> f32 {
    s.chars()
        .map(|c| if c == ' ' { 0.278 } else { 0.667 })
        .sum::<f32>()
        * size
}

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /ToUnicode 7 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (k, line) in ARABIC_LINES.iter().enumerate() {
        let x = 540.0 - width_667_and_space(line, 12.0);
        let y = 700.0 - 16.0 * k as f32;
        c.push_str(&format!("BT /F2 12 Tf {x:.3} {y} Td ({line}) Tj ET\n"));
    }
    c.push_str(
        "BT /F1 12 Tf 72 580 Td (The word ) Tj /F2 12 Tf (PASK) Tj \
         /F1 12 Tf ( means peace in this note.) Tj ET\n",
    );
    pdf(&c)
}

#[test]
fn test_the_english_words_keep_their_order_beside_an_arabic_word() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let text = doc.extract_text(0).expect("text");
    let line = text
        .lines()
        .find(|l| l.contains("means peace"))
        .unwrap_or_else(|| panic!("the English line is missing: {text:?}"));
    let head = line
        .find("The word")
        .unwrap_or_else(|| panic!("`The word` missing from the line: {line:?}"));
    let tail = line.find("means peace").expect("found above");
    assert!(head < tail, "the English line was reordered right to left: {line:?}");
}
