//! A right-to-left line written in visual order keeps its left-to-right runs
//! in their own order.
//!
//! A producer that predates bidi support draws each line's glyphs left to
//! right, so the stored string of a Persian line is its visual order. Reading
//! it back means reversing the right-to-left text — and only that: UAX #9 L2
//! reverses a line's right-to-left runs and leaves every left-to-right run
//! (Latin words, numbers) in its own order. Reversing the whole line turned
//! `PDF` into `FDP` and `Open Source` into `ecruoS nepO`; and a line that is
//! English with one Persian word in it is a left-to-right paragraph, where
//! only that word is reversed.
//!
//! The font is a composite font with a `/ToUnicode` map and no program; each
//! line is one string, its glyphs in drawing order.

use pdf_oxide::PdfDocument;

/// Lines as drawn, left to right.
const DRAWN: [&str; 3] = [
    // logical: سلام مشکل PDF فارسی حل شد (Arabic Presentation Forms-B)
    "\u{FEAA}\u{FEB7} \u{FEDE}\u{FEA3} \u{FBFD}\u{FEB3}\u{FEAD}\u{FE8E}\u{FED3} PDF \u{FEDE}\u{FB91}\u{FEB8}\u{FEE3} \u{FEE1}\u{FEFC}\u{FEB3}",
    // logical: با تشکر از Open Source برای
    "\u{06CC}\u{0627}\u{0631}\u{0628} Open Source \u{0632}\u{0627} \u{0631}\u{06A9}\u{0634}\u{062A} \u{0627}\u{0628}",
    // logical: Problem of "ویژه" fix too.
    "Problem of \"\u{0647}\u{0698}\u{06CC}\u{0648}\" fix too.",
];

fn page() -> Vec<u8> {
    let mut chars: Vec<char> = DRAWN.iter().flat_map(|l| l.chars()).collect();
    chars.sort_unstable();
    chars.dedup();
    let cid = |c: char| chars.iter().position(|&d| d == c).unwrap() + 1;
    let bf: String = chars
        .iter()
        .map(|&c| format!("<{:04X}> <{:04X}>\n", cid(c), c as u32))
        .collect();
    let tounicode = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {} beginbfchar\n{bf}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        chars.len()
    );
    let content: String = DRAWN
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let hex: String = l.chars().map(|c| format!("{:04X}", cid(c))).collect();
            format!("BT /F0 12 Tf 20 {} Td <{hex}> Tj ET\n", 700 - 20 * i)
        })
        .collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F0 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /RtlTest /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /RtlTest \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /DW 600 /CIDToGIDMap /Identity >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{tounicode}\nendstream", tounicode.len()),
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

fn text() -> String {
    PdfDocument::from_bytes(page())
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_a_latin_run_in_a_visual_rtl_line_keeps_its_order() {
    let t = text();
    assert!(t.contains("PDF") && !t.contains("FDP"), "{t:?}");
    assert!(t.contains("Open Source"), "{t:?}");
}

#[test]
fn test_an_ltr_line_with_a_visual_rtl_word_reverses_only_that_word() {
    let t = text();
    assert!(t.contains("Problem of \"\u{0648}\u{06CC}\u{0698}\u{0647}\" fix too."), "{t:?}");
}

#[test]
fn test_the_rtl_text_itself_is_still_put_in_logical_order() {
    // The control: the Persian words read in logical order, as they did.
    let t = text();
    assert!(
        t.contains("\u{0628}\u{0627} \u{062A}\u{0634}\u{06A9}\u{0631} \u{0627}\u{0632}"),
        "{t:?}"
    );
}
