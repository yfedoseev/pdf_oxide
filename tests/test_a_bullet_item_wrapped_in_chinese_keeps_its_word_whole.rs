//! A bullet item whose Chinese line wraps inside a word keeps the word whole.
//!
//! Chinese writes no spaces between its words, so a line that wraps between
//! two of its characters joins the next with nothing (UAX #14). The page has
//! one bullet item, a dingbat bullet (a Wingdings `l`, mapped to U+F06C) and
//! a space in another font before two lines of ideographs; the first line
//! ends in the first character of a two-character word and the second line
//! begins with its second. No surface puts a space inside the word, and
//! Markdown and HTML, which join the item's lines, read it whole.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const FIRST: &str = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥金木水火土日月天";
const SECOND: &str = "地乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥金木水火土日月川";

/// A ToUnicode CMap mapping each two-byte code to the code point of the same
/// value, for the blocks of 256 code points the lines use.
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
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {} beginbfrange\n{ranges}endbfrange\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        highs.len()
    )
}

fn hex(text: &str) -> String {
    text.chars().map(|c| format!("{:04X}", c as u32)).collect()
}

fn stream(dict: &str, data: &str) -> String {
    format!("<< {dict} /Length {} >>\nstream\n{data}\nendstream", data.len())
}

fn pdf() -> Vec<u8> {
    let bullet_cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
                       1 begincodespacerange <00> <FF> endcodespacerange\n\
                       1 beginbfchar <6C> <F06C> endbfchar\nendcmap end end";
    let content = format!(
        "BT /F2 10.56 Tf 54.72 305.09 Td <6C> Tj ET\n\
         BT /F3 10.56 Tf 62.52 305.09 Td ( ) Tj ET\n\
         BT /F1 10.56 Tf 75.74 305.09 Td <{}> Tj ET\n\
         BT /F1 10.56 Tf 75.74 291.53 Td <{}> Tj ET\n\
         BT /F3 10.56 Tf 54.72 250 Td (A paragraph after the list.) Tj ET",
        hex(FIRST),
        hex(SECOND)
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 9 0 R /F3 11 0 R >> >> >>"
            .to_string(),
        stream("", &content),
        "<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEE+KaitiSample /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 6 0 R >>"
            .to_string(),
        stream("", &to_unicode()),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEE+KaitiSample \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 1000 /CIDToGIDMap /Identity >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /ABCDEE+KaitiSample /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        "<< /Type /Font /Subtype /TrueType /BaseFont /ABCDEE+Wingdings /FirstChar 108 \
         /LastChar 108 /Widths [750] /FontDescriptor 10 0 R /ToUnicode 12 0 R >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /ABCDEE+Wingdings /Flags 4 \
         /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 900 /Descent -100 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        stream("", bullet_cmap),
    ];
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
fn test_each_surface_reads_the_word_the_wrap_runs_through_whole() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let options = ConversionOptions::default();
    for (surface, read) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &options).unwrap()),
        ("html", doc.to_html(0, &options).unwrap()),
    ] {
        assert!(!read.contains("天 地"), "{surface}: a space inside the word: {read:?}");
        // Text keeps the page's line break; Markdown and HTML join the lines.
        if surface != "text" {
            assert!(read.contains("天地"), "{surface}: the word is not whole: {read:?}");
        }
    }
}
