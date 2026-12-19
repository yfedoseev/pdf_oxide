//! A combining mark drawn with its own advance after its base stays on that
//! base.
//!
//! A mark that opens a run was moved onto the base after it, as if it had
//! been drawn at that base's origin before it. That holds for a mark with no
//! advance of its own; a mark with its own advance that stands before the
//! next base, after the previous one, belongs to the previous base (Unicode
//! logical order: a mark follows its base). The page draws `ཀ`, then a run of
//! the vowel sign `ི` (combining class 130) 0.6 em on, with its own advance,
//! followed by `ན`.
//! Expected: `ཀིན`, the sign on `ཀ`.

use pdf_oxide::PdfDocument;

/// A ToUnicode CMap mapping each two-byte code to the code point of the same
/// value, one range per block of 256 codes (a range's codes differ only in
/// their last byte).
fn to_unicode() -> String {
    let highs: Vec<u32> = vec![0x0F];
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

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthIndic /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 6 0 R >>"
            .to_string(),
        {
            let cmap = to_unicode();
            format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len())
        },
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthIndic \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 600 /CIDToGIDMap /Identity >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthIndic /Flags 4 \
         /FontBBox [0 -300 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -300 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_a_mark_with_its_own_advance_stays_on_the_base_before_it() {
    let content = "BT /F1 12 Tf 72 700 Td [<0F40> -600 <0F720F53>] TJ ET\n";
    let text = PdfDocument::from_bytes(page(content))
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(text.contains("\u{0F40}\u{0F72}\u{0F53}"), "{text:?}");
}
