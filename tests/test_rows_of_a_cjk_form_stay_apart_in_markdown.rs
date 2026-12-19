//! Rows of a form set in Chinese stay separate lines in Markdown.
//!
//! Markdown joins the lines of a paragraph of Chinese with nothing between
//! them, as a wrapped line of such text reads on. A form's rows are no
//! wrapped line: a field's value is its own rectangle (ISO 32000-1
//! §12.7.3.1) and never wraps into the next row. Joined, a label, its value
//! and the next row's label read as one word (`学历：博士爱好：`).
//! The page has three rows, each a label drawn in an ideographic font and
//! a text field beside it holding a value.
//! Expected: no row's value runs into the next row's label.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LABELS: [&str; 3] = ["学历：", "爱好：", "籍贯："];
const VALUES: [&str; 3] = ["博士", "读书", "北京"];

fn utf16_hex(s: &str) -> String {
    std::iter::once(0xFEFFu16)
        .chain(s.encode_utf16())
        .map(|u| format!("{u:04X}"))
        .collect()
}

fn page() -> Vec<u8> {
    // Labels: two-byte codes that map to their own code points.
    let mut content = String::new();
    for (row, label) in LABELS.iter().enumerate() {
        let hex: String = label.encode_utf16().map(|u| format!("{u:04X}")).collect();
        content.push_str(&format!("BT /F1 12 Tf 72 {} Td <{hex}> Tj ET\n", 700 - 20 * row));
    }
    let blocks: Vec<u16> = LABELS.iter().flat_map(|l| l.encode_utf16()).collect();
    let mut highs: Vec<u16> = blocks.iter().map(|u| u >> 8).collect();
    highs.sort();
    highs.dedup();
    let ranges: String = highs
        .iter()
        .map(|h| format!("<{h:02X}00> <{h:02X}FF> <{h:02X}00>\n"))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         {} beginbfrange\n{ranges}endbfrange\n\
         endcmap CMapName currentdict /CMap defineresource pop end end",
        highs.len()
    );
    // Objects: 1 catalog, 2 pages, 3 page, 4 content, 5 font, 6 cmap,
    // 7 descendant, 8 descriptor, 9.. fields.
    let field_refs: String = (0..3).map(|k| format!("{} 0 R ", 9 + k)).collect();
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{field_refs}] >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [{field_refs}] >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /SynthMing /Encoding /Identity-H \
         /DescendantFonts [7 0 R] /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SynthMing \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 8 0 R /DW 1000 /CIDToGIDMap /Identity >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SynthMing /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    for (row, value) in VALUES.iter().enumerate() {
        let y = 696 - 20 * row;
        objects.push(format!(
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f{row}) /V <{}> \
             /Rect [110 {y} 210 {}] /P 3 0 R /DA (/Helv 12 Tf 0 g) >>",
            utf16_hex(value),
            y + 16
        ));
    }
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
fn test_a_fields_value_does_not_run_into_the_next_rows_label() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for row in 0..2 {
        let joined = format!("{}{}", VALUES[row], LABELS[row + 1]);
        assert!(!md.contains(&joined), "row {row} ran into the next: {md}");
    }
    for (label, value) in LABELS.iter().zip(VALUES) {
        assert!(md.contains(label) && md.contains(value), "{label}{value} missing: {md}");
    }
}
