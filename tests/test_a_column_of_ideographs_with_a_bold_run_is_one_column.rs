//! A column of ideographs whose lines end in a bold run reads line by line.
//!
//! Reading order looks for a gutter between the runs of each line, and
//! where two runs overlap, and in its ink profile, it measured a run's ink
//! at 0.45 em a character. An ideograph is a full em wide (the CIDFont
//! default width is 1000, ISO 32000-1 §9.7.4.3), so a run of eight
//! ideographs seemed to end halfway along, every line showed a gap in the
//! same place, and the column was read as two: every line's first run, then
//! every bold run. The page has one column of twenty lines, each eight
//! ideographs at 10 pt followed by nine bold ones that start 2 pt inside the
//! first run's last advance.
//! Expected: text, Markdown and HTML give each line's runs together.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A ToUnicode CMap mapping each two-byte code to the code point of the same
/// value, one range per block of 256 codes (a range's codes differ only in
/// their last byte).
fn to_unicode() -> String {
    let highs: Vec<u32> = (0x4E..=0x7F).collect();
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

const LINES: usize = 20;
const LEAD: u32 = 8;
const BOLD: u32 = 9;

/// The code points of line `row`: `LEAD` regular, then `BOLD` bold.
fn line(row: usize) -> Vec<u32> {
    (0..LEAD + BOLD)
        .map(|k| 0x4E00 + row as u32 * 40 + k)
        .collect()
}

fn hex(codes: &[u32]) -> String {
    codes.iter().map(|c| format!("{c:04X}")).collect()
}

fn cid_font(name: &str, descendant: usize) -> String {
    format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H \
         /DescendantFonts [{descendant} 0 R] /ToUnicode 6 0 R >>"
    )
}

fn descendant(name: &str, descriptor: usize) -> String {
    format!(
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor {descriptor} 0 R /DW 1000 /CIDToGIDMap /Identity >>"
    )
}

fn descriptor(name: &str, flags: u32, weight: u32) -> String {
    format!(
        "<< /Type /FontDescriptor /FontName /{name} /Flags {flags} \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 /FontWeight {weight} >>"
    )
}

fn page() -> Vec<u8> {
    let mut content = String::new();
    for row in 0..LINES {
        let y = 720 - row as i32 * 14;
        let codes = line(row);
        let (lead, bold) = codes.split_at(LEAD as usize);
        let bold_x = 72 + LEAD * 10 - 2;
        content.push_str(&format!("BT /F1 10 Tf 72 {y} Td <{}> Tj ET\n", hex(lead)));
        content.push_str(&format!("BT /F2 10 Tf {bold_x} {y} Td <{}> Tj ET\n", hex(bold)));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 9 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        cid_font("SyntheticMing", 7),
        {
            let cmap = to_unicode();
            format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len())
        },
        descendant("SyntheticMing", 8),
        descriptor("SyntheticMing", 4, 400),
        cid_font("SyntheticMing-Bold", 10),
        descendant("SyntheticMing-Bold", 11),
        descriptor("SyntheticMing-Bold", 262148, 700),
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

/// Where in `out` each line's first regular and first bold glyph appear.
fn assert_line_by_line(surface: &str, out: &str) {
    let mut last = 0;
    for row in 0..LINES {
        let codes = line(row);
        for code in [codes[0], codes[LEAD as usize]] {
            let c = char::from_u32(code).unwrap();
            let at = out
                .find(c)
                .unwrap_or_else(|| panic!("{surface}: {c} missing: {out}"));
            assert!(at >= last, "{surface}: line {row} is out of order: {out}");
            last = at;
        }
    }
}

#[test]
fn test_a_column_of_ideographs_ending_in_bold_runs_is_read_line_by_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    assert_line_by_line("text", &doc.extract_text(0).expect("text"));
    assert_line_by_line("markdown", &doc.to_markdown(0, &opts).expect("markdown"));
    assert_line_by_line("html", &doc.to_html(0, &opts).expect("html"));
}
