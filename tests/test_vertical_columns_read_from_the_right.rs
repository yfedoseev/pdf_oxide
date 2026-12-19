//! Columns of vertical writing (a composite font over `Identity-V`) are
//! read one column at a time, the rightmost first, on every surface.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Each column's text, in reading order: the first stands at the right.
const COLUMNS: [&str; 3] = ["やまのみち", "かわのおと", "そらのいろ"];

/// One page with each column shown as one vertical run from the top.
fn vertical_page() -> Vec<u8> {
    let mut glyphs: Vec<char> = Vec::new();
    for col in COLUMNS {
        for c in col.chars() {
            if !glyphs.contains(&c) {
                glyphs.push(c);
            }
        }
    }
    let code = |c: char| glyphs.iter().position(|&d| d == c).unwrap() + 1;
    let mut content = String::new();
    for (i, col) in COLUMNS.iter().enumerate() {
        let x = 500 - 40 * i;
        let hex: String = col.chars().map(|c| format!("{:04X}", code(c))).collect();
        content.push_str(&format!("BT /F1 14 Tf 1 0 0 1 {x} 720 Tm <{hex}> Tj ET\n"));
    }
    let bf: String = glyphs
        .iter()
        .map(|&c| format!("<{:04X}> <{:04X}>\n", code(c), c as u32))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         {} beginbfchar\n{bf}endbfchar\nendcmap\n\
         CMapName currentdict /CMap defineresource pop\nend\nend",
        glyphs.len()
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /PlainMincho /Encoding /Identity-V \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /PlainMincho \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 8 0 R /DW 1000 /W [1 [{}]] /CIDToGIDMap /Identity >>",
            vec!["1000"; glyphs.len()].join(" ")
        ),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /FontDescriptor /FontName /PlainMincho /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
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

#[test]
fn test_vertical_columns_are_read_rightmost_first_on_every_surface() {
    let doc = PdfDocument::from_bytes(vertical_page()).expect("open");
    let opts = ConversionOptions::default();
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ];
    for (surface, out) in surfaces {
        // A vertical column may come out a glyph or a few to a line.
        let flat: String = out.split_whitespace().collect();
        let at: Vec<Option<usize>> = COLUMNS.iter().map(|c| flat.find(c)).collect();
        assert!(
            at.iter().all(Option::is_some) && at.windows(2).all(|w| w[0] < w[1]),
            "{surface}: each column whole, the rightmost first: {at:?} in {flat:?}"
        );
    }
}
