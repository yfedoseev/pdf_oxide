//! A vertical CJK page whose columns sit a glyph apart reads column by
//! column on `.text`.
//!
//! Tategaki sets glyphs top to bottom in columns that progress right to
//! left, and a real page sets its columns a glyph's width apart — so the
//! glyphs of neighbouring columns share a baseline a column apart, which is
//! also the shape of a horizontal line set one run per word. `extract_text`
//! gained a coalescer for such lines this release and asked it
//! before the vertical-page detector; the coalescer stitched six columns'
//! glyphs into `古 人 人 貓 貓 家`, and the detector, which reads single-glyph
//! spans, no longer saw a vertical page. The probe page that showed it read
//! row-major, its columns interleaved on every line; v0.3.78 read it
//! column by column, and so does MuPDF.
//!
//! The existing tategaki fixture sets its two columns 200 pt apart, which
//! the coalescer never touches, and uses a vertical encoding; the probe page,
//! like most tategaki set by a browser, positions each glyph with `Tm`
//! under a horizontal encoding, and so does this fixture. This one sets four columns 24 pt apart at
//! 16 pt — an 8 pt gap between glyphs, the coalescer's half-em — with
//! the glyphs of a column at the 16 pt pitch of their own em, eight columns
//! of eight, as a page does.
//! The vertical detector must be asked first.

use pdf_oxide::document::PdfDocument;

/// Two blocks of columns, as an article page has: a body of eight columns
/// of sixteen glyphs from x = 500 leftward, and a shorter block of eight
/// columns of eight glyphs from x = 308 leftward, continuing the body's
/// column pitch — columns 24 pt apart at
/// 16 pt, glyphs at the 16 pt pitch of their em from y = 700 down. CIDs map
/// to U+4E00 onward in reading order: the body's columns rightmost first,
/// then the short block's. The two block heights give the rows two
/// different left edges, which is the shape `is_multi_column_page` admits
/// and so the coalescer runs on.
const BODY: (f32, usize, usize) = (500.0, 8, 16);
const SIDE: (f32, usize, usize) = (308.0, 8, 8);
const GLYPHS: usize = BODY.1 * BODY.2 + SIDE.1 * SIDE.2;

fn glyph(i: usize) -> char {
    char::from_u32(0x4E00 + i as u32).expect("a CJK unified ideograph")
}

fn page() -> Vec<u8> {
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n192 beginbfchar\n",
    );
    for i in 0..GLYPHS {
        cmap.push_str(&format!("<{:04X}> <{:04X}>\n", i + 1, glyph(i) as u32));
    }
    cmap.push_str("endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend");

    let mut content = String::from("BT /F1 16 Tf ");
    let mut cid = 1;
    for (x0, columns, rows) in [BODY, SIDE] {
        for col in 0..columns {
            let x = x0 - 24.0 * col as f32;
            for row in 0..rows {
                let y = 700.0 - 16.0 * row as f32;
                content.push_str(&format!("1 0 0 1 {x:.1} {y:.1} Tm <{cid:04X}> Tj "));
                cid += 1;
            }
        }
    }
    content.push_str("ET");

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /TestFont /Encoding /Identity-H \
           /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestFont \
           /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
           /DW 1000 >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()).into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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
fn test_columns_a_glyph_apart_read_column_by_column() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    let glyphs: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let expected: String = (0..GLYPHS).map(glyph).collect();
    assert_eq!(glyphs, expected, "the columns were read across instead of down; got {text:?}");
}
