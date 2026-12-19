//! In a content stream large enough for the text pre-scan, text drawn after a
//! marked-content sequence keeps the CTM set outside it.
//!
//! A page scaled by `q 0.1 0 0 0.1 0 0 cm … Q` whose every text block undoes
//! the scale with its own `q 10 0 0 10 0 0 cm BT … ET Q` is how one PostScript
//! converter writes pages. When a block was followed by a marked-content
//! sequence, the region extracted for that block also took the block's
//! closing `Q`; the region could not restore a state it never saved, so the
//! next block ran under its own `cm` alone and its glyphs came out ten times
//! too large and too far from the origin, off the page.

use pdf_oxide::PdfDocument;

/// `Before` at (100, 400) and `After` at (100, 180), 8 pt, separated by
/// `marked`, after `pad` bytes of filler.
fn page(pad: usize, marked: &str) -> Vec<u8> {
    let block = |y: u32, s: &str| {
        format!("q 10 0 0 10 0 0 cm BT /F1 8 Tf 1 0 0 1 100 {y} Tm ({s}) Tj ET Q\n")
    };
    let content = format!(
        "q 0.1 0 0 0.1 0 0 cm\n{}{}{marked}{}Q\n",
        " ".repeat(pad),
        block(400, "Before"),
        block(180, "After")
    );
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
         /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

/// (x, y, font size) of the first glyph of `Before` and of `After`.
fn placements(pad: usize, marked: &str) -> Vec<(f32, f32, f32)> {
    let doc = PdfDocument::from_bytes(page(pad, marked)).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    ['B', 'A']
        .iter()
        .map(|&first| {
            let c = chars
                .iter()
                .find(|c| c.char == first)
                .unwrap_or_else(|| panic!("no {first:?} among {chars:?}"));
            (c.bbox.x, c.bbox.y, c.font_size)
        })
        .collect()
}

fn assert_placed(got: &[(f32, f32, f32)]) {
    let want = [(100.0, 400.0, 8.0), (100.0, 180.0, 8.0)];
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g.0 - w.0).abs() < 0.5 && (g.1 - w.1).abs() < 0.5 && (g.2 - w.2).abs() < 0.05,
            "{got:?}"
        );
    }
}

#[test]
fn test_a_small_stream_places_both_blocks() {
    assert_placed(&placements(200 * 1024, "/Figure BMC EMC\n"));
}

#[test]
fn test_a_large_stream_without_marked_content_places_both_blocks() {
    assert_placed(&placements(300 * 1024, ""));
}

#[test]
fn test_a_large_stream_places_the_block_after_marked_content() {
    assert_placed(&placements(300 * 1024, "/Figure BMC EMC\n"));
}
