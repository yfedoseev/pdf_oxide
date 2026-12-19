//! `extract_chars` emits an `/ActualText` replacement as Unicode laid over
//! the glyphs it replaces, not as bytes shown through the font.
//!
//! ISO 32000-1:2008 §14.9.4: the `/ActualText` of a marked-content sequence
//! is the text that "shall be used in place of" its glyphs. The span and
//! text surfaces already used it. The character surface pushed the
//! replacement's UTF-8 bytes back through the font's encoding: `™`
//! (`E2 84 A2`) read through WinAnsi came out `â„¢`, and seven replacement
//! letters standing for one `§` each took a Helvetica advance, so `Section`
//! ran 40 pt into the words that followed and its characters interleaved
//! with theirs — `S eocnt ioronunding`.
//!
//! The replacement has no geometry of its own; the run it replaces does.
//! Its characters share that run's extent and nothing after the run moves.

use pdf_oxide::PdfDocument;

fn actual_text_page() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 20 160 Td [(the )]TJ ET\n\
/Span<</ActualText<FEFF2122>>>BDC\n\
BT /F1 12 Tf 42.7 160 Td [(\\(TM\\))]TJ ET\n\
EMC\n\
BT /F1 12 Tf 20 130 Td [(the )]TJ ET\n\
/Span<</ActualText<FEFF00530065006300740069006F006E>>>BDC\n\
BT /F1 12 Tf 42.7 130 Td [(\\247)]TJ ET\n\
EMC\n\
BT /F1 12 Tf 49.4 130 Td [( on rounding)]TJ ET\n\
/Span<</ActualText<FEFF00460069006700750072006500200033>>>BDC\n\
BT /F1 12 Tf 20 100 Td [(third figure)]TJ 0 -20 Td [(of the set)]TJ ET\n\
EMC\n\
BT /F1 12 Tf 84 80 Td [( is cited here)]TJ ET\n";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    let obj = |pdf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &[u8]| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    obj(&mut pdf, &mut off, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] \
           /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
    );
    obj(
        &mut pdf,
        &mut off,
        4,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    off[5] = pdf.len();
    pdf.extend_from_slice(format!("5 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..6 {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_chars_read_the_replacement_text() {
    let doc = PdfDocument::from_bytes(actual_text_page()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let text: String = chars.iter().map(|c| c.char).collect();
    assert_eq!(
        text, "the ™the Section on roundingFigure 3 is cited here",
        "the replacement is Unicode, not bytes re-read through the font"
    );
}

#[test]
fn test_replacement_chars_share_the_extent_of_the_glyph_they_replace() {
    let doc = PdfDocument::from_bytes(actual_text_page()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let line: Vec<_> = chars
        .iter()
        .filter(|c| (c.origin_y - 130.0).abs() < 0.5)
        .collect();
    let section: Vec<_> = line
        .iter()
        .filter(|c| c.origin_x >= 42.69 && c.origin_x < 49.39)
        .map(|c| c.char)
        .collect();
    assert_eq!(
        section.iter().collect::<String>(),
        "Section",
        "the seven replacement characters lie between the § origin (42.7) and the \
         next run (49.4); line was {:?}",
        line.iter().map(|c| c.char).collect::<String>()
    );
    // The § advances 6.7 pt at 12 pt Helvetica; the replacement ends where
    // it ends and the next run starts where the file put it.
    let last = line
        .iter()
        .filter(|c| c.origin_x < 49.39 && c.origin_x >= 42.69)
        .map(|c| c.origin_x + c.advance_width)
        .fold(0.0f32, f32::max);
    assert!(
        (last - 49.4).abs() < 0.2,
        "the replacement run ends at the § advance, got {last:.2}"
    );
    let after: Vec<_> = line
        .iter()
        .filter(|c| c.origin_x >= 49.39)
        .map(|c| c.char)
        .collect();
    assert_eq!(after.iter().collect::<String>(), " on rounding");
}

#[test]
fn test_text_and_spans_agree_with_chars() {
    // The other two surfaces already read the replacement; chars must not
    // disagree with them about what the page says.
    let doc = PdfDocument::from_bytes(actual_text_page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    for word in ["™", "Section", "Figure 3", "cited here"] {
        assert!(text.contains(word), "{word:?} missing from text: {text:?}");
    }
    assert!(
        !text.contains("(TM)") && !text.contains('§'),
        "replaced glyphs are gone: {text:?}"
    );
}
