//! A line of body text drawn as two separately placed pieces, the second
//! starting 1.1 pt (about 0.14 em) after the first ends, reads with a word
//! space between them: a gap of that width between two text objects is a
//! word break, not a seam inside a word. Invented text.

use pdf_oxide::PdfDocument;

/// First piece in 7.656 pt Helvetica at x 67.44 ending after `any other`;
/// the second, `duties with regard`, placed 1.1 pt after its end on the same
/// baseline (435.67).
fn page() -> Vec<u8> {
    let first = "arising from the guide. This sheet does not give you any permits, \
                 any written design permits or any other";
    // Helvetica widths of `first` at 7.656 pt sum to 353.18 pt.
    let x2 = 67.44 + 353.18 + 1.10;
    let content = format!(
        "BT /F1 7.656 Tf 1 0 0 1 67.44 435.67 Tm ({first}) Tj ET\n\
         BT /F1 7.656 Tf 1 0 0 1 {x2:.2} 435.67 Tm (duties with regard) Tj ET\n"
    );
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(page()).expect("open")
}

#[test]
#[ignore = "open: two pieces of a line 0.14 em apart are glued into one word"]
fn test_a_line_drawn_in_two_pieces_keeps_its_word_gap_in_text() {
    let t = doc().extract_text(0).expect("text");
    assert!(t.contains("any other duties with regard"), "{t:?}");
}

#[test]
#[ignore = "open: two pieces of a line 0.14 em apart are glued into one word"]
fn test_a_line_drawn_in_two_pieces_keeps_its_word_gap_in_markdown() {
    let md = doc()
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("any other duties with regard"), "{md:?}");
}

/// Both pieces read on the one line; this guards it.
#[test]
fn test_a_line_drawn_in_two_pieces_reads_both_pieces() {
    let t = doc().extract_text(0).expect("text");
    assert!(t.contains("any permits") && t.contains("with regard"), "{t:?}");
}
