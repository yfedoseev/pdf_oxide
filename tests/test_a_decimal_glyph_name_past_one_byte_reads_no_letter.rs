//! A font's `/Differences` may name glyphs by number. A name a simple font's
//! one-byte code can be (`/65`) is read as that code; a longer one (`/3001`,
//! `/4100`) is no code of the font, and read as one it became a letter of an
//! unrelated script in the middle of the text. Such a glyph reads as no
//! letter, and its neighbours read as before.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn page() -> Vec<u8> {
    // Code 20 is drawn between two words, code 32 after a word, code 1 is /65.
    let content = "BT /F1 12 Tf 72 700 Td (Plain words\\024more words\\001 and a mark) Tj \
                   0 -20 Td (closing line\\040here) Tj ET\n";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding \
           /Differences [1 /65 20 /3001 32 /4100] >> >>"
            .to_vec(),
    ])
}

#[test]
fn test_a_decimal_glyph_name_past_one_byte_reads_no_letter() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let outputs = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ];
    for (surface, out) in outputs {
        assert!(
            !out.chars().any(|c| c as u32 > 0xFF),
            "{surface}: a number past one byte names no letter: {out:?}"
        );
        assert!(out.contains("wordsA"), "{surface}: /65 is still A: {out:?}");
        assert!(out.contains("Plain words"), "{surface}: {out:?}");
    }
}
