//! A line set with character spacing `Tc` that its producer cancels glyph by
//! glyph with `TJ` numbers, leaving the spacing standing only where a word
//! ends: each such gap is a space, including one that falls a rounding hair
//! short of the space glyph's own advance. Invented text.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // Helvetica's space is 278 thousandths of an em. Tc is 0.275 em; a tight
    // pair is cancelled by 274.9; `do` and `na` keep the whole 275, and the
    // pair `s`/`A` keeps 271 (an offset of 4), within rounding of a space.
    let tj = "[(S)274.9(i)274.9(g)274.9(n)274.9(e)274.9(do)274.9(na)274.9(s)4(A)274.9(L)274.9(I)274.9(C)274.9(E)]TJ";
    let content = format!(
        "BT /F1 1 Tf 10 0 0 10 72 700 Tm .275 Tc {tj} ET\n\
         BT /F1 10 Tf 72 680 Td (the quiet river bends past the old mill) Tj ET"
    );
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

#[test]
fn test_word_gaps_made_by_character_spacing_within_rounding_of_a_space_are_spaces() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Signed on as ALICE"), "each word gap is a space: {text}");
}
