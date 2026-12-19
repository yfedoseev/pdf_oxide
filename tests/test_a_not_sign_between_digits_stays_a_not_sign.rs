//! A NOT SIGN between digits is a NOT SIGN, whatever the font is called.
//!
//! A code whose glyph name is `logicalnot` maps to U+00AC (ISO 32000-1
//! §9.10.2, through the Adobe Glyph List). Extraction rewrote it to a full
//! stop when it stood between ASCII digits and the font's name began with
//! `cm` or contained `symbol`, so Adobe Symbol's `1¬00` came out `1.00`.
//! The page draws `1¬00` three times: in the standard Symbol font (its
//! built-in encoding names code 0xD8 `logicalnot`), and in faces named
//! `CMR10` and `NotoSansSymbols` whose `/Differences` name that code so.
//! Expected: every line reads `1¬00`.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (1\\33000) Tj ET\n\
                   BT /F2 12 Tf 72 680 Td (1\\33000) Tj ET\n\
                   BT /F3 12 Tf 72 660 Td (1\\33000) Tj ET\n";
    let named = |name: &str| {
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{name} /Encoding << /Type /Encoding \
             /BaseEncoding /WinAnsiEncoding /Differences [216 /logicalnot] >> >>"
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>".to_string(),
        named("CMR10"),
        named("NotoSansSymbols"),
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
fn test_a_not_sign_between_digits_is_kept_in_every_face() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines, ["1\u{00AC}00"; 3], "{text:?}");
}
