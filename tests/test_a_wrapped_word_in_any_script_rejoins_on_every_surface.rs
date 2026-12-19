//! A word hyphenated at a line end rejoins whatever its script, and the same
//! way in text, Markdown and HTML.
//!
//! The plain-text wrap closer rejoined a word only where both sides of the
//! break were ASCII lowercase, so a Cyrillic wrap and an accented-Latin wrap
//! stayed broken in text while Markdown and HTML rejoined them.

use pdf_oxide::PdfDocument;

/// Two wraps: `обра-` / `зование` in a font whose `/Differences` name the
/// Cyrillic glyphs, and `dé-` / `veloppement` in WinAnsi.
fn document() -> Vec<u8> {
    // 128 а, 129 б, 130 в, 131 е, 132 з, 133 и, 134 н, 135 о, 136 р.
    let content = "BT /F2 11 Tf 72 700 Td (\\207\\201\\210\\200-) Tj 0 -13 Td \
                   (\\204\\207\\202\\200\\206\\205\\203) Tj ET \
                   BT /F1 11 Tf 72 640 Td (Le d\\351-) Tj 0 -13 Td (veloppement durable.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding \
         /BaseEncoding /WinAnsiEncoding /Differences [128 /afii10065 /afii10066 /afii10067 \
         /afii10070 /afii10073 /afii10074 /afii10079 /afii10080 /afii10082] >> >>"
            .to_string(),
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

fn flat(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_cyrillic_and_an_accented_wrap_rejoin_on_every_surface() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", flat(&doc.extract_text(0).unwrap())),
        ("markdown", flat(&doc.to_markdown(0, &opts).unwrap())),
        ("html", flat(&doc.to_html(0, &opts).unwrap())),
    ] {
        assert!(out.contains("образование"), "{surface}: {out}");
        assert!(out.contains("développement"), "{surface}: {out}");
    }
}
