//! A footnote whose number is set small and raised in the same text object as
//! its first line, a word space to the left of it, reads `1 Preliminary …`:
//! the number is the footnote's label, not a prefix of its first word. A
//! marker that touches the run after it (`^142.56`) still leads that run.
//!
//! ISO 32000-1:2008 §9.4.4: the gap between the two runs is the displacement
//! the text matrices set; a word space or more separates two words.

use pdf_oxide::PdfDocument;

fn page(font: &str) -> Vec<u8> {
    let content = "BT /F1 10 Tf 52 700 Td (Body text of the page ends here.) Tj ET\n\
                   BT /F1 1 Tf 0 Tw 5.446 0 0 4.55 52 393.9147 Tm (1) Tj\n\
                   7 0 0 7 56.168 392.1 Tm (Preliminary report of the incident) Tj\n\
                   -1.595 -1.143 Td (and the final report that followed it.) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{font} /Encoding /WinAnsiEncoding >>"),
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

#[test]
fn test_the_footnote_number_and_its_first_word_are_two_words() {
    for font in ["Times-Roman", "Helvetica"] {
        let doc = PdfDocument::from_bytes(page(font)).unwrap();
        let opts = Default::default();
        for (surface, out) in [
            ("text", doc.extract_text(0).unwrap()),
            ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ] {
            assert!(!out.contains("1Preliminary"), "{font} {surface}: {out}");
            assert!(out.contains("Preliminary report"), "{font} {surface}: {out}");
        }
    }
}
