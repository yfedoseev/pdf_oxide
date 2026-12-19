//! A text field's decimal value is not split at its point because the
//! field's box is wider than the digits.
//!
//! `push_span_text` splits a span like `1.10` into `1 10` when the span's
//! box is wider than its glyphs by an em or more — the shape of a score
//! grid whose producer sets integer and fraction in adjacent columns as one
//! `Tj`. It judged that from the box alone when the span carried no
//! glyph advances, and a form field's span carries none: its box is the
//! widget's `/Rect` (§12.5.2), which says how big the field is, not how
//! wide its value is. A 52 pt field holding `5.25` at 12 pt is 28 pt wider
//! than four glyphs, and a form in a public test suite read `5 25` where the
//! page shows `5,25` and every reference engine reads it so. Without
//! measured advances there is no inflation to measure; the rule needs them.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] /DA (/Helv 12 Tf 0 g) \
           /DR << /Font << /Helv 6 0 R >> >> >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 6 0 R >> >> /Annots [5 0 R] >>"
            .to_vec(),
        {
            let content = b"BT /F1 12 Tf 1 0 0 1 72 700 Tm (Amount) Tj ET\n";
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat()
        },
        // A 52 pt wide text field whose value is a decimal, as UTF-16 with a
        // byte-order mark, as the producer wrote it.
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (amount) /F 4 \
           /Rect [226.756 167.877 279.108 185.791] /DA (/Helv 12 Tf 0 g) \
           /V <FEFF0035002E00320035> >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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
fn test_the_value_keeps_its_point() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains("5.25"),
        "the field's value is 5.25, not split by the width of its box:\n{text:?}"
    );
    assert!(!text.contains("5 25"), "{text:?}");
}
