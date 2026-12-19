//! A drop cap two lines tall begins its paragraph's first line, and the two
//! lines beside it stay apart and in order.
//!
//! A paragraph opens with an initial about two lines tall, set on the second
//! line's baseline; the first line runs beside the initial's top. The first
//! line was the only run raised above the initial's baseline that it could
//! be a script of, so it was snapped onto that baseline as one: both lines
//! then stood on one row and were read interleaved (`Pficult … roducing …
//! a dif`). Drawn initial first, then the line on its baseline, then the
//! line beside its top, as the page this reproduces is. A run many times the initial's width is a line of text beside it,
//! not a script, which is a glyph or two wide; such lines keep their
//! baselines, and the initial is read at the start of the topmost of them.
//!
//! The page: a 32 pt `P` at (58, 644); `roducing nanoporous metals has been
//! a dif-` at 11 pt from (77.2, 658); `ficult and, depending on the type of
//! metal,` from (77.2, 644); a third line from (60, 630).

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // The initial and the line on its baseline are drawn first, the line
    // beside its top after them.
    let content = "BT /F1 32 Tf 1 0 0 1 58 644 Tm (P) Tj ET\n\
                   BT /F1 11 Tf 1 0 0 1 77.2 644 Tm (ficult and, depending on the type of metal,) Tj ET\n\
                   BT /F1 11 Tf 1 0 0 1 77.2 658 Tm (roducing nanoporous metals has been a dif-) Tj ET\n\
                   BT /F1 11 Tf 1 0 0 1 60 630 Tm (an elusive task for many years now.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_a_drop_cap_two_lines_tall_begins_its_first_line() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        assert!(
            out.contains("Producing nanoporous"),
            "{surface}: the initial begins line one: {out}"
        );
        let first = out.find("Producing").unwrap_or(usize::MAX);
        let second = out.find("ficult and").unwrap_or(0);
        assert!(first < second, "{surface}: the lines in order: {out}");
        assert!(!out.contains("Pficult"), "{surface}: {out}");
    }
}
