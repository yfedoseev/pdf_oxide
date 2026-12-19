//! A word drawn as two runs, `relev` and `ant`, with a small blank run drawn
//! over the first run's last glyph and the second run going on from the
//! first's end on its baseline: the blank lies under the word and splits it
//! nowhere. Read as a space it gave `relev ant`. A word's last glyph drawn
//! with one blank over it and a second blank after it, the next word going
//! on from there: one word space, not two. Invented text.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    build(
        "BT /F1 8.97 Tf 1 0 0 1 148.56 499.8 Tm (the effect on its host is relev) Tj ET\n\
             BT /F2 6.38 Tf 1 0 0 1 245.40 499.8 Tm ( ) Tj ET\n\
             BT /F1 8.97 Tf 1 0 0 1 249.50 499.8 Tm (ant to the study) Tj ET\n",
    )
}

/// `move` ends at 158.58; a 6.38 pt blank at 154.71 lies over its `e`, a
/// second at 158.58 follows it, and `to the disk` starts at 160.84.
fn two_blanks_page() -> Vec<u8> {
    build(
        "BT /F1 8.97 Tf 1 0 0 1 40 708.02 Tm (the material in the ring can move) Tj ET\n\
           BT /F2 6.38 Tf 1 0 0 1 154.71 708.02 Tm ( ) Tj ET\n\
           BT /F2 6.38 Tf 1 0 0 1 158.58 708.02 Tm ( ) Tj ET\n\
           BT /F1 8.97 Tf 1 0 0 1 160.84 708.02 Tm (to the disk) Tj ET\n",
    )
}

fn build(c: &str) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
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

#[test]
fn test_a_blank_over_a_words_last_glyph_before_its_rest_splits_nothing() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("is relevant to the"), "{text:?}");
    let opts = pdf_oxide::converters::ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    assert!(md.contains("is relevant to the"), "{md:?}");
    let html = doc.to_html(0, &opts).expect("html");
    assert!(html.contains("is relevant to the"), "{html:?}");
}

#[test]
fn test_a_blank_over_a_words_last_glyph_and_one_after_it_make_one_space() {
    let doc = PdfDocument::from_bytes(two_blanks_page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("can move to the disk"), "{text:?}");
    let opts = pdf_oxide::converters::ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    assert!(md.contains("can move to the disk"), "{md:?}");
    let html = doc.to_html(0, &opts).expect("html");
    let plain = html.replace("<strong>", "").replace("</strong>", "");
    assert!(!plain.contains("move  to"), "{html:?}");
}
