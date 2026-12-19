//! An overlay mark drawn a word space after a symbol is set on the glyph
//! after it, not folded into the symbol.
//!
//! TeX's `\not=` draws a zero-width long-solidus overlay (U+0338) at the `=`
//! it negates; before it, the norm bars `∥` close a word space earlier. A
//! combining mark was read as continuing the cluster before it whatever the
//! gap, so the gap was dropped and the slash composed with the bars into
//! `∦` (not parallel), reading `∦=` for `∥ ≠`.

use pdf_oxide::PdfDocument;

/// `the norm `, then `∥` and the overlay in a font mapped through ToUnicode
/// (the overlay a word space on, zero width), then `= 0 holds` at the
/// overlay's origin.
fn pdf() -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def\n\
                1 begincodespacerange <00> <FF> endcodespacerange\n\
                2 beginbfchar <61> <2225> <63> <0338> endbfchar\n\
                endcmap CMapName currentdict /CMap defineresource pop end end";
    let content = "BT /F1 10 Tf 1 0 0 1 72 600 Tm (the norm ) Tj ET \
                   BT /F2 10 Tf 1 0 0 1 123.78 600 Tm [(a) -222 (c)] TJ ET \
                   BT /F1 10 Tf 1 0 0 1 131 600 Tm (= 0 holds) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol /FirstChar 97 /LastChar 99 \
         /Widths [500 222 0] /ToUnicode 7 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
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
fn test_an_overlay_after_a_symbol_is_set_on_the_glyph_after_it() {
    let text = PdfDocument::from_bytes(pdf())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(!text.contains('\u{2226}'), "the bars and the slash fold into ∦: {text}");
    assert!(text.contains('\u{2225}'), "the bars stay: {text}");
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("\u{2225} \u{0338}=") || flat.contains("\u{2225} \u{2260}"),
        "the slash stays, set on the `=` a space after the bars: {text}"
    );
}
