//! Pre-shaped Arabic that the extractor has already put in logical order is
//! not reversed a second time by `extract_text`.
//!
//! Two RTL passes act on a run. The extractor's is geometric: from each
//! glyph's x position it decides whether the content stream drew the run in
//! visual order (glyphs left to right, first letter last — what Word writes)
//! or in logical order (glyphs right to left, first letter first), and
//! reverses only the former, so its spans read logically either way. The
//! `extract_text` assembler's is a code-point heuristic added for an earlier report: a
//! span holding Arabic presentation forms (U+FB50–U+FDFF, U+FE70–U+FEFF)
//! with an interior space and an RTL majority is reversed outright, on the
//! theory that pre-shaped glyphs mean a legacy visual-order producer whose
//! run nobody has reordered yet.
//!
//! Somebody has. A Farsi commodity-listing form from the multilingual
//! benchmark set (`farsi-form-rtl03`) draws pre-shaped Farsi in visual order, one
//! `TJ` per line; the extractor reverses each run to logical order and its
//! spans read correctly, as do `to_markdown` and `to_html`, and pdftotext,
//! MuPDF and pdfium agree — but `extract_text` alone emitted 35 of the
//! page's words reversed (`سروب رد شريذپ` for `پذيرش در بورس`), because
//! the second pass undid what the geometry had settled. A span whose
//! direction the geometry decided now carries that decision, and the
//! code-point pass leaves it alone.
//!
//! The fixture draws six pre-shaped glyphs in one show string, left to
//! right, last letter first — visual order, with a word space between the
//! third and fourth. The extractor's spans must read logically (the
//! premise), and `extract_text` must keep that reading.

use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    // ToUnicode: A..E -> presentation forms of lam, meem, heh, noon, yeh;
    // 0x20 -> space.
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                /CMapName /Custom def 1 begincodespacerange <20> <7E> endcodespacerange\n\
                6 beginbfchar <41> <FEDF> <42> <FEE4> <43> <FEEA> <44> <FEE7> <45> <FEF2> <20> <0020> endbfchar\n\
                endcmap CMapName currentdict /CMap defineresource pop end end\n";
    // Visual order: E D _ C B A drawn left to right is the logical run
    // A B C _ D E read right to left.
    let content = "BT /F1 14 Tf 1 0 0 1 200 700 Tm (ED CBA) Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_vec(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()).into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_logical_order_presentation_forms_keep_their_order_in_extract_text() {
    let doc = PdfDocument::from_bytes(document()).expect("parses");
    let spans = doc.extract_spans(0).expect("spans");
    let span_text: String = spans.iter().map(|s| s.text.as_str()).collect();
    // Premise: the extractor's own geometric pass reads the run logically —
    // the presentation forms in code order, lam first.
    assert!(
        span_text.starts_with('\u{FEDF}') || span_text.starts_with('\u{0644}'),
        "the spans carry the run in logical order; got {span_text:?}"
    );
    let text = doc.extract_text(0).expect("extract");
    let logical = [
        "\u{0644}\u{0645}\u{0647} \u{0646}\u{064A}",
        "\u{FEDF}\u{FEE4}\u{FEEA} \u{FEE7}\u{FEF2}",
    ];
    let reversed = [
        "\u{064A}\u{0646} \u{0647}\u{0645}\u{0644}",
        "\u{FEF2}\u{FEE7} \u{FEEA}\u{FEE4}\u{FEDF}",
    ];
    assert!(
        logical.iter().any(|l| text.contains(l)),
        "extract_text must keep the logical order the geometry established; got {text:?}"
    );
    assert!(
        !reversed.iter().any(|r| text.contains(r)),
        "the code-point pass reversed a run the geometry had already settled; got {text:?}"
    );
}
