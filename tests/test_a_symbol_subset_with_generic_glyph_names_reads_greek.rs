//! A subset of the Symbol font that names each glyph for the code it had
//! (`/c87`) reads its codes in Symbol's built-in encoding: a datasheet's
//! `2.4 kΩ` stays `kΩ`, and does not become the Latin `kW` the WinAnsi base
//! gives the same code.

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

/// Text in Helvetica followed by two codes of a Symbol subset.
fn page(symbol_base_font: &str, glyph_names: bool) -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (2.4 k) Tj /F2 12 Tf (W) Tj (a) Tj ET\n";
    let differences = if glyph_names {
        "/Differences [87 /c87 97 /c97]"
    } else {
        ""
    };
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{symbol_base_font} /FirstChar 87 \
             /LastChar 97 /Widths [768 {}549] /FontDescriptor 7 0 R \
             /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding {differences} >> >>",
            "0 ".repeat(9)
        )
        .into_bytes(),
        format!(
            "<< /Type /FontDescriptor /FontName /{symbol_base_font} /Flags 4 \
             /FontBBox [0 0 742 678] /ItalicAngle 0 /Ascent 678 /Descent 0 /CapHeight 678 \
             /StemV 111 >>"
        )
        .into_bytes(),
    ])
}

fn text(symbol_base_font: &str, glyph_names: bool) -> String {
    let doc = PdfDocument::from_bytes(page(symbol_base_font, glyph_names)).expect("open");
    doc.extract_text(0).unwrap_or_default().trim().to_string()
}

#[test]
fn test_a_symbol_subset_named_by_code_reads_its_greek_letters() {
    let got = text("ABCDEF+SymbolMT", true);
    assert!(
        got.contains('Ω') && got.contains('α'),
        "Symbol's codes 87 and 97 are Ω and α; got {got:?}"
    );
    assert!(!got.contains('W'), "the Latin W is not what the code draws; got {got:?}");
}

#[test]
fn test_a_font_that_only_has_symbol_in_its_name_keeps_its_base_encoding() {
    let got = text("ABCDEF+Geosymbol", true);
    assert!(!got.contains('Ω'), "only Adobe Symbol reads its codes as Greek; got {got:?}");
}
