//! A ToUnicode destination longer than one surrogate pair keeps its text.
//!
//! A ToUnicode destination is UTF-16BE (ISO 32000-1 §9.10.3), and one code
//! may map to several scalars. A destination of more than eight hex digits
//! was read four digits at a time, each as a scalar of its own: the halves of
//! a surrogate pair are not scalars, so they were dropped, and a destination
//! made only of pairs mapped to nothing. A sequential `bfrange` with such a
//! destination overflowed a `u32` and lost the whole line. The glyphs
//! vanished from the extracted text.

use pdf_oxide::PdfDocument;

fn document(cmap_body: &str, shown: &str) -> Vec<u8> {
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n\
         {cmap_body}\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let content = format!("BT /F1 12 Tf 72 700 Td <{shown}> Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len() + 1),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn text(cmap_body: &str, shown: &str) -> String {
    let doc = PdfDocument::from_bytes(document(cmap_body, shown)).expect("open");
    doc.extract_text(0).expect("text").trim().to_string()
}

#[test]
fn test_bfchar_destination_of_two_surrogate_pairs() {
    // U+1D434 twice: MATHEMATICAL ITALIC CAPITAL A.
    let t = text("1 beginbfchar <01> <D835DC34D835DC34> endbfchar", "01");
    assert_eq!(t, "\u{1D434}\u{1D434}");
}

#[test]
fn test_bfrange_array_destination_of_two_surrogate_pairs() {
    let t = text("1 beginbfrange <01> <01> [<D835DC35D835DC35>] endbfrange", "01");
    assert_eq!(t, "\u{1D435}\u{1D435}");
}

#[test]
fn test_bfrange_sequential_destination_longer_than_a_pair() {
    // The last scalar of the destination is the one that counts up.
    let t = text("1 beginbfrange <01> <02> <D835DC360041> endbfrange", "0102");
    assert_eq!(t, "\u{1D436}A\u{1D436}B");
}

#[test]
fn test_bmp_ligature_destinations_are_unchanged() {
    // **The control.** Three BMP scalars, as a ligature maps.
    let t = text("1 beginbfchar <01> <00660066006C> endbfchar", "01");
    assert_eq!(t, "ffl");
}
