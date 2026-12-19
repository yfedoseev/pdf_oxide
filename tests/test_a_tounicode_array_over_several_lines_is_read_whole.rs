//! A ToUnicode `bfrange` whose destination array stands over several lines
//! maps every code it covers.
//!
//! ISO 32000-1:2008 §9.10.3: a `bfrange` entry may map its codes through an
//! array of strings, one per code. A CMap is a PostScript program, so a line
//! break inside the array is white space like any other: the array is one
//! entry however it is laid out.
//!
//! The page: Helvetica with a ToUnicode CMap mapping codes 0x10-0x12 through
//! `[` / `<0041>` / `<00660069>` / `<0043>` / `]`, each on a line of its own,
//! and the string `<101112>`.
//! Expected: the text is `AfiC`.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
                /CMapName /Sample-UCS def\n/CMapType 2 def\n\
                1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
                1 beginbfrange\n<10> <12> [\n<0041>\n<00660069>\n<0043>\n]\nendbfrange\n\
                endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend";
    let content = "BT /F1 12 Tf 72 700 Td <101112> Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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
fn test_a_tounicode_array_over_several_lines_is_read_whole() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text: String = doc
        .extract_text(0)
        .expect("text")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert_eq!(text, "AfiC");
}
