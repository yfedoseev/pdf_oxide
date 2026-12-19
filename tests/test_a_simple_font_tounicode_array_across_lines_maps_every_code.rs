//! A simple font's `/ToUnicode` CMap maps every code when its one `bfrange`
//! carries an array of destinations written over several lines.
//!
//! ISO 32000-1:2008 §9.10.3 allows `srcCode1 srcCode2 [dstString1 …
//! dstStringm]`, and the CMap is PostScript, where a line break is whitespace
//! like any other. Reading the CMap one line at a time dropped the line that
//! opens the array and read each later line of destinations as a range of its
//! own, so every letter came out two codes further on (`A` as `C`).

use pdf_oxide::PdfDocument;

/// One page showing `AHip01 yes` in Helvetica with an identity `/ToUnicode`
/// over codes 0x20–0x7F, written as one `bfrange` whose array either wraps
/// eight destinations to a line or sits on a single line.
fn page(wrapped: bool) -> Vec<u8> {
    let sep = if wrapped { "\n" } else { "" };
    let rows: Vec<String> = (0x20u32..0x80)
        .collect::<Vec<_>>()
        .chunks(8)
        .map(|row| row.iter().map(|c| format!("<{c:04X}>")).collect())
        .collect();
    let cmap = format!(
        "/CIDInit/ProcSet findresource begin\n12 dict begin begincmap\n\
         /CMapName/Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<00><FF>endcodespacerange\n\
         1 beginbfrange\n<20><7F>[{sep}{}]endbfrange\n\
         endcmap\nCMapName currentdict /CMap defineresource pop end end\n",
        rows.join(sep)
    );
    let content = "BT /F0 24 Tf 72 700 Td (AHip01 yes) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}endstream", cmap.len()),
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
fn test_a_wrapped_destination_array_maps_every_code() {
    let doc = PdfDocument::from_bytes(page(true)).unwrap();
    assert_eq!(doc.extract_text(0).unwrap().trim(), "AHip01 yes");
}

#[test]
fn test_the_same_array_on_one_line_maps_every_code() {
    let doc = PdfDocument::from_bytes(page(false)).unwrap();
    assert_eq!(doc.extract_text(0).unwrap().trim(), "AHip01 yes");
}
