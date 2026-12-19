//! The PPTX and XLSX layout writers rejoin a word hyphenated at a line end and
//! leave two cells that merely sit side by side alone.
//!
//! The writers used to carry private copies of the merge that joined `x-` to a
//! neighbouring `y` on the same line. Checked through the whole path: a PDF with
//! a wrapped word and two adjacent cells, written as PPTX and as XLSX, read back
//! as text.

// Office conversion needs the `office` feature (on by default).
#![cfg(feature = "office")]

use pdf_oxide::converters::OfficeConverter;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "BT /F1 12 Tf 72 700 Td (A word captur-) Tj ET\n\
                   BT /F1 12 Tf 72 686 Td (ing the idea.) Tj ET\n\
                   BT /F1 12 Tf 72 640 Td (x-) Tj ET\n\
                   BT /F1 12 Tf 160 640 Td (y) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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

fn text_after(bytes: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(bytes).expect("the converted file reopens as a PDF");
    doc.extract_text(0).expect("text")
}

#[test]
fn test_pptx_rejoins_a_wrapped_word_and_keeps_adjacent_cells_apart() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let pptx = doc.to_pptx_bytes().expect("pptx");
    let text = text_after(
        OfficeConverter::new()
            .convert_pptx_bytes(&pptx)
            .expect("pptx to pdf"),
    );
    assert!(text.contains("capturing"), "the wrapped word is rejoined: {text:?}");
    assert!(!text.contains("xy"), "side-by-side cells are not one word: {text:?}");
}

#[test]
fn test_xlsx_rejoins_a_wrapped_word_and_keeps_adjacent_cells_apart() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let xlsx = doc.to_xlsx_bytes().expect("xlsx");
    let text = text_after(
        OfficeConverter::new()
            .convert_xlsx_bytes(&xlsx)
            .expect("xlsx to pdf"),
    );
    assert!(text.contains("capturing"), "the wrapped word is rejoined: {text:?}");
    assert!(!text.contains("xy"), "side-by-side cells are not one word: {text:?}");
}
