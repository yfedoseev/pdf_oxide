//! A push button's caption is read when `/MK` is an indirect reference.
//!
//! A push button's caption is `/MK /CA` (ISO 32000-1 §12.5.6.19), and any
//! value may be written as an indirect object (§7.3.10). The caption was
//! read only from a direct `/MK` dictionary, so a button whose `/MK` is a
//! reference — "Submit", "Print" — lost its label from the extracted text.

use pdf_oxide::PdfDocument;

fn form(mk: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>".to_string(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /Ff 65536 /T (submit) \
             /Rect [72 700 172 730] /MK {mk} >>"
        ),
        "<< /CA (Submit) >>".to_string(),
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

fn text(mk: &str) -> String {
    let doc = PdfDocument::from_bytes(form(mk)).expect("open");
    doc.extract_text(0).expect("text")
}

#[test]
fn test_an_indirect_mk_gives_the_caption() {
    assert!(text("5 0 R").contains("Submit"));
}

#[test]
fn test_a_direct_mk_gives_the_caption() {
    // **The control.**
    assert!(text("<< /CA (Submit) >>").contains("Submit"));
}
