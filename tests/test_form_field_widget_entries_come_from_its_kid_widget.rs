//! A field whose widget is a kid reports that widget's rectangle, border and
//! appearance characteristics.
//!
//! ISO 32000-1 §12.7.3.1: a field and its widget may be one dictionary, or
//! the field may hold its widgets as `/Kids`. `/Rect`, `/MK` and `/BS` are
//! widget entries (Tables 168, 189). Form extraction read them from the
//! field dictionary only, so a field whose widget is a kid had no bounds,
//! border style or appearance characteristics.

use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 6 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [5 0 R 6 0 R] >>",
        "<< /FT /Tx /T (addr) /V (Main St) /Kids [5 0 R] >>",
        "<< /Parent 4 0 R /Type /Annot /Subtype /Widget /Rect [10 50 100 70] \
         /MK << /BG [1 1 0] >> /BS << /W 2 >> >>",
        "<< /FT /Tx /T (name) /Type /Annot /Subtype /Widget /Rect [10 10 100 30] \
         /MK << /BC [0 0 1] >> >>",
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
fn test_kid_widget_entries_are_reported() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let fields = FormExtractor::extract_fields(&doc).unwrap();
    let addr = fields.iter().find(|f| f.full_name == "addr").unwrap();
    assert_eq!(addr.bounds, Some([10.0, 50.0, 100.0, 70.0]));
    assert_eq!(
        addr.appearance_chars
            .as_ref()
            .and_then(|m| m.background_color),
        Some([1.0, 1.0, 0.0])
    );
    assert_eq!(addr.border_style.as_ref().map(|b| b.width), Some(2.0));
}

/// **The control.** A field that is its own widget reads its own entries.
#[test]
fn test_merged_field_entries_are_reported() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let fields = FormExtractor::extract_fields(&doc).unwrap();
    let name = fields.iter().find(|f| f.full_name == "name").unwrap();
    assert_eq!(name.bounds, Some([10.0, 10.0, 100.0, 30.0]));
    assert_eq!(
        name.appearance_chars.as_ref().and_then(|m| m.border_color),
        Some([0.0, 0.0, 1.0])
    );
}
