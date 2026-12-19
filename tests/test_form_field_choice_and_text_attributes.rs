//! A field's choice options, mapping name and rich-text value are read.
//!
//! Table 231: a choice field's /Opt lists its options, each a text string or
//! an [export, display] pair; /TI is the first visible option and /I the
//! selected indices. Table 220: /TM is the field's mapping name for export.
//! §12.7.3.4, Table 222: /RV is a rich-text (XHTML) value and /DS its default
//! style. None was read; the widget path kept only the export half of /Opt.

use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R 5 0 R] >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Ch /T (size) /TM (shirt_size) /Rect [10 10 110 30] \
         /Opt [[(s) (Small)] [(m) (Medium)] (Large)] /TI 1 /I [1 2] /V [(m) (Large)] /Ff 2097152 >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (note) /Rect [10 40 110 60] /V (plain) \
         /RV (<body><p>rich</p></body>) /DS (font: 12pt Helvetica) >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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
fn test_a_choice_fields_options_and_selection_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let fields = FormExtractor::extract_fields(&doc).unwrap();
    let size = fields
        .iter()
        .find(|f| f.name == "size")
        .expect("size field");
    let opts: Vec<(&str, &str)> = size
        .options
        .iter()
        .map(|o| (o.export.as_str(), o.display.as_str()))
        .collect();
    assert_eq!(opts, [("s", "Small"), ("m", "Medium"), ("Large", "Large")]);
    assert_eq!(size.top_index, Some(1));
    assert_eq!(size.selected_indices, [1, 2]);
    assert_eq!(size.mapping_name.as_deref(), Some("shirt_size"));
}

#[test]
fn test_a_text_fields_rich_value_and_default_style_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let fields = FormExtractor::extract_fields(&doc).unwrap();
    let note = fields
        .iter()
        .find(|f| f.name == "note")
        .expect("note field");
    assert_eq!(note.rich_value.as_deref(), Some("<body><p>rich</p></body>"));
    assert_eq!(note.default_style.as_deref(), Some("font: 12pt Helvetica"));
    assert!(note.options.is_empty() && note.mapping_name.is_none());
}
