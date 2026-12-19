//! Removing a form field the document already had takes it out of the
//! saved file.
//!
//! ISO 32000-1 §12.7.2 and §12.7.3.1: a field is in the form when
//! `/AcroForm /Fields` (or an ancestor's `/Kids`) reaches it, and its widget
//! is on the page when the page's `/Annots` lists it. `remove_form_field`
//! only recorded the name: the editor's own getters stopped reporting the
//! field, but the full save copied `/Fields` and `/Annots` back unchanged
//! and the incremental save dropped the change, so the field came back on
//! reopen.

use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

/// One page with text fields `old` and `keep` (each a merged field and
/// widget), and a field `group` whose kid `group.child` is a widget; the
/// form dictionary is inline when `inline_form` is set.
fn pdf(inline_form: bool) -> Vec<u8> {
    let form = "<< /Fields [4 0 R 5 0 R 6 0 R] /DA (/Helv 0 Tf 0 g) >>";
    let catalog = if inline_form {
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm {form} >>")
    } else {
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 8 0 R >>".to_string()
    };
    let objects = [
        catalog,
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R 5 0 R 7 0 R] >>"
            .to_string(),
        "<< /FT /Tx /T (old) /V (Old value) /Type /Annot /Subtype /Widget \
         /Rect [10 10 100 30] /P 3 0 R >>"
            .to_string(),
        "<< /FT /Tx /T (keep) /V (Kept value) /Type /Annot /Subtype /Widget \
         /Rect [10 50 100 70] /P 3 0 R >>"
            .to_string(),
        "<< /FT /Tx /T (group) /Kids [7 0 R] >>".to_string(),
        "<< /T (child) /Parent 6 0 R /V (Child value) /Type /Annot /Subtype /Widget \
         /Rect [10 90 100 110] /P 3 0 R >>"
            .to_string(),
        form.to_string(),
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

/// The field names and widget count of a saved file.
fn reopened(bytes: Vec<u8>) -> (Vec<String>, usize) {
    let mut editor = DocumentEditor::from_bytes(bytes.clone()).unwrap();
    let mut names: Vec<String> = editor
        .get_form_fields()
        .unwrap()
        .iter()
        .map(|f| f.name().to_string())
        .collect();
    names.sort();
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let widgets = doc
        .get_annotations(0)
        .unwrap()
        .iter()
        .filter(|a| a.subtype.as_deref() == Some("Widget"))
        .count();
    (names, widgets)
}

/// The saved file. An incremental save appends to the file the editor was
/// opened from, so the editor works on a temporary copy.
fn edit_and_save(source: Vec<u8>, field: &str, incremental: bool) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.pdf");
    std::fs::write(&input, source).unwrap();
    let mut editor = DocumentEditor::open(&input).unwrap();
    editor.remove_form_field(field).unwrap();
    if incremental {
        let output = dir.path().join("out.pdf");
        editor
            .save_with_options(&output, SaveOptions::incremental())
            .unwrap();
        std::fs::read(&output).unwrap()
    } else {
        editor.save_to_bytes().unwrap()
    }
}

#[test]
fn test_removed_field_is_gone_after_save() {
    for inline_form in [false, true] {
        for incremental in [false, true] {
            let (names, widgets) = reopened(edit_and_save(pdf(inline_form), "old", incremental));
            let case = format!("inline {inline_form}, incremental {incremental}");
            let expected = ["group", "group.child", "keep"].map(String::from).to_vec();
            assert_eq!(names, expected, "{case}");
            assert_eq!(widgets, 2, "{case}");
        }
    }
}

#[test]
fn test_removed_kid_takes_its_emptied_parent_out() {
    for incremental in [false, true] {
        let (names, widgets) = reopened(edit_and_save(pdf(false), "group.child", incremental));
        assert_eq!(names, vec!["keep".to_string(), "old".to_string()], "incremental {incremental}");
        assert_eq!(widgets, 2, "incremental {incremental}");
    }
}
