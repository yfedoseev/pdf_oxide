use super::*;

/// One page with a signature field that has no appearance to flatten.
fn form_whose_flattening_warns() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Field) /F 4 /P 3 0 R \
         /Rect [10 10 100 30] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A conversion that changes the document it is given.
fn rewritten(document: &mut PdfDocument) -> Result<()> {
    let mut bytes = document.source_bytes()?.to_vec();
    bytes.extend_from_slice(b"% converted\n");
    *document = PdfDocument::from_bytes(bytes)?;
    Ok(())
}

#[test]
fn test_a_conversion_that_fails_leaves_the_editor_as_it_was() {
    let mut editor = DocumentEditor::from_bytes(form_whose_flattening_warns()).unwrap();
    editor.set_title("Edited");
    let failed: Result<()> = editor.convert_edited(|document| {
        rewritten(document)?;
        Err(Error::InvalidOperation("refused".to_string()))
    });
    assert!(failed.is_err());
    assert!(editor.is_modified());
    let saved = editor.save_to_bytes().unwrap();
    assert!(saved.windows(6).any(|w| w == b"Edited"));
    assert!(!saved.windows(11).any(|w| w == b"% converted"));
}

#[test]
fn test_a_conversion_with_nothing_to_change_leaves_the_editor_as_it_was() {
    let mut editor = DocumentEditor::from_bytes(form_whose_flattening_warns()).unwrap();
    let source = editor.source.source_bytes().unwrap();
    editor.convert_edited(|_| Ok(())).unwrap();
    assert!(!editor.is_modified());
    assert_eq!(editor.source.source_bytes().unwrap(), source);

    editor.set_title("Edited");
    editor.convert_edited(|_| Ok(())).unwrap();
    assert!(editor.is_modified());
    assert_eq!(editor.source.source_bytes().unwrap(), source);
}

#[test]
fn test_a_save_after_a_conversion_reports_what_the_edits_before_it_did() {
    let warned = {
        let mut editor = DocumentEditor::from_bytes(form_whose_flattening_warns()).unwrap();
        editor.flatten_forms().unwrap();
        editor.save_to_bytes().unwrap();
        editor.flatten_warnings().to_vec()
    };
    assert_eq!(warned.len(), 1, "{warned:?}");

    let mut editor = DocumentEditor::from_bytes(form_whose_flattening_warns()).unwrap();
    editor.flatten_forms().unwrap();
    editor.convert_edited(rewritten).unwrap();
    assert!(editor.is_modified());
    assert_eq!(editor.flatten_warnings(), warned);
    editor.save_to_bytes().unwrap();
    assert_eq!(editor.flatten_warnings(), warned);
}
