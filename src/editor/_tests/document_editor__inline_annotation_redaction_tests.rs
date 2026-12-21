use super::*;

/// A page showing a word, with two annotations written inline in its
/// `/Annots` (a FreeText note over the word, whose appearance stream 6
/// draws its own text, and a Link far below it) and an indirect Stamp (5)
/// far below too. With `indirect_array` the page names its `/Annots` array
/// as object 8 instead of writing it in the page.
fn editor(indirect_array: bool) -> DocumentEditor {
    let content = b"BT /F1 12 Tf 72 720 Td (Public) Tj ET";
    let appearance = b"BT /F1 9 Tf 2 2 Td (marker inside the note) Tj ET";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        if indirect_array {
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                  /Resources << /Font << /F1 7 0 R >> >> /Annots 8 0 R >>"
                .to_vec()
        } else {
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> \
              /Annots [<< /Type /Annot /Subtype /FreeText /Rect [60 700 200 740] /P 3 0 R \
              /Contents (words of the note) /DA (/F1 9 Tf 0 g) /AP << /N 6 0 R >> >> \
              5 0 R << /Type /Annot /Subtype /Link /Rect [72 100 272 130] /Border [0 0 0] \
              /A << /S /URI /URI (https://example.com/) >> >>] >>"
                .to_vec()
        },
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Annot /Subtype /Stamp /Rect [72 400 172 450] /P 3 0 R >>".to_vec(),
        [
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 140 40] \
                     /Resources << /Font << /F1 7 0 R >> >> /Length {} >>\nstream\n",
                appearance.len()
            )
            .into_bytes(),
            appearance.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    if indirect_array {
        objects.push(
            b"[<< /Type /Annot /Subtype /FreeText /Rect [60 700 200 740] /P 3 0 R \
              /Contents (words of the note) /DA (/F1 9 Tf 0 g) /AP << /N 6 0 R >> >> \
              5 0 R << /Type /Annot /Subtype /Link /Rect [72 100 272 130] /Border [0 0 0] \
              /A << /S /URI /URI (https://example.com/) >> >>]"
                .to_vec(),
        );
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("open")
}

#[test]
fn test_an_inline_annotation_under_a_destructive_redaction_leaves_with_its_appearance() {
    redact_and_check(editor(false));
}

#[test]
fn test_an_inline_annotation_in_an_annotation_array_object_leaves_with_the_array() {
    redact_and_check(editor(true));
}

fn redact_and_check(mut editor: DocumentEditor) {
    editor
        .add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
        .expect("redact");
    let saved = editor.save_to_bytes().expect("save");
    let contains = |needle: &[u8]| saved.windows(needle.len()).any(|w| w == needle);
    assert!(!contains(b"words of the note"), "the note's text was written out");
    assert!(!contains(b"marker inside the note"), "the note's appearance was written out");
    let doc = crate::PdfDocument::from_bytes(saved).expect("reopen");
    let mut kept: Vec<String> = doc
        .get_annotations(0)
        .expect("annotations")
        .into_iter()
        .filter_map(|a| a.subtype)
        .collect();
    kept.sort();
    assert_eq!(kept, ["Link", "Stamp"], "the annotations outside the region stay");
}

/// A page with an inline FreeText note over its word and an inline Link
/// over it too (pointing at this page), and a Stamp far below that shares
/// the note's appearance stream (6).
fn editor_sharing() -> DocumentEditor {
    let content = b"BT /F1 12 Tf 72 720 Td (Public) Tj ET BT /F1 12 Tf 72 300 Td (Elsewhere) Tj ET";
    let appearance = b"0 0 1 rg 0 0 140 40 re f";
    let stream = |dict: &str, data: &[u8]| {
        [
            format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes(),
            data.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat()
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> \
              /Annots [<< /Type /Annot /Subtype /FreeText /Rect [60 700 200 740] /P 3 0 R \
              /Contents (words of the note) /DA (/F1 9 Tf 0 g) /AP << /N 6 0 R >> >> \
              << /Type /Annot /Subtype /Link /Rect [60 700 200 740] /Dest [3 0 R /Fit] >> \
              5 0 R] >>"
            .to_vec(),
        stream("", content),
        b"<< /Type /Annot /Subtype /Stamp /Rect [72 400 172 450] /P 3 0 R \
              /AP << /N 6 0 R >> >>"
            .to_vec(),
        stream("/Type /XObject /Subtype /Form /BBox [0 0 140 40]", appearance),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("open")
}

fn redacted(mut editor: DocumentEditor, flatten: bool) -> Vec<u8> {
    editor
        .add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
        .expect("redact");
    if flatten {
        editor.flatten_page_annotations(0).expect("flatten");
    }
    editor.save_to_bytes().expect("save")
}

#[test]
fn test_what_a_removed_inline_annotation_shares_with_a_kept_one_stays() {
    let saved = redacted(editor_sharing(), false);
    let doc = crate::PdfDocument::from_bytes(saved).expect("reopen");
    let stamp = doc
        .get_annotations(0)
        .expect("annotations")
        .into_iter()
        .find(|a| a.subtype.as_deref() == Some("Stamp"))
        .expect("the stamp outside the region stays");
    let ap = stamp
        .raw_dict
        .as_ref()
        .and_then(|d| d.get("AP"))
        .and_then(|ap| ap.as_dict())
        .and_then(|ap| ap.get("N"))
        .and_then(|n| n.as_reference())
        .expect("the stamp keeps its appearance");
    assert!(
        doc.load_object(ap)
            .is_ok_and(|o| matches!(o, Object::Stream { .. })),
        "the appearance the stamp shared with the removed note is still written"
    );
    assert!(
        doc.extract_text(0).expect("text").contains("Elsewhere"),
        "a removed link that points at its own page leaves the page's content"
    );
}

#[test]
fn test_flattening_after_a_destructive_redaction_paints_no_removed_annotation_back() {
    let saved = redacted(editor(false), true);
    let contains = |needle: &[u8]| saved.windows(needle.len()).any(|w| w == needle);
    assert!(
        !contains(b"marker inside the note"),
        "the removed note's appearance was painted back"
    );
}

/// Two pages sharing one annotation array object (8) that holds an inline
/// Link over page 1's word, whose action is object 9.
fn editor_shared_array() -> DocumentEditor {
    let content = b"BT /F1 12 Tf 72 720 Td (Public) Tj ET";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> /Annots 8 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots 8 0 R >>".to_vec(),
        b"<< >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"[<< /Type /Annot /Subtype /Link /Rect [60 700 200 740] /A 9 0 R >>]".to_vec(),
        b"<< /S /URI /URI (https://example.com/shared) >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("open")
}

#[test]
fn test_an_annotation_array_another_page_shares_keeps_what_it_holds_for_that_page() {
    let saved = redacted(editor_shared_array(), false);
    let doc = crate::PdfDocument::from_bytes(saved).expect("reopen");
    assert!(
        doc.get_annotations(0).expect("annotations").is_empty(),
        "the link under the region leaves the redacted page"
    );
    let link = doc
        .get_annotations(1)
        .expect("annotations")
        .into_iter()
        .find(|a| a.subtype.as_deref() == Some("Link"))
        .expect("the other page keeps the shared link");
    let action = link.raw_dict.as_ref().and_then(|d| d.get("A")).cloned();
    let resolved = match action {
        Some(Object::Reference(r)) => doc.load_object(r).ok(),
        other => other,
    };
    assert!(
        resolved
            .as_ref()
            .and_then(|a| a.as_dict())
            .is_some_and(|a| a.contains_key("URI")),
        "the other page's link keeps its action: {resolved:?}"
    );
}

#[test]
fn test_clearing_erase_regions_moves_the_edit_generation() {
    let mut editor = editor(false);
    editor
        .erase_region(0, [0.0, 0.0, 10.0, 10.0])
        .expect("erase");
    let before = editor.edit_generation();
    editor.clear_erase_regions(0);
    assert!(
        editor.edit_generation() > before,
        "clearing a page's erase regions left the edit generation where it was"
    );
}
