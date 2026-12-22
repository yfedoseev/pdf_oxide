use super::*;

/// One page with text at (100, 700). Object 6 is a note over it with an
/// appearance (7, sharing the page's font 5) and a popup (8); object 9
/// is a square far from it; object 10 is the page's private data.
fn editor() -> DocumentEditor {
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
    let content = "BT /F1 12 Tf 100 700 Td (Hidden) Tj ET";
    let form = "BT /F1 12 Tf 2 8 Td (Note) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 8 0 R 9 0 R] \
             /PieceInfo << /App << /LastModified (D:20200101) /Private 10 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        font.to_string(),
        "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) \
             /AP << /N 7 0 R >> /Popup 8 0 R >>"
            .to_string(),
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 30 30] \
                 /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        ),
        "<< /Type /Annot /Subtype /Popup /Parent 6 0 R /Rect [300 600 450 700] >>".to_string(),
        "<< /Type /Annot /Subtype /Square /Rect [400 100 450 150] >>".to_string(),
        "<< /Length 7 >>\nstream\nprivate\nendstream".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

/// The note over the region, its appearance and popup, and the page's
/// private data are left out of the output; the far square, the shared
/// font and the page are kept.
#[test]
fn test_a_redaction_leaves_out_what_annotations_over_it_show() {
    let mut editor = editor();
    editor
        .add_redaction(0, [85.0, 685.0, 305.0, 725.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
        .expect("redaction");
    for id in [6, 7, 8, 10] {
        assert!(editor.redacted_orphan_ids.contains(&id), "object {id} is left out");
    }
    for id in [3, 5, 9] {
        assert!(!editor.redacted_orphan_ids.contains(&id), "object {id} is kept");
    }
}

/// Nothing is left out when no annotation meets the region and the page
/// has no private data.
#[test]
fn test_a_redaction_away_from_annotations_keeps_them() {
    let mut editor = editor();
    editor
        .add_redaction(0, [500.0, 500.0, 520.0, 520.0], None)
        .expect("region");
    editor
        .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
        .expect("redaction");
    for id in [6, 7, 8, 9] {
        assert!(!editor.redacted_orphan_ids.contains(&id), "object {id} is kept");
    }
    assert!(editor.redacted_orphan_ids.contains(&10), "the private data still goes");
}

/// Build a file from numbered object bodies, `objects[k]` being object
/// `k + 1`.
fn file(objects: &[String]) -> Vec<u8> {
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

fn redact(editor: &mut DocumentEditor) -> Result<crate::redaction::RedactionReport> {
    editor
        .add_redaction(0, [85.0, 685.0, 305.0, 725.0], None)
        .expect("region");
    editor.apply_redactions_destructive(crate::redaction::RedactionOptions::default())
}

/// A note over the region on page 1 that page 2 also lists is shown
/// there, so it is kept; so is private data page 2 shares.
#[test]
fn test_an_annotation_another_page_shows_is_kept() {
    let content = "BT /F1 12 Tf 100 700 Td (Hidden) Tj ET";
    let page = |annots: &str| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
                 /Resources << /Font << /F1 6 0 R >> >> /Annots [{annots}] \
                 /PieceInfo << /App << /Private 8 0 R >> >> >>"
        )
    };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page("7 0 R"),
        page("7 0 R"),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) >>".to_string(),
        "<< /Length 7 >>\nstream\nprivate\nendstream".to_string(),
    ];
    let mut editor = DocumentEditor::from_bytes(file(&objects)).expect("opens");
    editor
        .add_redaction(0, [85.0, 685.0, 305.0, 725.0], None)
        .expect("region");
    // Metadata scrubbing strips every page's private data on its own;
    // what is checked here is the redaction's.
    let options = crate::redaction::RedactionOptions {
        scrub_metadata: false,
        ..Default::default()
    };
    editor
        .apply_redactions_destructive(options)
        .expect("redaction");
    assert!(!editor.redacted_orphan_ids.contains(&7), "page 2 shows the note");
    assert!(!editor.redacted_orphan_ids.contains(&8), "page 2 holds the data");
}

/// A redaction refused for content it cannot remove changes nothing:
/// no annotation or private data is recorded as left out.
#[test]
fn test_a_refused_redaction_leaves_the_annotations_as_they_were() {
    let content = "100 690 m 200 710 l S";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Annots [5 0 R] /PieceInfo << /App << /Private 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) >>".to_string(),
        "<< /Length 7 >>\nstream\nprivate\nendstream".to_string(),
    ];
    let mut editor = DocumentEditor::from_bytes(file(&objects)).expect("opens");
    assert!(redact(&mut editor).is_err(), "a path through the region is refused");
    assert!(editor.redacted_orphan_ids.is_empty());
}

/// The structure element that refers to a dropped annotation loses the
/// replacement text that stood for it, and so do the elements around it.
#[test]
fn test_structure_text_of_a_dropped_annotation_is_removed() {
    let content = "BT /F1 12 Tf 100 700 Td (Hidden) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) /StructParent 0 >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K [8 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Sect /P 7 0 R /ActualText (outer) /K [9 0 R] >>".to_string(),
        "<< /Type /StructElem /S /Annot /P 8 0 R /Pg 3 0 R /Alt (inner) \
             /K << /Type /OBJR /Obj 6 0 R >> >>"
            .to_string(),
    ];
    let mut editor = DocumentEditor::from_bytes(file(&objects)).expect("opens");
    redact(&mut editor).expect("redaction");
    for id in [8u32, 9] {
        let obj = editor
            .modified_objects
            .get(&id)
            .unwrap_or_else(|| panic!("element {id} rewritten"));
        let d = obj.as_dict().expect("dict");
        assert!(!d.contains_key("Alt") && !d.contains_key("ActualText"), "element {id}");
    }
}
