//! A removed page leaves nothing of itself in the saved file.
//!
//! The source's page tree still lists the page, and a save without garbage
//! collection writes every source object, so the save has to know which pages
//! are not in its own tree, whether they were removed, or are not among those
//! selected or extracted. What only such a page reaches is left out, and its
//! fields leave the form. What a remaining page shares, a font, stays.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};

/// The field of page 1 has the subtype `subtype`; object 9 is the name `/Widget`.
fn fixture(subtype: &str) -> Vec<u8> {
    let first = "BT /F1 12 Tf 72 720 Td (ALPHA-DELETED-TEXT) Tj ET";
    let second = "BT /F1 12 Tf 72 720 Td (BETA-KEPT-TEXT) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Annots [7 0 R] \
         /Resources << /Font << /F1 8 0 R >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
         /Resources << /Font << /F1 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{first}\nendstream", first.len()),
        format!("<< /Length {} >>\nstream\n{second}\nendstream", second.len()),
        format!(
            "<< /Type /Annot /Subtype {subtype} /FT /Tx /T (tf) /V (FIELD-ON-DELETED-PAGE) \
             /Rect [72 600 300 620] /P 3 0 R >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "/Widget".to_string(),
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

fn every_object_decoded(doc: &pdf_oxide::PdfDocument) -> Vec<u8> {
    fn strings(obj: &Object, out: &mut Vec<u8>) {
        match obj {
            Object::String(s) => {
                out.extend_from_slice(s);
                out.push(b' ');
            },
            Object::Array(a) => a.iter().for_each(|o| strings(o, out)),
            Object::Dictionary(d) => d.values().for_each(|o| strings(o, out)),
            Object::Stream { dict, .. } => dict.values().for_each(|o| strings(o, out)),
            _ => {},
        }
    }
    let mut all = Vec::new();
    for id in doc.all_object_ids() {
        let Ok(obj) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        strings(&obj, &mut all);
        if let Ok(data) = obj.decode_stream_data() {
            all.extend_from_slice(&data);
        }
    }
    all
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

#[test]
fn test_the_removed_page_and_its_field_are_not_saved() {
    assert_saved_without_its_first_page("/Widget");
}

/// The subtype of a widget may be an object of its own (ISO 32000-1:2008 §7.3.10).
#[test]
fn test_the_field_of_a_removed_page_is_not_saved_where_its_subtype_is_an_object_of_its_own() {
    assert_saved_without_its_first_page("9 0 R");
}

fn assert_saved_without_its_first_page(subtype: &str) {
    let mut editor = DocumentEditor::from_bytes(fixture(subtype)).expect("fixture opens");
    editor.remove_page(0).expect("remove");
    let removed = editor.save_to_bytes().expect("save");
    editor.move_page(0, 0).expect("move");
    let moved = editor.save_to_bytes().expect("save");
    let mut editor = DocumentEditor::from_bytes(fixture(subtype)).expect("fixture opens");
    let extracted = editor.extract_pages_to_bytes(&[1]).expect("extract");
    editor.select_pages(&[1]).expect("select");
    let selected = editor.save_to_bytes().expect("save");
    for saved in [removed, moved, extracted, selected] {
        is_without_its_first_page(saved);
    }
}

/// The saved file has page 2 of the fixture and nothing that only page 1 has.
fn is_without_its_first_page(saved: Vec<u8>) {
    let doc = pdf_oxide::PdfDocument::from_bytes(saved).expect("saved file reopens");
    assert_eq!(doc.page_count().unwrap(), 1);
    let everything = every_object_decoded(&doc);
    assert!(
        !contains(&everything, "ALPHA-DELETED-TEXT"),
        "the removed page's content was saved"
    );
    assert!(
        !contains(&everything, "FIELD-ON-DELETED-PAGE"),
        "the removed page's field was saved"
    );
    assert!(contains(&everything, "BETA-KEPT-TEXT"), "the kept page's content is saved");
    let fields = doc
        .catalog()
        .ok()
        .and_then(|c| c.as_dict().and_then(|d| d.get("AcroForm")).cloned())
        .and_then(|a| match a {
            Object::Reference(r) => doc.load_object(r).ok(),
            other => Some(other),
        })
        .and_then(|a| a.as_dict().and_then(|d| d.get("Fields")).cloned())
        .and_then(|f| f.as_array().map(|a| a.len()))
        .unwrap_or(0);
    assert_eq!(fields, 0, "the form still lists the removed page's field");
}
