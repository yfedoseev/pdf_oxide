//! A duplicated page does not carry the original's `/StructParents` key.
//!
//! ISO 32000-1:2008 §14.7.4.4 and Table 30: `/StructParents` is the page's own
//! entry in the structure tree's parent tree. The copy is not in the tree, so a
//! second page naming the original's key leaves a file the tags do not
//! describe, and a reader applies the original's tags (artifacts, replacement
//! text) to the copy's different content.
//!
//! Page: a one-page tagged file whose page has `/StructParents 0` and a marked
//! root. Duplicate the page, save, count the `/StructParents` entries in the
//! written file: the original's only.

use pdf_oxide::editor::DocumentEditor;

fn tagged_pdf() -> Vec<u8> {
    let content = b"BT /F1 18 Tf 20 100 Td (TAGGEDMARKER) Tj ET\n".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
           /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /StructTreeRoot /ParentTree << /Nums [0 []] >> >>".to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
        pdf.extend_from_slice(b"\nendobj\n");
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

fn count(haystack: &[u8], needle: &[u8]) -> usize {
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

#[test]
fn test_the_fixture_has_one_struct_parents_key() {
    assert_eq!(count(&tagged_pdf(), b"/StructParents"), 1);
}

#[test]
fn test_a_duplicated_tagged_page_does_not_name_the_originals_struct_parents_key() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("editor opens");
    let at = editor.duplicate_page(0).expect("duplicate");
    assert_eq!(at, 1);
    let saved = editor.save_to_bytes().expect("save");
    assert_eq!(count(&saved, b"/StructParents"), 1, "the copy repeats the key");
}
