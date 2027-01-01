//! A damaged file may hold a page, or its content, as object 0, which §7.5.4
//! keeps for the head of the free entries. It is read, so a save keeps it.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// Two pages. Object 0, in use, is the second page, and object 6 its content;
/// or, with `is_content`, the other way round.
fn two_pages(is_content: bool) -> Vec<u8> {
    let page = |line: &str| {
        let content = format!("BT /F1 12 Tf 72 700 Td ({line}) Tj ET");
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents",
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        )
    };
    let (first, first_content) = page("First");
    let (second, second_content) = page("Second");
    let (page_number, content_number) = if is_content { (6, 0) } else { (0, 6) };
    let mut objects = [
        format!("{second} {content_number} 0 R >>"),
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [3 0 R {page_number} 0 R] /Count 2 >>"),
        format!("{first} 4 0 R >>"),
        first_content,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        second_content,
    ];
    if is_content {
        objects.swap(0, 6);
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut table = String::new();
    for (number, object) in objects.iter().enumerate() {
        table.push_str(&format!("{:010} 00000 n \n", pdf.len()));
        pdf.extend_from_slice(format!("{number} 0 obj\n{object}\nendobj\n").as_bytes());
    }
    let start = pdf.len();
    pdf.extend_from_slice(
        format!(
            "xref\n0 7\n{table}trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
        )
        .as_bytes(),
    );
    pdf
}

fn pages(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    (0..doc.page_count().unwrap())
        .map(|page| doc.extract_text(page).unwrap().trim().to_string())
        .collect()
}

#[test]
fn test_a_page_or_content_stored_as_object_zero_survives_a_save() {
    for is_content in [false, true] {
        let source = two_pages(is_content);
        assert_eq!(pages(source.clone()), ["First", "Second"]);

        let mut editor = DocumentEditor::from_bytes(source).unwrap();
        editor.set_title("Saved");
        assert_eq!(pages(editor.save_to_bytes().unwrap()), ["First", "Second"]);
    }
}
