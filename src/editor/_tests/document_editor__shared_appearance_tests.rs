use super::*;

/// A file of two pages, each with `per_page` stamps that all show the form 5.
fn stamped(per_page: usize, form: &str) -> Vec<u8> {
    let first = 6;
    let listed = |page: usize| -> String {
        let from = first + page * per_page;
        (from..from + per_page)
            .map(|id| format!("{id} 0 R "))
            .collect()
    };
    let page = |page: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{}] >>",
            listed(page)
        )
    };
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        page(0),
        page(1),
        form.to_string(),
    ];
    objects.extend((0..2 * per_page).map(|i| {
        let y = 700 - 30 * (i % per_page);
        format!(
            "<< /Type /Annot /Subtype /Stamp /Rect [20 {y} 120 {}] /AP << /N 5 0 R >> >>",
            y + 20
        )
    }));
    let mut pdf = String::from("%PDF-1.7\n");
    let mut xref = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (i, body) in objects.iter().enumerate() {
        xref += &format!("{:010} 00000 n \n", pdf.len());
        pdf += &format!("{} 0 obj\n{body}\nendobj\n", i + 1);
    }
    let start = pdf.len();
    let size = objects.len() + 1;
    pdf += &format!("{xref}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n");
    pdf.into_bytes()
}

/// Any number of annotations may show one form: a flattening save reads it once and
/// writes it once, on whichever pages they are.
#[test]
fn test_a_form_that_many_annotations_show_is_read_and_written_once() {
    let content = "BT /F 12 Tf 0 5 Td (Stamp) Tj ET";
    let form = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 100 20] /Resources << /Font << /F \
         << /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >> >> >> /Length {} >>\n\
         stream\n{content}\nendstream",
        content.len()
    );
    let mut editor = DocumentEditor::from_bytes(stamped(10, &form)).expect("open");
    editor.flatten_all_annotations().expect("flatten");
    let options = SaveOptions {
        garbage_collect: true,
        ..SaveOptions::full_rewrite()
    };
    for _ in 0..2 {
        let saved = editor
            .save_to_bytes_with_options(options.clone())
            .expect("save");
        let written = |needle: &str| {
            saved
                .windows(needle.len())
                .filter(|window| *window == needle.as_bytes())
                .count()
        };
        // The form of the source, if it is still there, and the one the pages draw.
        assert!(written("/Times-Roman") <= 2);
        assert_eq!(written(" Do\n"), 20);
        let document = PdfDocument::from_bytes(saved.clone()).expect("reopen");
        for page in 0..2 {
            let text = document.extract_text(page).expect("text");
            let words: Vec<&str> = text.split_whitespace().collect();
            assert_eq!(words, ["Stamp"; 10]);
        }
    }
}
