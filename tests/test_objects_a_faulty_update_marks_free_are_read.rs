//! A writer that does not know object streams may add an update whose table
//! marks all that is in them free, as `65535 f`. The objects are still there
//! and the catalog names them, so the page is read.

mod common;

use common::raw_pdf::{raw_pdf, stream_body, HELVETICA};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_page_in_an_object_stream_marked_free_is_read() {
    let members = [
        "<< /Type /Pages /Kids [5 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 4 0 R /MediaBox [0 0 612 792] /Contents 2 0 R \
         /Resources << /Font << /F1 6 0 R >> >> >>"
            .to_string(),
        HELVETICA.to_string(),
    ];
    let mut header = String::new();
    let mut objects = String::new();
    for (number, member) in (4..).zip(&members) {
        header += &format!("{number} {} ", objects.len());
        objects += &format!("{member} ");
    }
    let bodies = [
        b"<< /Type /Catalog /Pages 4 0 R >>".to_vec(),
        stream_body("", b"BT /F1 12 Tf 20 700 Td (Still here) Tj ET"),
        stream_body(
            &format!("/Type /ObjStm /N 3 /First {}", header.len()),
            (header + &objects).as_bytes(),
        ),
    ];
    let mut file = raw_pdf(&bodies, 3);
    let table = file
        .windows(5)
        .position(|w| w == b"xref\n")
        .expect("a table");
    let update = file.len();
    file.extend_from_slice(
        format!(
            "xref\n4 3\n{}trailer\n<< /Size 7 /Root 1 0 R /Prev {table} >>\n\
             startxref\n{update}\n%%EOF\n",
            "0000000000 65535 f \n".repeat(3)
        )
        .as_bytes(),
    );
    let document = PdfDocument::from_bytes(file).expect("open");
    assert_eq!(document.page_count().expect("pages"), 1);
    assert_eq!(document.extract_text(0).expect("text").trim(), "Still here");
}

/// What is left of an object that the only table has free or leaves out is read, and it is said:
/// it may have been deleted, and is null for another reader (ISO 32000-1:2008 §7.3.10).
#[test]
fn test_an_object_read_past_the_table_is_told() {
    let bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 5 0 R \
          /Resources << /Font << /F1 4 0 R >> >> >>"
            .to_vec(),
        HELVETICA.as_bytes().to_vec(),
        stream_body("", b"BT /F1 12 Tf 20 200 Td (Kept) Tj ET"),
    ];
    let whole = raw_pdf(&bodies, 0);
    let place = |of: &[u8]| {
        let found = whole.windows(of.len()).position(|w| w == of);
        found.expect("a part of the file")
    };
    let in_use = format!("{:010} 00000 n \n", place(b"5 0 obj"));
    let warning = "the cross-reference table does not have an object in use that the document \
                   names, and the file holds; it is read, and other readers may take it for null";
    let listed = "xref\n0 6\n";
    for (table, entry, warnings) in [
        (listed, in_use.as_str(), vec![]),
        (listed, "0000000000 00001 f \n", vec![warning]),
        (listed, "0000000000 00000 f \n", vec![warning]),
        ("xref\n0 5\n", "", vec![warning]),
    ] {
        let at = place(in_use.as_bytes());
        let mut file = whole.clone();
        file.splice(at..at + in_use.len(), entry.bytes());
        let table_at = place(listed.as_bytes());
        file.splice(table_at..table_at + listed.len(), table.bytes());
        let document = PdfDocument::from_bytes(file).expect("open");
        assert_eq!(document.extract_text(0).expect("text"), "Kept", "{entry}");
        let told = document.structured_warnings();
        let told: Vec<&str> = told.iter().map(|w| w.message.as_str()).collect();
        assert_eq!(told, warnings, "{entry}");
    }
}
