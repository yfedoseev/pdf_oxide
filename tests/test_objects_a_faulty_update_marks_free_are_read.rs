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
