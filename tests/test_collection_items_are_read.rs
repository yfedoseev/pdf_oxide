//! A portable collection's per-file values are read.
//!
//! ISO 32000-1 §7.11.6, Tables 48 and 49: a file specification's `/CI` is a
//! collection item dictionary holding the file's value for each schema
//! field — a text string, date or number, or a subitem with `/D` data and a
//! `/P` prefix. The schema was read, but no file's `/CI` was.

use pdf_oxide::viewer::CollectionValue;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R \
         /Collection << /Type /Collection /Schema << /Type /CollectionSchema \
            /Author << /Subtype /S /N (Author) >> /Pages << /Subtype /N /N (Pages) >> \
            /Due << /Subtype /D /N (Due) >> >> >> \
         /Names << /EmbeddedFiles << /Names [(a.txt) 5 0 R (b.txt) 7 0 R] >> >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
        "<< /Type /EmbeddedFile /Length 1 >>\nstream\na\nendstream",
        "<< /Type /Filespec /F (a.txt) /EF << /F 4 0 R >> /CI 6 0 R >>",
        "<< /Type /CollectionItem /Author (Ada) /Pages 12 \
           /Due << /Type /CollectionSubitem /D (D:20261008000000Z) /P (by ) >> >>",
        "<< /Type /Filespec /F (b.txt) /EF << /F 4 0 R >> >>",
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

#[test]
fn test_collection_item_values_are_read_by_schema_type() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let items = doc.collection_items().unwrap();
    assert_eq!(items.len(), 2);
    let a = items.iter().find(|i| i.name == "a.txt").unwrap();
    let value = |key: &str| {
        a.values
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(value("Author").unwrap().value, CollectionValue::Text("Ada".into()));
    assert_eq!(value("Pages").unwrap().value, CollectionValue::Number(12.0));
    let due = value("Due").unwrap();
    assert_eq!(due.value, CollectionValue::Date("D:20261008000000Z".into()));
    assert_eq!(due.prefix.as_deref(), Some("by "));
    // A file without /CI has no values.
    let b = items.iter().find(|i| i.name == "b.txt").unwrap();
    assert!(b.values.is_empty());
}
