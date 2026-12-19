//! Page-piece dictionaries and a page's modification date are read.
//!
//! §14.5, Tables 316–317: /PieceInfo on the catalog or a page holds each
//! application's private data with the time it last changed; Table 30 gives
//! a page its /LastModified. Neither was read.

use pdf_oxide::piece_info::PieceOwner;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /PieceInfo << /Illustrator << \
         /LastModified (D:20230101000000Z) /Private << /Version 27 >> >> >> >>",
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /LastModified (D:20240301120000Z) \
         /PieceInfo << /MyApp << /LastModified (D:20240301110000Z) >> >> >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_piece_info_is_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let doc_pieces = doc.piece_info(PieceOwner::Document).unwrap();
    assert_eq!(doc_pieces.len(), 1);
    assert_eq!(doc_pieces[0].application, "Illustrator");
    assert_eq!(doc_pieces[0].last_modified.unwrap().year, 2023);
    assert!(doc_pieces[0].private.is_some());

    let page_pieces = doc.piece_info(PieceOwner::Page(0)).unwrap();
    assert_eq!(page_pieces[0].application, "MyApp");
    assert_eq!(page_pieces[0].last_modified.unwrap().hour, 11);
    assert!(doc.piece_info(PieceOwner::Page(1)).unwrap().is_empty());
}

#[test]
fn test_a_pages_last_modified_is_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let d = doc
        .page_last_modified(0)
        .unwrap()
        .expect("page 1 has /LastModified");
    assert_eq!((d.year, d.month, d.day, d.hour), (2024, 3, 1, 12));
    assert_eq!(doc.page_last_modified(1).unwrap(), None);
}
