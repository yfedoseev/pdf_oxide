//! An embedded file's related files (`/RF`) are read.
//!
//! ISO 32000-1 §7.11.4.2: a file specification's `/RF` dictionary maps an
//! `/EF` entry to a related-files array `[name1 stream1 name2 stream2 …]` —
//! the parts a DCS-style file is split into. Only `/EF` was followed, so the
//! related files were invisible.

mod common;

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 10];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /Names << /EmbeddedFiles << /Names [(photo.dcs) 5 0 R] >> >> >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Filespec /F (photo.dcs) /EF << /F 6 0 R >> \
         /RF << /F 7 0 R >> >>",
    );
    common::stream(&mut buf, &mut off, 6, b"MAIN");
    common::obj(&mut buf, &mut off, 7, "[(photo.c) 8 0 R (photo.m) 9 0 R]");
    common::stream(&mut buf, &mut off, 8, b"CYAN");
    common::stream(&mut buf, &mut off, 9, b"MAGENTA");
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_embedded_files_related_files_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let related = doc.related_files().unwrap();
    assert_eq!(related.len(), 1);
    assert_eq!(related[0].0, "photo.dcs");
    assert_eq!(
        related[0].1,
        vec![
            ("photo.c".to_string(), b"CYAN".to_vec()),
            ("photo.m".to_string(), b"MAGENTA".to_vec()),
        ]
    );
}
