//! A RichMedia annotation's assets are read.
//!
//! PDF 1.7 Adobe Extension Level 3 / ISO 32000-2 §13.7: a RichMedia
//! annotation's `/RichMediaContent` carries an `/Assets` name tree of the
//! files it plays. The annotation's type was recognised, but nothing read
//! its content, so the embedded media could not be extracted.

mod common;

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Annots [5 0 R] >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Annot /Subtype /RichMedia /Rect [72 400 372 600] \
         /RichMediaContent << /Assets << /Names [(clip.mp4) 6 0 R] >> \
         /Configurations [<< /Type /RichMediaConfiguration /Subtype /Video >>] >> >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Filespec /F (clip.mp4) /UF (clip.mp4) /EF << /F 7 0 R >> >>",
    );
    common::stream(&mut buf, &mut off, 7, b"VIDEO-BYTES");
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_rich_media_annotations_assets_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let media = doc.rich_media(0).unwrap();
    assert_eq!(media.len(), 1);
    assert_eq!(media[0].rect, [72.0, 400.0, 372.0, 600.0]);
    assert_eq!(media[0].configurations, vec!["Video".to_string()]);
    assert_eq!(media[0].assets.len(), 1);
    assert_eq!(media[0].assets[0].name, "clip.mp4");
    assert_eq!(media[0].assets[0].data, b"VIDEO-BYTES");
}
