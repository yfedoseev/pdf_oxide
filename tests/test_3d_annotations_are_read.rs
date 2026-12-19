//! A 3D annotation's artwork and views are read.
//!
//! ISO 32000-1 §13.6: a 3D annotation's `/3DD` is a 3D stream (Table 300)
//! whose `/Subtype` names the format (U3D or PRC) and whose `/VA` array
//! lists the views (Table 304), with `/DV` naming the default. Only the
//! writer existed; nothing read them.

mod common;

use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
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
        "<< /Type /Annot /Subtype /3D /Rect [72 300 472 700] /3DD 6 0 R >>",
    );
    off[6] = buf.len();
    let data = b"U3D-ARTWORK";
    buf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /3D /Subtype /U3D /DV 1 \
             /VA [<< /Type /3DView /XN (Front) >> << /Type /3DView /XN (Top) >>] \
             /Length {} >>\nstream\n",
            data.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_3d_annotations_artwork_and_views_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let art = doc.three_d(0).unwrap();
    assert_eq!(art.len(), 1);
    assert_eq!(art[0].rect, [72.0, 300.0, 472.0, 700.0]);
    assert_eq!(art[0].subtype.as_deref(), Some("U3D"));
    assert_eq!(art[0].data, b"U3D-ARTWORK");
    assert_eq!(art[0].views, vec!["Front".to_string(), "Top".to_string()]);
    assert_eq!(art[0].default_view.as_deref(), Some("Top"));
}
