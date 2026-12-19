//! A 3D annotation's default view follows the spec's order of precedence.
//!
//! ISO 32000-1 §13.6.3: the annotation's `/3DV` (Table 298) outranks the 3D
//! stream's `/DV` (Table 300), which defaults to the first `/VA` entry when
//! `/VA` is present. A text string selects the view whose internal name
//! `/IN` matches (Table 304), not its external name `/XN`. The default view
//! came only from the stream's `/DV`, a missing `/DV` gave no default view,
//! and strings were matched against `/XN`.

mod common;

use pdf_oxide::PdfDocument;

/// A page with one 3D annotation carrying `annot_extra`, whose 3D stream
/// holds two views (`Front`/`v0` and `Side`/`v1`) and `stream_extra`.
fn pdf(annot_extra: &str, stream_extra: &str) -> Vec<u8> {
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
        &format!("<< /Type /Annot /Subtype /3D /Rect [72 300 472 700] /3DD 6 0 R {annot_extra} >>"),
    );
    off[6] = buf.len();
    let data = b"U3D-ARTWORK";
    buf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /3D /Subtype /U3D {stream_extra} \
             /VA [<< /Type /3DView /XN (Front) /IN (v0) /MS /M \
             /C2W [1 0 0 0 1 0 0 0 1 0 0 -50] /P << /Subtype /O >> >> \
             << /Type /3DView /XN (Side) /IN (v1) /P << /Subtype /P >> >>] \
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

fn default_view(annot_extra: &str, stream_extra: &str) -> Option<String> {
    let doc = PdfDocument::from_bytes(pdf(annot_extra, stream_extra)).unwrap();
    let art = doc.three_d(0).unwrap();
    assert_eq!(art.len(), 1);
    art[0].default_view.clone()
}

#[test]
fn test_missing_dv_selects_the_first_view() {
    assert_eq!(default_view("", "").as_deref(), Some("Front"));
}

#[test]
fn test_dv_string_matches_the_internal_name() {
    assert_eq!(default_view("", "/DV (v1)").as_deref(), Some("Side"));
}

#[test]
fn test_dv_string_does_not_match_the_external_name() {
    assert_eq!(default_view("", "/DV (Side)"), None);
}

#[test]
fn test_annotation_3dv_outranks_the_stream_dv() {
    assert_eq!(default_view("/3DV /L", "/DV 0").as_deref(), Some("Side"));
    assert_eq!(default_view("/3DV 0", "/DV 1").as_deref(), Some("Front"));
    assert_eq!(default_view("/3DV (v1)", "/DV 0").as_deref(), Some("Side"));
}

#[test]
fn test_annotation_3dv_d_defers_to_the_stream() {
    assert_eq!(default_view("/3DV /D", "/DV 1").as_deref(), Some("Side"));
    assert_eq!(default_view("/3DV /D", "").as_deref(), Some("Front"));
}

#[test]
fn test_annotation_3dv_view_dictionary() {
    assert_eq!(
        default_view("/3DV << /Type /3DView /XN (Custom) /IN (c) >>", "/DV 1").as_deref(),
        Some("Custom")
    );
}

#[test]
fn test_view_details_are_kept() {
    let doc = PdfDocument::from_bytes(pdf("", "")).unwrap();
    let art = doc.three_d(0).unwrap();
    let v = &art[0].view_entries;
    assert_eq!(v.len(), 2);
    assert_eq!(v[0].external_name.as_deref(), Some("Front"));
    assert_eq!(v[0].internal_name.as_deref(), Some("v0"));
    assert_eq!(v[0].matrix_source.as_deref(), Some("M"));
    assert_eq!(
        v[0].camera_to_world,
        Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -50.0])
    );
    assert_eq!(v[0].projection.as_deref(), Some("O"));
    assert_eq!(v[1].internal_name.as_deref(), Some("v1"));
    assert_eq!(v[1].camera_to_world, None);
    assert_eq!(v[1].projection.as_deref(), Some("P"));
    assert_eq!(art[0].default_view_index, Some(0));
}
