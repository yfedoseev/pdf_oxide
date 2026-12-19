//! A 3D stream's animation style dictionary is read.
//!
//! ISO 32000-1 §13.6.3.2, Tables 301 and 302: `/AN` says how a reader
//! drives the artwork's keyframe animation: `/Subtype` `None` (the default,
//! and the value an unknown subtype is treated as), `Linear` or
//! `Oscillating`; `/PC`, the play count, defaults to 0 and `/TM`, the time
//! multiplier, to 1. `/AN` was never read.

mod common;

use pdf_oxide::three_d::AnimationStyle;
use pdf_oxide::PdfDocument;

fn pdf(stream_extra: &str) -> Vec<u8> {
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
            "6 0 obj\n<< /Type /3D /Subtype /U3D {stream_extra} /Length {} >>\nstream\n",
            data.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    common::write_xref(&mut buf, &off);
    buf
}

fn animation(stream_extra: &str) -> (AnimationStyle, i64, f32) {
    let doc = PdfDocument::from_bytes(pdf(stream_extra)).unwrap();
    let art = doc.three_d(0).unwrap();
    assert_eq!(art.len(), 1);
    let a = &art[0].animation;
    (a.style, a.play_count, a.time_multiplier)
}

#[test]
fn test_animation_style_entries_are_read() {
    assert_eq!(
        animation("/AN << /Type /3DAnimationStyle /Subtype /Linear /PC -1 /TM 2 >>"),
        (AnimationStyle::Linear, -1, 2.0)
    );
    assert_eq!(
        animation("/AN << /Subtype /Oscillating /PC 3 /TM 0.5 >>"),
        (AnimationStyle::Oscillating, 3, 0.5)
    );
}

#[test]
fn test_absent_animation_style_takes_the_defaults() {
    assert_eq!(animation(""), (AnimationStyle::None, 0, 1.0));
    assert_eq!(animation("/AN << >>"), (AnimationStyle::None, 0, 1.0));
}

#[test]
fn test_unknown_animation_subtype_is_none() {
    assert_eq!(animation("/AN << /Subtype /Bounce /PC 2 >>"), (AnimationStyle::None, 2, 1.0));
}
