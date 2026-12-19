//! An annotation appearance's `/BBox` clips its content — but the clip has to
//! allow for a stroke centred on the boundary.
//!
//! ISO 32000-1:2008 Table 95 says a form XObject's `/BBox` "shall be used to
//! clip the form XObject", and §8.10.2 makes it "the boundary of the form
//! XObject's content". §12.5.5 then fits that box to the annotation's `/Rect`,
//! so the box is placed exactly and the clip is well defined.
//!
//! Two things have to hold at once, and they pull in opposite directions:
//!
//! 1. Content lying wholly OUTSIDE the box must not paint. A widget's
//!    appearance can open with a fill placed entirely outside its own
//!    `/BBox`. Unclipped, and with §12.5.5's fit translating by the rect
//!    origin on top, it painted a solid black bar at twice the offset, where
//!    the reference engines leave white.
//! 2. A border stroked ON the boundary must still come out solid. Producers
//!    draw exactly that — `1 w 0 G 0 0 150 22 re S` inside a
//!    `/BBox [0 0 150 22]` — and a clip taken at the box edge halves the
//!    stroke, turning a black border pale.
//!
//! So the clip is the box widened by half the widest stroke the stream sets,
//! which keeps a boundary stroke whole while still discarding content that is
//! outside by more than a stroke.

#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

/// 600x600 page. One widget, `/Rect [60 170 540 230]`, whose appearance
/// has `/BBox [0 0 480 60]` and paints two things: a fill placed wholly
/// outside that box, and a 1-unit border stroked exactly on it.
fn appearance_pdf() -> Vec<u8> {
    let ap = b"60 170 480 60 re f\nq 0 G 1 w 0 0 480 60 re S Q";
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 600] /Contents 4 0 R \
          /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (f) /F 4 \
          /Rect [60 170 540 230] /AP << /N 6 0 R >> >>"
            .to_vec(),
    ];
    let mut o6 = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 480 60] /Resources << >> \
         /Length {} >>\nstream\n",
        ap.len()
    )
    .into_bytes();
    o6.extend_from_slice(ap);
    o6.extend_from_slice(b"\nendstream");
    objs.push(o6);

    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for o in &offs {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn render() -> image::RgbImage {
    let doc = PdfDocument::from_bytes(appearance_pdf()).expect("parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    image::load_from_memory(&img.data)
        .expect("decode")
        .to_rgb8()
}

#[test]
fn test_fill_outside_the_bbox_does_not_paint() {
    // The fill sits at form (60, 170); the fit adds the rect origin again,
    // so unclipped it lands at page (120, 340)..(600, 400) — device rows
    // 200..260. Nothing may paint there.
    let px = render();
    let mut dark = 0;
    for y in 200..250u32 {
        for x in 130..590u32 {
            if px.get_pixel(x, y)[0] < 200 {
                dark += 1;
            }
        }
    }
    assert_eq!(
        dark, 0,
        "a fill placed wholly outside the appearance's /BBox must be clipped \
         away; {dark} pixels were painted where the engines leave paper"
    );
}

#[test]
fn test_border_stroked_on_the_bbox_edge_is_still_solid() {
    // Guards the other direction. The border is stroked on the box boundary,
    // so half its width is outside by construction; the clip must widen to
    // admit it. The box maps to page (60, 170)..(540, 230), i.e. device
    // rows 370..430 on a 600 pt page.
    let px = render();
    let mut dark = 0;
    for y in 366..372u32 {
        for x in 70..530u32 {
            if px.get_pixel(x, y)[0] < 128 {
                dark += 1;
            }
        }
    }
    assert!(
        dark > 300,
        "the border stroked on the /BBox edge must stay solid; only {dark} \
         dark pixels along its top edge"
    );
}
