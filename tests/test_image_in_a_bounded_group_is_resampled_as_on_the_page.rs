//! An image drawn inside a transparency group is decoded and resampled to
//! the same size it would be on the page, not to the size of the group's
//! pixmap.
//!
//! The group pixmap covers the group's `/BBox` footprint rather than the
//! page. An image's decode and mask-composite target was capped by
//! the pixmap it was painted into, which for a page-sized pixmap was the
//! page; inside a bounded group it became the group's box, so an image whose
//! soft mask is finer than its samples was upsampled to a different grid
//! there than it was when the group pixmap was page-sized — and than it is
//! when the same form carries no `/Group` at all. On one arXiv page, four
//! plotted curves under such a group moved by up to 93 levels along every
//! edge. The cap is meant to bound the work by what the page can show, so
//! the page is what it must be measured against.
//!
//! Two pages, identical except that page 1's form is a transparency group
//! and page 2's is a plain form clipped to the same `/BBox`: an 8 x 8 image
//! with a 256 x 256 soft mask, scaled far past the box so its device
//! footprint exceeds the group pixmap on both axes. The two renders must
//! agree to within one level: a group's content is composited onto a
//! transparent backdrop and then onto the page, and that second rounding of
//! premultiplied bytes can move a partially covered pixel on the box's edge
//! by one — with the resampling grid wrong, pixels inside the box moved by
//! tens of levels.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    // 8 x 8 RGB: a coloured checker so a change of resampling grid shows.
    let mut base = Vec::with_capacity(8 * 8 * 3);
    for y in 0..8u8 {
        for x in 0..8u8 {
            let on = (x + y) % 2 == 0;
            base.extend_from_slice(if on { &[220, 40, 40] } else { &[40, 40, 220] });
        }
    }
    // 256 x 256 gray soft mask: a diagonal ramp, finer than the base and
    // finer than the group's pixmap (60 x 40 pt), so a cap taken from the
    // box instead of the page changes the grid the base is upsampled to.
    let mut mask = Vec::with_capacity(256 * 256);
    for y in 0..256u32 {
        for x in 0..256u32 {
            mask.push(((x + y) / 2).min(255) as u8);
        }
    }
    let form = "q 300 0 0 300 -100 -120 cm /Im Do Q\n";
    let content = "q 1 0 0 1 20 20 cm /Fx Do Q\n";
    let page = |form_obj: usize| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 5 0 R \
             /Resources << /XObject << /Fx {form_obj} 0 R >> >> >>"
        )
    };
    let form_dict = |group: &str| {
        format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 60 40] {group} \
             /Resources << /XObject << /Im 8 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
            form.len()
        )
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_vec(),
        page(6).into_bytes(),
        page(7).into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        form_dict("/Group << /S /Transparency /CS /DeviceRGB /I true >>").into_bytes(),
        form_dict("").into_bytes(),
        {
            let mut o = format!(
                "<< /Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceRGB \
                 /BitsPerComponent 8 /SMask 9 0 R /Length {} >>\nstream\n",
                base.len()
            )
            .into_bytes();
            o.extend_from_slice(&base);
            o.extend_from_slice(b"\nendstream");
            o
        },
        {
            let mut o = format!(
                "<< /Type /XObject /Subtype /Image /Width 256 /Height 256 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8 /Length {} >>\nstream\n",
                mask.len()
            )
            .into_bytes();
            o.extend_from_slice(&mask);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ];
    let mut pdf: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_image_in_a_bounded_group_is_resampled_as_on_the_page() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let opts = RenderOptions::default();
    let grouped = render_page(&doc, 0, &opts)
        .expect("render the group page")
        .data;
    let plain = render_page(&doc, 1, &opts)
        .expect("render the plain page")
        .data;
    let grouped_img = image::load_from_memory(&grouped).expect("png").to_rgb8();
    let plain_img = image::load_from_memory(&plain).expect("png").to_rgb8();
    // Premise: the box paints something, and not a flat colour. The box is
    // PDF x 20..80, y 20..60 on a 200 pt page; sample it in device pixels.
    let scale = plain_img.width() as f32 / 200.0;
    let px = |x: f32, y: f32| {
        plain_img
            .get_pixel((x * scale) as u32, ((200.0 - y) * scale) as u32)
            .0
    };
    assert_ne!(px(40.0, 40.0), [255, 255, 255], "the image shows inside the box");
    assert_ne!(px(40.0, 40.0), px(60.0, 30.0), "the image is not a flat colour");
    let mut worst = 0u8;
    let mut beyond_rounding = 0usize;
    for (a, b) in grouped_img.pixels().zip(plain_img.pixels()) {
        let d =
            a.0.iter()
                .zip(b.0)
                .map(|(x, y)| x.abs_diff(y))
                .max()
                .unwrap_or(0);
        worst = worst.max(d);
        if d > 1 {
            beyond_rounding += 1;
        }
    }
    assert_eq!(
        beyond_rounding, 0,
        "the image inside the transparency group must be resampled as it is on the page; \
         {beyond_rounding} pixels differ by more than the composite's rounding (worst {worst})"
    );
}
