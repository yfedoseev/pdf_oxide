//! Annotation flags that change how an appearance is placed, and appearance
//! geometry given by reference.
//!
//! ISO 32000-1:2008 §12.5.3, Table 165:
//! - NoRotate (bit 5): the annotation does not rotate with the page; its
//!   upper-left corner stays put and its appearance keeps its orientation.
//! - Invisible (bit 1): an annotation of a subtype the reader does not
//!   recognise is not displayed.
//!
//! §12.5.5: the appearance's `/BBox` is mapped by its `/Matrix` onto `/Rect`;
//! either may be an indirect object (§7.3.10).
//!
//! The renderer applied only Hidden, NoView and Print, and read `/BBox` and
//! `/Matrix` only when they were direct arrays.
#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200×200 page (with `/Rotate rotate`) carrying one annotation `annot`
/// (object 5) whose normal appearance is object 6; `extra` objects follow.
fn file(rotate: u32, annot: &str, appearance: &str, extra: &[&str]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Rotate {rotate} \
             /Contents 4 0 R /Annots [5 0 R] >>"
        ),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        annot.to_string(),
        appearance.to_string(),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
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

/// Dark pixels per quadrant of the rendered image: (top-left, top-right,
/// bottom-left, bottom-right), in the image's own orientation.
fn quadrants(pdf: Vec<u8>) -> [usize; 4] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let mut q = [0usize; 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 4;
            if img.data[i] < 128 {
                q[usize::from(y >= h / 2) * 2 + usize::from(x >= w / 2)] += 1;
            }
        }
    }
    q
}

fn stream(dict: &str, content: &str) -> String {
    format!(
        "<< /Type /XObject /Subtype /Form {dict} /Length {} >>\nstream\n{content}\nendstream",
        content.len()
    )
}

#[test]
fn test_invisible_annotation_of_an_unknown_subtype_is_not_drawn() {
    let q = quadrants(file(
        0,
        "<< /Type /Annot /Subtype /Unregistered /F 1 /Rect [0 0 200 200] /AP << /N 6 0 R >> >>",
        &stream("/BBox [0 0 200 200]", "0 0 200 200 re f"),
        &[],
    ));
    assert_eq!(q, [0, 0, 0, 0], "an Invisible annotation of an unknown subtype is not shown");
}

#[test]
fn test_appearance_with_indirect_bbox_is_scaled_to_rect() {
    // The appearance is 20×20 units drawn into a 100×100 rect at the page's
    // lower left: it fills the lower-left quadrant.
    let q = quadrants(file(
        0,
        "<< /Type /Annot /Subtype /Square /Rect [0 0 100 100] /AP << /N 6 0 R >> >>",
        &stream("/BBox 7 0 R", "0 0 20 20 re f"),
        &["[0 0 20 20]"],
    ));
    assert!(q[2] > 9000 && q[0] == 0 && q[1] == 0 && q[3] == 0, "{q:?}");
}

/// The dark pixels' bounding box: (min x, min y, max x, max y).
fn ink_box(pdf: Vec<u8>) -> Option<(usize, usize, usize, usize)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let (w, h) = (img.width as usize, img.height as usize);
    let mut b: Option<(usize, usize, usize, usize)> = None;
    for y in 0..h {
        for x in 0..w {
            if img.data[(y * w + x) * 4] < 128 {
                b = Some(match b {
                    None => (x, y, x, y),
                    Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                });
            }
        }
    }
    b
}

/// §12.5.3: a NoRotate annotation on a page turned 90° keeps its upper-left
/// corner where the page puts it and is drawn upright from there. The rect
/// `[100 0 200 100]` has its upper-left corner at (100, 100), which a 90°
/// turn of a 200 × 200 page puts at the image centre; the appearance — a bar
/// along its top edge — is then a horizontal bar from the centre to the
/// right edge. Turned with the page it would be a vertical bar in the lower
/// left quadrant.
fn assert_upright(annot: &str) {
    let pdf = file(90, annot, &stream("/BBox [0 0 100 100]", "0 80 100 20 re f"), &[]);
    let (x0, y0, x1, y1) = ink_box(pdf).expect("the annotation is drawn");
    assert!(x1 - x0 > 3 * (y1 - y0), "a horizontal bar: ({x0}, {y0})–({x1}, {y1})");
    assert!(
        x0 >= 98 && y0 >= 98 && y1 <= 125,
        "from the centre, along the top: ({x0}, {y0})–({x1}, {y1})"
    );
}

#[test]
fn test_no_rotate_annotation_keeps_its_orientation_on_a_rotated_page() {
    assert_upright(
        "<< /Type /Annot /Subtype /Square /F 16 /Rect [100 0 200 100] /AP << /N 6 0 R >> >>",
    );
}

#[test]
fn test_text_annotation_does_not_rotate_with_the_page() {
    // §12.5.6.4: a Text annotation behaves as if NoRotate were set.
    assert_upright("<< /Type /Annot /Subtype /Text /Rect [100 0 200 100] /AP << /N 6 0 R >> >>");
}

#[test]
fn test_annotation_without_no_rotate_turns_with_the_page() {
    // The control: the bar turns with the page into a vertical one.
    let pdf = file(
        90,
        "<< /Type /Annot /Subtype /Square /Rect [100 0 200 100] /AP << /N 6 0 R >> >>",
        &stream("/BBox [0 0 100 100]", "0 80 100 20 re f"),
        &[],
    );
    let (x0, y0, x1, y1) = ink_box(pdf).expect("the annotation is drawn");
    assert!(y1 - y0 > 3 * (x1 - x0), "a vertical bar: ({x0}, {y0})–({x1}, {y1})");
}
