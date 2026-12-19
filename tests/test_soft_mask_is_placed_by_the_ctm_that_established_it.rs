//! A soft mask is positioned by the CTM in force when `gs` set it.
//!
//! ISO 32000-1:2008 §11.6.5.2 (`docs/spec/pdf.md`:23908):
//!
//! > The mask's coordinate system shall be defined by concatenating the
//! > transformation matrix specified by the **Matrix** entry in the
//! > transparency group's form dictionary ... with the current transformation
//! > matrix at the moment the soft mask is established in the graphics state
//! > with the **gs** operator.
//!
//! The renderer placed the mask form under the page's base transform alone —
//! correct for the DPI scale and the PDF→device y-flip, and missing the second
//! half of that sentence. A file that sets its mask *after* a `cm` therefore
//! had the mask left at un-transformed user space.
//!
//! On one test file the whole page is one `sh` of a **constant** colour —
//! every sample of its `/Function` is the same — so every bit of the
//! gradient four engines render comes
//! from a `/Luminosity` mask established between a rotation `cm` and a flip
//! `cm`. Mapped through that rotation the mask covers the painted strip;
//! left un-rotated it sits somewhere else entirely and meets the strip only in
//! a thin slice, which is the whole of what we painted.
//!
//! The fixture below is that shape reduced to its essentials: a mask whose
//! form is offset by a `cm`, so the masked and unmasked halves swap if the
//! CTM is dropped.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 200x100 page filling itself with black through a `/Luminosity` soft mask
/// whose form paints a white square over the page's LEFT half.
///
/// `cm` is a transform emitted immediately before `/GS0 gs`. With the identity
/// the mask's white square stays on the left; with `1 0 0 1 100 0 cm` — a
/// translation, not a scale — it moves to the right half. §11.6.5.2 makes the second case the mask's own
/// coordinate system, so the ink must follow it.
fn page_with_masked_fill(cm: &str) -> Vec<u8> {
    let content = format!("q {cm}/GS0 gs 0 0 0 rg 0 0 200 100 re f Q\n").into_bytes();
    // The mask form paints white (luminosity 1 = opaque) over x 0..100 only.
    let maskform = b"1 1 1 rg 0 0 100 100 re f\n".to_vec();

    let mut pdf: Vec<u8> = Vec::new();
    let last = 7usize;
    let mut off = vec![0usize; last + 1];
    let obj = |pdf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };

    pdf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut pdf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut pdf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut pdf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R \
         /Resources << /ExtGState << /GS0 5 0 R >> >> >>",
    );
    off[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    obj(
        &mut pdf,
        &mut off,
        5,
        "<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /BC [0] /G 6 0 R >> >>",
    );
    off[6] = pdf.len();
    pdf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 200 100] \
             /Matrix [1 0 0 1 0 0] /Group << /Type /Group /S /Transparency \
             /CS /DeviceGray /I true >> /Resources << >> /Length {} >>\nstream\n",
            maskform.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(&maskform);
    pdf.extend_from_slice(b"endstream\nendobj\n");
    obj(&mut pdf, &mut off, 7, "<< >>");

    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \r\n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \r\n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

/// Mean luma of the page's left and right halves.
fn halves(cm: &str) -> (f64, f64) {
    let doc = PdfDocument::from_bytes(page_with_masked_fill(cm)).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgb8();
    let (w, h) = (px.width(), px.height());
    let mut sums = [0f64; 2];
    let mut counts = [0f64; 2];
    for (x, y, p) in px.enumerate_pixels() {
        let _ = y;
        let side = usize::from(x >= w / 2);
        sums[side] += f64::from(p[0]);
        counts[side] += 1.0;
    }
    let _ = h;
    (sums[0] / counts[0], sums[1] / counts[1])
}

// ---------------------------------------------------------------------------
// The premise: with no `cm`, the mask is where its own coordinates put it.
// If this stops holding, the assertions below are measuring the wrong thing.
// ---------------------------------------------------------------------------

#[test]
fn test_untransformed_mask_paints_the_half_it_covers() {
    let (left, right) = halves("");
    assert!(
        left < 100.0,
        "the mask's white square is over the left half, so the black fill shows \
         there; got left luma {left:.1}"
    );
    assert!(
        right > 200.0,
        "the right half is outside the mask (luminosity 0 = transparent), so it \
         stays paper-white; got right luma {right:.1}"
    );
}

// ---------------------------------------------------------------------------
// The defect.
// ---------------------------------------------------------------------------

#[test]
fn test_mask_established_after_a_cm_moves_with_it() {
    // §11.6.5.2: the mask's coordinate system includes the CTM at `gs`. The
    // translation puts the mask's white square over the RIGHT half, so the
    // ink must move there too.
    let (left, right) = halves("1 0 0 1 100 0 cm ");
    assert!(
        right < 100.0,
        "the mask was established under a 100-unit x translation, so its cover \
         is the right half and the ink belongs there; got right luma {right:.1}"
    );
    assert!(
        left > 200.0,
        "and the left half is now outside the mask; got left luma {left:.1}"
    );
}

#[test]
fn test_two_placements_are_not_the_same_image() {
    // The guard against a fix that satisfies both tests by painting everything
    // or nothing: the two cases must genuinely differ.
    let plain = halves("");
    let shifted = halves("1 0 0 1 100 0 cm ");
    assert!(
        (plain.0 - shifted.0).abs() > 50.0,
        "moving the mask must change the page; left luma went {:.1} -> {:.1}",
        plain.0,
        shifted.0
    );
}
