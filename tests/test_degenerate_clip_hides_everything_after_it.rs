//! A clipping path made of a single `m` clips everything out.
//!
//! ISO 32000-1:2008 §8.5.3.3.1: "A single-point open subpath (specified by a
//! trailing m operator) shall produce no output." §8.5.4 then sets the clip to
//! the *intersection* of the current clipping path and the new one, and an
//! intersection with an empty region is empty — never "leave the previous clip
//! alone".
//!
//! tiny-skia's `PathBuilder::finish` rejects a lone move-to and returns `None`,
//! and reading that as "no clip was asked for" left the previous, far larger
//! clip in force. On a real scanned page that let an unbounded radial `sh`
//! with `/Extend [true true]` paint DeviceN black across the whole sheet
//! (§8.7.4.3 and Table 77: `sh` fills the current clipping region), turning a
//! white TV-listings grid into a black rectangle.
//!
//! Hand-built synthetic PDF; no third-party fixture.
#![cfg(feature = "rendering")]

use pdf_oxide::document::PdfDocument;
use pdf_oxide::rendering::{render_page, RenderOptions};

fn build_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

fn stream_obj(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut v = format!("<< {} /Length {} >>\nstream\n", dict, data.len()).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\nendstream");
    v
}

fn page_with(content: &str) -> Vec<u8> {
    build_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
           /Resources << >> >>"
            .to_vec(),
        stream_obj("", content.as_bytes()),
    ])
}

/// Fraction of the page that carries ink.
fn coverage(pdf: &[u8]) -> f64 {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgba8();
    let n = px
        .pixels()
        .filter(|p| p[3] > 0 && (u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])) / 3 < 250)
        .count();
    n as f64 / px.pixels().len() as f64
}

/// A page-sized black fill under a lone-move-to clip must paint nothing.
#[test]
fn test_lone_move_to_clip_suppresses_everything_after_it() {
    let cov = coverage(&page_with("q 0 0 200 200 re W n 50 50 m W n 0 0 0 rg 0 0 200 200 re f Q"));
    assert!(
        cov < 0.01,
        "a clip whose path is a single move-to encloses no area, so the fill \
         after it must not paint; got coverage {cov:.5}"
    );
}

/// The control: the same fill with no degenerate clip covers the page. Without
/// it, a fix that simply suppressed all painting would pass the test above.
#[test]
fn test_same_fill_without_the_degenerate_clip_still_paints() {
    let cov = coverage(&page_with("q 0 0 200 200 re W n 0 0 0 rg 0 0 200 200 re f Q"));
    assert!(cov > 0.9, "the unclipped fill must still cover the page; got {cov:.5}");
}

/// A two-verb zero-area clip already worked and must keep working — it is the
/// shape the fix converts the lone move-to into.
#[test]
fn test_zero_area_two_verb_clip_also_suppresses_painting() {
    let cov = coverage(&page_with(
        "q 0 0 200 200 re W n 50 50 m 50 50 l W n 0 0 0 rg 0 0 200 200 re f Q",
    ));
    assert!(cov < 0.01, "a zero-area clip encloses nothing; got coverage {cov:.5}");
}

// ===========================================================================
// An earlier report's forgotten sibling: the separation renderer
// ===========================================================================

/// Fraction of a plate that carries ink, for the plate named `ink`.
///
/// The separation renderer walks the content stream itself rather than
/// reusing the RGB path, so it has its own clip handling and its own copy of
/// every decision the RGB renderer makes.
fn plate_coverage(pdf: &[u8], ink: &str) -> f64 {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("synthetic PDF parses");
    let plates =
        pdf_oxide::rendering::render_separations(&doc, 0, 150).expect("separations render");
    let plate = plates
        .iter()
        .find(|p| p.ink_name.eq_ignore_ascii_case(ink))
        .unwrap_or_else(|| {
            panic!(
                "no {ink} plate; got {:?}",
                plates.iter().map(|p| &p.ink_name).collect::<Vec<_>>()
            )
        });
    let inked = plate.data.iter().filter(|&&v| v > 8).count();
    inked as f64 / plate.data.len().max(1) as f64
}

/// The same lone-move-to clip, on the ink plates.
///
/// The RGB renderer received this fix; the separation renderer kept
/// `if let Some(path) = current_path.clone().finish()` with no branch for the
/// degenerate case, so the previous clip stayed in force and the plate carried
/// ink the page does not show. The two surfaces disagreed about the same
/// document.
#[test]
fn test_lone_move_to_clip_suppresses_ink_on_the_plates_too() {
    let cov = plate_coverage(
        &page_with("q 0 0 200 200 re W n 50 50 m W n 0 0 0 1 k 0 0 200 200 re f Q"),
        "Black",
    );
    assert!(
        cov < 0.01,
        "a clip whose path is a single move-to encloses no area, so the fill \
         after it must lay no ink; got plate coverage {cov:.5}"
    );
}

/// The positive control, and it is essential: without it the test above would
/// pass on a renderer that lays no ink at all, or that never produces a Black
/// plate.
#[test]
fn test_same_fill_without_the_degenerate_clip_inks_the_plate() {
    let cov =
        plate_coverage(&page_with("q 0 0 200 200 re W n 0 0 0 1 k 0 0 200 200 re f Q"), "Black");
    assert!(
        cov > 0.9,
        "an unclipped page-sized K fill must ink the Black plate; got {cov:.5}"
    );
}

/// A *valid* zero-area clip — two verbs, `m … l` — already worked, and must
/// keep working. This is what separates "the path encloses nothing" from
/// "tiny-skia refused to build the path", which are different reasons for the
/// same `None` and must not be conflated.
#[test]
fn test_zero_area_two_verb_clip_also_suppresses_ink() {
    let cov = plate_coverage(
        &page_with("q 0 0 200 200 re W n 50 50 m 60 60 l W n 0 0 0 1 k 0 0 200 200 re f Q"),
        "Black",
    );
    assert!(cov < 0.01, "a zero-area clip lays no ink; got {cov:.5}");
}

/// And the two surfaces must agree, which is the property that actually
/// failed: the page rendered blank while the plate rendered solid.
#[test]
fn test_page_and_the_plates_agree_about_a_degenerate_clip() {
    let clipped = "q 0 0 200 200 re W n 50 50 m W n 0 0 0 1 k 0 0 200 200 re f Q";
    let page = coverage(&page_with(clipped));
    let plate = plate_coverage(&page_with(clipped), "Black");
    assert!(
        (page - plate).abs() < 0.05,
        "the page shows {page:.5} of its area inked and the Black plate {plate:.5}"
    );
}
