//! A transparency group's *result* is painted into its parent under the alpha
//! constant and blend mode that were in effect at the `Do`.
//!
//! ISO 32000-1:2008 §11.6.6 (`docs/spec/pdf.md`:24096) says of the group's
//! content stream:
//!
//! > Before execution of the transparency group XObject's content stream, the
//! > current blend mode in the graphics state shall be initialized to
//! > **Normal**, the current stroking and nonstroking alpha constants to 1.0,
//! > and the current soft mask to **None**.
//! >
//! > NOTE 1 The purpose of initializing these graphics state parameters at the
//! > beginning of execution is to ensure that they are not applied twice: once
//! > when member objects are painted into the group and again when the group is
//! > painted into the parent group or page.
//!
//! "Not applied twice" presupposes they are applied *once*. The renderer did
//! the resetting half — a group's members are painted at alpha 1.0 under
//! Normal — and then composited the finished group with `SourceOver` at full
//! opacity, so the invoking `/ca` and `/BM` were applied **zero** times.
//!
//! The case that exposed it has a dozen form XObjects carrying tensor-patch
//! meshes of near-black ink, each invoked under an ExtGState whose `/BM` is
//! `/Screen`. Screening near-black over the page leaves the page; painting it
//! Source-over buries the page under it. Ours came out much darker than MuPDF
//! and exactly neutral, which is what an opaque near-neutral mesh looks like.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A 100x100 page painted solid red, over which one form XObject is invoked
/// under `gs_entries`. `form_body` is the form's whole content stream.
///
/// `group` is the form's `/Group` entry, or `""` for a plain form XObject that
/// is not a transparency group at all. Object 7 is always written as a
/// non-isolated transparency group attributes dictionary, so `group` may name
/// it indirectly as `/Group 7 0 R`.
fn page_with_form(group: &str, gs_entries: &str, form_body: &str) -> Vec<u8> {
    let content = b"1 0 0 rg 0 0 100 100 re f\nq /GS0 gs /Fm0 Do Q\n".to_vec();
    let form = form_body.as_bytes().to_vec();

    let mut pdf = Vec::new();
    let mut off = [0usize; 9];
    macro_rules! push {
        ($s:expr) => {
            pdf.extend_from_slice($s.as_bytes())
        };
    }
    push!("%PDF-1.7\n");
    off[1] = pdf.len();
    push!("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    off[2] = pdf.len();
    push!("2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    off[3] = pdf.len();
    push!(
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
         /Contents 4 0 R /Resources << /XObject << /Fm0 5 0 R >> \
         /ExtGState << /GS0 6 0 R >> >> >>\nendobj\n"
    );
    off[4] = pdf.len();
    push!(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()));
    pdf.extend_from_slice(&content);
    push!("endstream\nendobj\n");
    off[5] = pdf.len();
    push!(format!(
        "5 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
         /Matrix [1 0 0 1 0 0] {group}/Length {} >>\nstream\n",
        form.len()
    ));
    pdf.extend_from_slice(&form);
    push!("endstream\nendobj\n");
    off[6] = pdf.len();
    push!(format!("6 0 obj\n<< /Type /ExtGState {gs_entries} >>\nendobj\n"));
    off[7] = pdf.len();
    push!("7 0 obj\n<< /Type /Group /S /Transparency /I false >>\nendobj\n");

    let xref = pdf.len();
    push!("xref\n0 8\n0000000000 65535 f \r\n");
    for o in off.iter().take(8).skip(1) {
        push!(format!("{o:010} 00000 n \r\n"));
    }
    push!(format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"));
    pdf
}

/// The RGB the page carries at its centre.
fn centre_rgb(group: &str, gs_entries: &str, form_body: &str) -> [u8; 3] {
    let bytes = page_with_form(group, gs_entries, form_body);
    let doc = PdfDocument::from_bytes(bytes).expect("synthetic PDF parses");
    let img = render_page(&doc, 0, &RenderOptions::default()).expect("page renders");
    let px = image::load_from_memory(&img.data)
        .expect("PNG decodes")
        .to_rgb8();
    let p = px.get_pixel(px.width() / 2, px.height() / 2);
    [p[0], p[1], p[2]]
}

const NON_ISOLATED: &str = "/Group << /Type /Group /S /Transparency /I false >> ";
const ISOLATED: &str = "/Group << /Type /Group /S /Transparency /I true >> ";
/// The same non-isolated group, named through an indirect reference — which is
/// how Illustrator-produced files write it.
const INDIRECT: &str = "/Group 7 0 R ";
const BLACK: &str = "0 0 0 rg 0 0 100 100 re f\n";
const WHITE: &str = "1 1 1 rg 0 0 100 100 re f\n";
/// White painted first, then black over all of it. The group's *result* is
/// black; the two fills taken individually are not. Screening the result
/// leaves the red page, screening them one at a time leaves white — so this
/// body, unlike a single fill, tells grouping from no grouping.
const WHITE_THEN_BLACK: &str = "1 1 1 rg 0 0 100 100 re f\n0 0 0 rg 0 0 100 100 re f\n";

/// `|a - b|` per channel, the largest of the three.
fn max_delta(a: [u8; 3], b: [u8; 3]) -> i32 {
    (0..3)
        .map(|i| (a[i] as i32 - b[i] as i32).abs())
        .max()
        .expect("three channels")
}

// ---------------------------------------------------------------------------
// The premise: without a blend mode or an alpha the group is opaque black.
// If this ever stops holding, every assertion below is measuring the wrong
// thing, so it is asserted rather than assumed.
// ---------------------------------------------------------------------------

#[test]
fn test_plain_group_paints_its_own_opaque_colour() {
    let got = centre_rgb(NON_ISOLATED, "/BM /Normal /ca 1.0", BLACK);
    assert!(
        max_delta(got, [0, 0, 0]) <= 2,
        "a group with no blend mode and no alpha should paint its own black \
         over the red page, got {got:?}"
    );
}

// ---------------------------------------------------------------------------
// The defect: the invoking blend mode.
// ---------------------------------------------------------------------------

#[test]
fn test_non_isolated_group_screens_against_the_page() {
    // Screen(black, red) = red — §11.3.5.2, B(cb, cs) = cb + cs - cb*cs.
    let got = centre_rgb(NON_ISOLATED, "/BM /Screen /ca 1.0", BLACK);
    assert!(
        max_delta(got, [255, 0, 0]) <= 2,
        "screening a black group over a red page must leave the page red, \
         got {got:?}"
    );
}

#[test]
fn test_isolated_group_screens_against_the_page() {
    let got = centre_rgb(ISOLATED, "/BM /Screen /ca 1.0", BLACK);
    assert!(
        max_delta(got, [255, 0, 0]) <= 2,
        "isolation changes the group's initial backdrop, not the blend mode \
         its result is composited under, got {got:?}"
    );
}

#[test]
fn test_group_multiplies_against_the_page() {
    // Multiply(white, red) = red. The direction is the opposite of Screen's,
    // so a fix that hardcodes one mode cannot pass both.
    let got = centre_rgb(NON_ISOLATED, "/BM /Multiply /ca 1.0", WHITE);
    assert!(
        max_delta(got, [255, 0, 0]) <= 2,
        "multiplying a white group over a red page must leave the page red, \
         got {got:?}"
    );
}

// ---------------------------------------------------------------------------
// The defect: the invoking alpha constant.
// ---------------------------------------------------------------------------

#[test]
fn test_group_composites_at_the_alpha_that_invoked_it() {
    let got = centre_rgb(NON_ISOLATED, "/BM /Normal /ca 0.5", BLACK);
    assert!(
        (got[0] as i32 - 128).abs() <= 4 && got[1] <= 4 && got[2] <= 4,
        "a black group at /ca 0.5 over a red page is half-way between them, \
         got {got:?}"
    );
}

#[test]
fn test_group_at_zero_alpha_paints_nothing() {
    let got = centre_rgb(NON_ISOLATED, "/BM /Normal /ca 0.0", BLACK);
    assert!(
        max_delta(got, [255, 0, 0]) <= 2,
        "a group at /ca 0 must leave the page untouched, got {got:?}"
    );
}

// ---------------------------------------------------------------------------
// Negative controls: the things that must NOT change.
// ---------------------------------------------------------------------------

#[test]
fn test_form_that_is_not_a_group_still_blends_per_object() {
    // §11.6.6: "An ordinary form XObject — one having no Group entry — shall
    // not be subject to any grouping behaviour"; its fill inherits the blend
    // mode and blends itself. Screen(black, red) = red by that route too, so
    // the observable stays put — this test exists to catch a fix that starts
    // treating every form as a group and applies the mode a second time.
    let got = centre_rgb("", "/BM /Screen /ca 1.0", BLACK);
    assert!(
        max_delta(got, [255, 0, 0]) <= 2,
        "a plain form's own fill screens over the page, got {got:?}"
    );
}

#[test]
fn test_group_does_not_apply_its_invoking_alpha_twice() {
    // The reset half of §11.6.6 — members painted at 1.0, the result at 0.5.
    // Applying /ca at both ends would give 0.25 and a centre near [191, 0, 0].
    let got = centre_rgb(NON_ISOLATED, "/BM /Normal /ca 0.5", BLACK);
    assert!(
        got[0] < 160,
        "0.5 applied twice leaves the page too red; expected ~128, got {got:?}"
    );
}

#[test]
fn test_group_dictionary_written_as_a_reference_is_still_a_group() {
    // §7.3.10 (`docs/spec/pdf.md`:2032): "Except were documented to the
    // contrary any object value may be a direct or an indirect reference."
    // `/Group` was matched with `as_dict()` against the *unresolved* entry, so
    // a form whose group attributes live in their own object — the usual
    // Illustrator shape — was not recognised as a transparency group at all.
    //
    // `WHITE_THEN_BLACK` is what makes this measurable: a single black fill
    // screens to red down both paths, grouped or not, and would pass this
    // test without the entry ever being resolved.
    let indirect = centre_rgb(INDIRECT, "/BM /Screen /ca 1.0", WHITE_THEN_BLACK);
    let inline = centre_rgb(NON_ISOLATED, "/BM /Screen /ca 1.0", WHITE_THEN_BLACK);
    assert_eq!(
        indirect, inline,
        "the same group dictionary must behave the same whether it is written \
         inline or as `7 0 R`"
    );
    assert!(
        max_delta(indirect, [255, 0, 0]) <= 2,
        "the group's result is black, and screening black over red leaves red; \
         got {indirect:?}"
    );
}

#[test]
fn test_form_that_is_not_a_group_screens_each_object_separately() {
    // The control for the test above, and the reason its fixture is two
    // fills: with no `/Group` entry at all there is no group result to
    // composite, so the white fill screens the page to white and the black
    // fill screens against that white. A fix that resolved `/Group` by
    // treating every form as a group would turn this red.
    let got = centre_rgb("", "/BM /Screen /ca 1.0", WHITE_THEN_BLACK);
    assert!(
        max_delta(got, [255, 255, 255]) <= 2,
        "an ordinary form XObject is not subject to grouping behaviour \
         (\u{a7}11.6.6), got {got:?}"
    );
}
