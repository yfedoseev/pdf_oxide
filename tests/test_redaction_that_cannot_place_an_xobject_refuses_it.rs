//! Destructive redaction through the public content-stream entry point must
//! refuse a `Do` whose XObject it was never told how to place.
//!
//! A form XObject paints inside its `/BBox`, mapped by its `/Matrix` and then
//! the CTM (ISO 32000-1:2008 §8.10.1); only an image fills the unit square
//! under the CTM (§8.9.4). A caller that implements [`FontMetrics`] for its
//! own fonts, or builds [`FontInfoMetrics`] without attaching the page's
//! XObject resources, has told the engine nothing about `/Fm1`. Taking it for
//! an image judges a form the size of the page by a 1×1 square at its origin,
//! so the form's text inside the region is kept and the call reports success.
//! Where the engine cannot say what a `Do` paints, it has to refuse, as it
//! already does for a name the page's resources do not describe.

use std::collections::HashMap;

use pdf_oxide::redaction::text_engine::FontMetrics;
use pdf_oxide::redaction::{
    redact_content_stream, FontInfoMetrics, RedactionOptions, RedactionRegion, RegionSet,
};

/// Metrics for a caller's own fonts, and nothing else.
struct OwnFonts;
impl FontMetrics for OwnFonts {
    fn width(&self, _font: &str, _code: u32) -> f32 {
        500.0
    }
}

/// A form drawn at the origin, where its unit square misses the region.
const FORM_AT_ORIGIN: &[u8] = b"q 1 0 0 1 0 0 cm /Fm1 Do Q\n";

fn region() -> RegionSet {
    let mut rs = RegionSet::new(0);
    rs.push(RedactionRegion::from_rect(100.0, 100.0, 300.0, 300.0, Some([0.0, 0.0, 0.0])));
    rs
}

#[test]
fn test_redaction_that_cannot_place_an_xobject_refuses_it() {
    let opts = RedactionOptions::default();
    let own = redact_content_stream(FORM_AT_ORIGIN, &region(), &opts, &OwnFonts);
    assert!(
        matches!(own, Err(pdf_oxide::Error::Unsupported(_))),
        "a Do the caller's metrics cannot place was redacted as an image: {own:?}"
    );

    let without_resources = FontInfoMetrics::new(HashMap::new());
    let bare = redact_content_stream(FORM_AT_ORIGIN, &region(), &opts, &without_resources);
    assert!(
        matches!(bare, Err(pdf_oxide::Error::Unsupported(_))),
        "a Do with no XObject resources attached was redacted as an image: {bare:?}"
    );
}
