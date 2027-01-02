use std::collections::HashMap;
use std::sync::Arc;

use super::super::test_support::fixture_doc;
use super::*;
use crate::color::{IccProfile, RenderingIntent};
use crate::object::Object;

#[test]
fn context_carries_empty_color_spaces() {
    let doc = fixture_doc();
    let color_spaces = HashMap::new();
    let ctx = ResolutionContext::new(&doc, &color_spaces);
    assert_eq!(ctx.color_spaces.named("CS1"), None);
    assert!(ctx.output_intent_cmyk.is_none());
    assert_eq!(ctx.rendering_intent, RenderingIntent::RelativeColorimetric);
    assert!(ctx.default_gray.is_none());
    assert!(ctx.default_rgb.is_none());
    assert!(ctx.default_cmyk.is_none());
}

#[test]
fn context_borrows_color_space_map() {
    // The point of taking `&HashMap` is that the walker's page-scope
    // map is reused across intents; building a fresh context per
    // intent must be cheap (no clone).
    let doc = fixture_doc();
    let mut color_spaces = HashMap::new();
    color_spaces.insert("CS1".to_string(), Object::Name("DeviceCMYK".to_string()));

    let ctx = ResolutionContext::new(&doc, &color_spaces);
    let space = Object::Name("DeviceCMYK".to_string());
    assert_eq!(ctx.color_spaces.named("CS1"), Some(&space));
    // Re-build context — must still see the same entries through the
    // same borrow without any heap traffic.
    let ctx2 = ResolutionContext::new(&doc, &color_spaces);
    assert_eq!(ctx2.color_spaces.named("CS1"), Some(&space));
}

#[test]
fn context_carries_output_intent_when_set() {
    // Pin that the OutputIntent builder method actually attaches the
    // profile borrow to the context — the colour stage relies on
    // `ctx.output_intent_cmyk.is_some()` to decide whether to consult
    // the ICC path, so a no-op `with_output_intent` would silently
    // fall back to additive-clamp without anyone noticing.
    let doc = fixture_doc();
    let color_spaces = HashMap::new();
    let profile = Arc::new(
        IccProfile::parse(super::tests::header_only_cmyk_profile_bytes(), 4)
            .expect("header-only stub profile parses"),
    );
    let ctx = ResolutionContext::new(&doc, &color_spaces).with_output_intent(Some(&profile));
    assert!(ctx.output_intent_cmyk.is_some());
}

#[test]
fn with_rendering_intent_overrides_default() {
    let doc = fixture_doc();
    let color_spaces = HashMap::new();
    let ctx = ResolutionContext::new(&doc, &color_spaces)
        .with_rendering_intent(RenderingIntent::AbsoluteColorimetric);
    assert_eq!(ctx.rendering_intent, RenderingIntent::AbsoluteColorimetric);
}

#[test]
fn with_defaults_attaches_each_override_independently() {
    let doc = fixture_doc();
    let color_spaces = HashMap::new();
    let gray = Object::Name("DeviceGray".to_string());
    let cmyk = Object::Name("DeviceCMYK".to_string());
    let ctx =
        ResolutionContext::new(&doc, &color_spaces).with_defaults(Some(&gray), None, Some(&cmyk));
    assert!(ctx.default_gray.is_some());
    assert!(ctx.default_rgb.is_none());
    assert!(ctx.default_cmyk.is_some());
}

/// Header-only CMYK stub — same shape as the existing
/// `tests/test_icc_cmyk_conversion.rs` helper. qcms will reject it
/// at transform-build time (no tag table), so it's only useful as a
/// "profile-shaped" Arc for tests probing whether the context
/// carries the borrow at all.
pub(crate) fn header_only_cmyk_profile_bytes() -> Vec<u8> {
    let mut v = vec![0u8; 128];
    v[8..12].copy_from_slice(&0x04000000u32.to_be_bytes());
    v[12..16].copy_from_slice(b"prtr");
    v[16..20].copy_from_slice(b"CMYK");
    v[20..24].copy_from_slice(b"Lab ");
    v[36..40].copy_from_slice(b"acsp");
    v
}

/// A compiled transform from CMYK takes more than a megabyte. Past the limit colours are
/// converted as device colours, and a transform that is kept goes on being used.
#[test]
fn test_the_transforms_of_very_many_profiles_take_a_bounded_size() {
    crate::extractors::warnings::drain_global_warnings();
    let intent = RenderingIntent::Perceptual;
    let profiles: Vec<Arc<IccProfile>> = (0..40)
        .map(|i| {
            let mut bytes = header_only_cmyk_profile_bytes();
            bytes.extend([0, 0, 0, i]);
            Arc::new(IccProfile::parse(bytes, 4).expect("a profile"))
        })
        .collect();
    let cache = IccTransformCache::new();
    let first = cache.get_or_build(&profiles[0], intent);
    for profile in &profiles {
        cache.get_or_build(profile, intent);
    }
    assert_eq!(cache.build_count(), 10);
    assert!(Arc::ptr_eq(&first, &cache.get_or_build(&profiles[0], intent)));
    let further = cache.get_or_build(&profiles[39], intent);
    assert_eq!(
        further.convert_cmyk_pixel(0, 255, 0, 0),
        crate::extractors::images::cmyk_pixel_to_rgb(0, 255, 0, 0)
    );
    assert!(cache
        .get_or_build_srgb_to_cmyk(&profiles[0], intent)
        .is_none());
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let messages: Vec<String> = warnings.into_iter().map(|w| w.message).collect();
    assert_eq!(
        messages,
        [
            "the colour profiles of a page take more than 16777216 bytes compiled; colours of \
          further ones are converted without them"
        ]
    );
    cache.clear();
    cache.get_or_build(&profiles[39], intent);
    assert_eq!(cache.build_count(), 1);
}
