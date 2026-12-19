#![no_main]

use libfuzzer_sys::fuzz_target;
use pdf_oxide::color::backend::TransformFlags;
use pdf_oxide::color::{CmykRetargetTransform, IccProfile, RenderingIntent, SrgbToCmykTransform};
use std::sync::Arc;

// Fuzzed bytes as an ICC CMYK printer profile, through the pure-Rust press
// transforms: the profile is read, a CMYK to CMYK transform into itself and
// an sRGB to CMYK transform are built for every rendering intent with and
// without black-point compensation, and a few colours are converted. The
// tables, curves and tag offsets all come from the input. No input may
// panic, overflow, hang or allocate past what its tag sizes allow; a
// profile that cannot be read gives no transform.
fuzz_target!(|data: &[u8]| {
    let Some(profile) = IccProfile::parse(data.to_vec(), 4) else {
        return;
    };
    let profile = Arc::new(profile);
    for intent in [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ] {
        for bpc in [false, true] {
            let flags = TransformFlags {
                black_point_compensation: bpc,
            };
            if let Some(t) = CmykRetargetTransform::new_with_flags(
                profile.clone(),
                profile.clone(),
                intent,
                flags,
            ) {
                for c in [[0.0; 4], [1.0; 4], [0.3, 0.6, 0.1, 0.9]] {
                    let out = t.retarget_pixel(c);
                    assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
                }
            }
            if let Some(t) = SrgbToCmykTransform::new_with_flags(profile.clone(), intent, flags) {
                for c in [[0.0; 3], [1.0; 3], [0.2, 0.5, 0.8]] {
                    let out = t.convert_pixel(c);
                    assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
                }
            }
        }
    }
});
