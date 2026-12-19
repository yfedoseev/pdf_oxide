//! The library's own CMYK to CMYK and sRGB to CMYK transforms land where
//! Little CMS lands, on a grid of colours, for every rendering intent with
//! and without black-point compensation.
//!
//! Built only where both are present (`icc-lcms2` and `test-support`): the
//! public transforms are then Little CMS's, and the library's own are
//! reached through `own_cmyk_retarget` and `own_srgb_to_cmyk`. The
//! profiles are the synthetic printers of `tests/common/press_profiles.rs`.
//! Results are compared as the colour the destination prints, in CIE ΔE
//! (CIE76), the difference a press would show. The reference is Little CMS
//! with its optimisation off: optimised, it samples an 8-bit transform on a
//! grid of its own and interpolates in it, an approximation of the profiles'
//! tables rather than their evaluation.

#![cfg(all(feature = "icc-lcms2", feature = "icc-qcms", feature = "test-support"))]

mod common;

use common::press_profiles::{print, printer};
use pdf_oxide::color::backend::TransformFlags;
use pdf_oxide::color::{own_cmyk_retarget, own_srgb_to_cmyk, IccProfile, RenderingIntent};
use std::sync::Arc;

const INTENTS: [RenderingIntent; 4] = [
    RenderingIntent::Perceptual,
    RenderingIntent::RelativeColorimetric,
    RenderingIntent::Saturation,
    RenderingIntent::AbsoluteColorimetric,
];

/// Mean and largest ΔE allowed between the two engines' results: both
/// evaluate the same tables, and differ by the rounding of a plate level.
const MEAN_DE: f64 = 0.1;
const MAX_DE: f64 = 1.0;

fn lcms_intent(intent: RenderingIntent) -> lcms2::Intent {
    match intent {
        RenderingIntent::Perceptual => lcms2::Intent::Perceptual,
        RenderingIntent::RelativeColorimetric => lcms2::Intent::RelativeColorimetric,
        RenderingIntent::Saturation => lcms2::Intent::Saturation,
        RenderingIntent::AbsoluteColorimetric => lcms2::Intent::AbsoluteColorimetric,
    }
}

/// Little CMS evaluating the profiles' tables for every pixel, 8 bits a
/// channel in and out as the library's transforms are.
fn reference<const N: usize>(
    src: &lcms2::Profile,
    src_format: lcms2::PixelFormat,
    dst: &[u8],
    intent: RenderingIntent,
    bpc: bool,
) -> impl Fn([f32; N]) -> [f32; 4] {
    let dst = lcms2::Profile::new_icc(dst).expect("Little CMS reads the printer");
    let flags = if bpc {
        lcms2::Flags::NO_OPTIMIZE | lcms2::Flags::BLACKPOINT_COMPENSATION
    } else {
        lcms2::Flags::NO_OPTIMIZE
    };
    let t = lcms2::Transform::<[u8; N], [u8; 4]>::new_flags(
        src,
        src_format,
        &dst,
        lcms2::PixelFormat::CMYK_8,
        lcms_intent(intent),
        flags,
    )
    .expect("Little CMS builds it");
    move |v: [f32; N]| {
        let mut out = [[0u8; 4]];
        t.transform_pixels(&[v.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8)], &mut out);
        out[0].map(|x| x as f32 / 255.0)
    }
}

fn de(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}

fn grid4(steps: usize) -> Vec<[f32; 4]> {
    let v = |i: usize| i as f32 / (steps - 1) as f32;
    let mut out = Vec::new();
    for c in 0..steps {
        for m in 0..steps {
            for y in 0..steps {
                for k in 0..steps {
                    out.push([v(c), v(m), v(y), v(k)]);
                }
            }
        }
    }
    out
}

#[test]
fn test_cmyk_to_cmyk_lands_where_the_c_colour_engine_lands() {
    let (src_bytes, dst_bytes) = (printer(0.95, 0.02, 0.15), printer(0.85, 0.12, 0.15));
    let lcms_src = lcms2::Profile::new_icc(&src_bytes).expect("Little CMS reads the printer");
    let src = Arc::new(IccProfile::parse(src_bytes, 4).unwrap());
    let dst = Arc::new(IccProfile::parse(dst_bytes.clone(), 4).unwrap());
    let mut failures = Vec::new();
    for intent in INTENTS {
        for bpc in [false, true] {
            let flags = TransformFlags {
                black_point_compensation: bpc,
            };
            let theirs =
                reference::<4>(&lcms_src, lcms2::PixelFormat::CMYK_8, &dst_bytes, intent, bpc);
            let ours = own_cmyk_retarget(&src, &dst, intent, flags).expect("the library builds it");
            let (mut sum, mut worst, mut n) = (0.0, (0.0, [0.0f32; 4]), 0usize);
            let mut plates = [0.0f32; 4];
            for c in grid4(6) {
                let (o, t) = (ours(c), theirs(c));
                for i in 0..4 {
                    plates[i] = plates[i].max((o[i] - t[i]).abs() * 255.0);
                }
                let d = de(
                    print(o.map(f64::from), 0.85, 0.12, 0.0),
                    print(t.map(f64::from), 0.85, 0.12, 0.0),
                );
                sum += d;
                n += 1;
                if d > worst.0 {
                    worst = (d, c);
                }
            }
            let mean = sum / n as f64;
            println!(
                "CMYK to CMYK {intent:?} bpc={bpc}: mean ΔE {mean:.2}, worst {:.2} at {:?} \
                 (ours {:?}, reference {:?}), largest plate gap in levels {plates:?}",
                worst.0,
                worst.1,
                ours(worst.1).map(|x| (x * 255.0).round()),
                theirs(worst.1).map(|x| (x * 255.0).round())
            );
            if mean > MEAN_DE || worst.0 > MAX_DE {
                failures.push(format!(
                    "{intent:?} bpc={bpc}: mean ΔE {mean:.2}, worst {:.2} at {:?}",
                    worst.0, worst.1
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn test_srgb_to_cmyk_lands_where_the_c_colour_engine_lands() {
    let dst_bytes = printer(0.85, 0.12, 0.15);
    let dst = Arc::new(IccProfile::parse(dst_bytes.clone(), 4).unwrap());
    let srgb = lcms2::Profile::new_srgb();
    let steps = 9;
    let mut failures = Vec::new();
    for intent in INTENTS {
        for bpc in [false, true] {
            let flags = TransformFlags {
                black_point_compensation: bpc,
            };
            let theirs = reference::<3>(&srgb, lcms2::PixelFormat::RGB_8, &dst_bytes, intent, bpc);
            let ours = own_srgb_to_cmyk(&dst, intent, flags).expect("the library builds it");
            let (mut sum, mut worst, mut n) = (0.0, (0.0f64, [0.0f32; 3]), 0usize);
            let mut plates = [0.0f32; 4];
            for r in 0..steps {
                for g in 0..steps {
                    for b in 0..steps {
                        let rgb = [r, g, b].map(|v| v as f32 / (steps - 1) as f32);
                        let (o, t) = (ours(rgb), theirs(rgb));
                        for i in 0..4 {
                            plates[i] = plates[i].max((o[i] - t[i]).abs() * 255.0);
                        }
                        let d = de(
                            print(o.map(f64::from), 0.85, 0.12, 0.0),
                            print(t.map(f64::from), 0.85, 0.12, 0.0),
                        );
                        sum += d;
                        n += 1;
                        if d > worst.0 {
                            worst = (d, rgb);
                        }
                    }
                }
            }
            let mean = sum / n as f64;
            println!(
                "sRGB to CMYK {intent:?} bpc={bpc}: mean ΔE {mean:.2}, worst {:.2} at {:?} \
                 (ours {:?}, reference {:?}), largest plate gap in levels {plates:?}",
                worst.0,
                worst.1,
                ours(worst.1).map(|x| (x * 255.0).round()),
                theirs(worst.1).map(|x| (x * 255.0).round())
            );
            if mean > MEAN_DE || worst.0 > MAX_DE {
                failures.push(format!(
                    "{intent:?} bpc={bpc}: mean ΔE {mean:.2}, worst {:.2} at {:?}",
                    worst.0, worst.1
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
