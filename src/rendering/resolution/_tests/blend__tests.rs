use super::*;

fn gs_with(mode: &str) -> GraphicsState {
    let mut gs = GraphicsState::new();
    gs.blend_mode = mode.to_string();
    gs
}

#[test]
fn normal_maps_to_source_over() {
    let plan = BlendResolver::new().resolve(&gs_with("Normal"));
    match plan {
        BlendPlan::Native(tiny_skia::BlendMode::SourceOver) => {},
        other => panic!("expected SourceOver, got {other:?}"),
    }
}

#[test]
fn multiply_screen_overlay_map_to_native() {
    for (name, expected) in [
        ("Multiply", tiny_skia::BlendMode::Multiply),
        ("Screen", tiny_skia::BlendMode::Screen),
        ("Overlay", tiny_skia::BlendMode::Overlay),
        ("Darken", tiny_skia::BlendMode::Darken),
        ("Lighten", tiny_skia::BlendMode::Lighten),
        ("ColorDodge", tiny_skia::BlendMode::ColorDodge),
        ("ColorBurn", tiny_skia::BlendMode::ColorBurn),
        ("HardLight", tiny_skia::BlendMode::HardLight),
        ("SoftLight", tiny_skia::BlendMode::SoftLight),
        ("Difference", tiny_skia::BlendMode::Difference),
        ("Exclusion", tiny_skia::BlendMode::Exclusion),
    ] {
        let plan = BlendResolver::new().resolve(&gs_with(name));
        match plan {
            BlendPlan::Native(m) => assert_eq!(m, expected, "for mode {name}"),
            BlendPlan::Simulated(_) => panic!("{name} should be native"),
        }
    }
}

#[test]
fn non_separable_modes_are_simulated() {
    for name in ["Hue", "Saturation", "Color", "Luminosity"] {
        let plan = BlendResolver::new().resolve(&gs_with(name));
        match plan {
            BlendPlan::Simulated(mode) => assert_eq!(mode, name),
            other => panic!("{name} unexpectedly: {other:?}"),
        }
    }
}

/// Table 136: `Compatible` is the same as Normal.
#[test]
fn compatible_is_normal() {
    match BlendResolver::new().resolve(&gs_with("Compatible")) {
        BlendPlan::Native(tiny_skia::BlendMode::SourceOver) => {},
        other => panic!("expected SourceOver, got {other:?}"),
    }
}

#[test]
fn unknown_mode_defaults_to_source_over() {
    // ISO 32000-1 §11.3.5: "If the value is not recognised, the result
    // shall be the default behavior of Normal."
    let plan = BlendResolver::new().resolve(&gs_with("WhateverNotReal"));
    match plan {
        BlendPlan::Native(tiny_skia::BlendMode::SourceOver) => {},
        other => panic!("expected SourceOver for unknown mode, got {other:?}"),
    }
}
