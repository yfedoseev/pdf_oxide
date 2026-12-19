//! A watermark or form appearance character WinAnsi cannot encode is
//! reported.
//!
//! Watermark and form-field appearance streams draw their text in a simple
//! font with WinAnsiEncoding (ISO 32000-1 §9.6.6.4), so a character outside
//! it is written as `?`. The page content path reports that substitution; these
//! two wrote it with only a log line, which a caller never sees.

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::object::ObjectRef;
use pdf_oxide::writer::WatermarkAnnotation;

fn dropped_building(text: &str) -> Vec<String> {
    let _ = drain_global_warnings();
    WatermarkAnnotation::new(text).build(ObjectRef::new(3, 0));
    drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::GlyphDropped)
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_watermark_character_outside_winansi_is_reported() {
    let dropped = dropped_building("機密 CONFIDENTIAL");
    assert!(
        dropped.iter().any(|m| m.contains("U+6A5F")),
        "no GlyphDropped warning for U+6A5F: {dropped:?}"
    );
    // **The control.** Text WinAnsi covers raises nothing.
    assert!(dropped_building("Café CONFIDENTIAL").is_empty());
}
