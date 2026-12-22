use super::*;

fn base() -> PageSignals {
    PageSignals {
        text_glyph_count: 0,
        text_area_ratio: 0.0,
        image_area_ratio: 0.0,
        codec: ImageCodecClass::None,
        invisible_text_ratio: 0.0,
        garbled_ratio: 0.0,
        fragmented_word_ratio: 0.0,
        consecutive_repeat_ratio: 0.0,
        vector_path_density: 0.0,
        vector_path_count: 0,
        has_reliable_structure: false,
        producer_prior: ProducerPrior::Unknown,
        page_is_empty: false,
    }
}

/// The outlined-text branch keys on path *density*, which is
/// `paths / (paths + glyphs + images)` and so saturates at 1.0 the moment a
/// page has no glyphs and no images — four drawings score exactly what four
/// thousand outlined glyphs would. The count is what separates them.
#[test]
fn test_handful_of_paths_is_artwork_not_outlined_text() {
    let mut s = base();
    s.vector_path_density = 1.0;
    s.vector_path_count = 4;
    let (kind, _, _) = classify_from_signals(&s, &AutoExtractOptions::default());
    assert_ne!(
        kind,
        PageKind::Scanned,
        "four vector paths and no raster is artwork; OCR recovers nothing"
    );
}

/// The control: outlined text still routes to OCR, so the fix cannot pass
/// by disabling the branch. Text converted to outlines emits at least one
/// path per glyph, so its count is high.
#[test]
fn outlined_text_is_still_an_ocr_candidate() {
    let mut s = base();
    s.vector_path_density = 1.0;
    s.vector_path_count = 2400;
    let (kind, _, reason) = classify_from_signals(&s, &AutoExtractOptions::default());
    assert_eq!(kind, PageKind::Scanned, "a page of outlined glyphs still needs OCR");
    assert_eq!(reason, ReasonCode::NoTextLayerPresent);
}

/// The terminal fallback claimed "some raster" and never tested it.
#[test]
fn no_text_and_no_raster_is_not_a_scan() {
    let s = base();
    let (kind, _, _) = classify_from_signals(&s, &AutoExtractOptions::default());
    assert_eq!(
        kind,
        PageKind::Empty,
        "no text and no image: nothing to extract and nothing for OCR to read"
    );
}

/// But an image whose placement cannot be measured is still a raster.
#[test]
fn test_unmeasurable_image_is_still_a_scan() {
    let mut s = base();
    s.codec = ImageCodecClass::Dct;
    s.image_area_ratio = 0.0;
    let (kind, _, _) = classify_from_signals(&s, &AutoExtractOptions::default());
    assert_eq!(
        kind,
        PageKind::Scanned,
        "gating on measured area alone would report a real scan as needing no OCR"
    );
}
