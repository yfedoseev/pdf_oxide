use super::*;

#[test]
fn test_watermark_new() {
    let wm = WatermarkAnnotation::new("TEST");
    assert_eq!(wm.text(), "TEST");
    assert_eq!(wm.opacity, 0.3);
    assert_eq!(wm.rotation, 0.0);
}

#[test]
fn test_watermark_confidential() {
    let wm = WatermarkAnnotation::confidential();
    assert_eq!(wm.text(), "CONFIDENTIAL");
    assert_eq!(wm.rotation, 45.0);
    assert_eq!(wm.color, (0.8, 0.0, 0.0));
}

#[test]
fn test_watermark_with_settings() {
    let wm = WatermarkAnnotation::new("DRAFT")
        .with_rect(Rect::new(100.0, 200.0, 400.0, 200.0))
        .with_opacity(0.5)
        .with_rotation(30.0)
        .with_font("Courier", 36.0)
        .with_color(0.0, 0.0, 1.0);

    assert_eq!(wm.opacity, 0.5);
    assert_eq!(wm.rotation, 30.0);
    assert_eq!(wm.font_name, "Courier");
    assert_eq!(wm.font_size, 36.0);
    assert_eq!(wm.color, (0.0, 0.0, 1.0));
}

#[test]
fn test_watermark_fixed_print() {
    let wm = WatermarkAnnotation::new("PRINT ONLY").fixed_print(true);
    assert!(wm.fixed_print.is_some());

    let wm2 = WatermarkAnnotation::new("NO PRINT").fixed_print(false);
    assert!(wm2.fixed_print.is_none());
}

#[test]
fn test_watermark_build() {
    let wm = WatermarkAnnotation::new("TEST").with_rect(Rect::new(100.0, 200.0, 300.0, 100.0));

    let page_ref = ObjectRef::new(5, 0);
    let dict = wm.build(page_ref);

    assert!(dict.contains_key("Type"));
    assert!(dict.contains_key("Subtype"));
    assert!(dict.contains_key("Rect"));
    assert!(dict.contains_key("AP"));

    if let Some(Object::Name(subtype)) = dict.get("Subtype") {
        assert_eq!(subtype, "Watermark");
    }
}

#[test]
fn test_watermark_with_fixed_print_build() {
    let wm = WatermarkAnnotation::new("PRINT ONLY")
        .with_rect(Rect::new(0.0, 0.0, 612.0, 792.0))
        .with_fixed_print(10.0, 20.0);

    let page_ref = ObjectRef::new(5, 0);
    let dict = wm.build(page_ref);

    assert!(dict.contains_key("FixedPrint"));

    if let Some(Object::Dictionary(fp)) = dict.get("FixedPrint") {
        assert!(fp.contains_key("H"));
        assert!(fp.contains_key("V"));
    }
}

#[test]
fn test_escape_pdf_string() {
    assert_eq!(escape_pdf_string("hello"), "hello");
    assert_eq!(escape_pdf_string("test(1)"), "test\\(1\\)");
    assert_eq!(escape_pdf_string("back\\slash"), "back\\\\slash");
}

#[test]
fn test_opacity_clamping() {
    let wm1 = WatermarkAnnotation::new("TEST").with_opacity(-0.5);
    assert_eq!(wm1.opacity, 0.0);

    let wm2 = WatermarkAnnotation::new("TEST").with_opacity(1.5);
    assert_eq!(wm2.opacity, 1.0);
}

/// A watermark's text reaches the page as the bytes its font decodes.
///
/// The appearance stream is shown with a Base-14 font through a literal
/// string, and the string took the text's UTF-8 bytes: `Café` became
/// `Caf\xC3\xA9`, which a single-byte font decodes as two characters
/// (`CafÃ©`), and the font dictionary named no encoding at all. The text
/// is now written as WinAnsi bytes — `é` is `\351` — under a font
/// dictionary that says WinAnsiEncoding.
#[test]
fn test_watermark_text_is_written_in_the_fonts_encoding() {
    let wm = WatermarkAnnotation::new("Café");
    let stream = wm.build_appearance_stream();
    assert!(!stream.windows(2).any(|w| w == [0xC3, 0xA9]), "raw UTF-8 in the stream");
    assert!(
        stream.windows(9).any(|w| w == b"(Caf\\351)"),
        "{}",
        String::from_utf8_lossy(&stream)
    );
    let dict = wm.build(ObjectRef::new(1, 0));
    let ap = format!("{dict:?}");
    assert!(ap.contains("WinAnsiEncoding"), "{ap}");
}
