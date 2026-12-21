use super::*;

#[test]
fn test_tiling_pattern_builder() {
    let content = PatternPresets::horizontal_stripes(10.0, 10.0, 5.0, Color::new(1.0, 0.0, 0.0));
    let (dict, _content) = TilingPatternBuilder::new()
        .bbox(0.0, 0.0, 10.0, 10.0)
        .step(10.0, 10.0)
        .colored()
        .content_bytes(content)
        .build();

    if let Object::Dictionary(d) = dict {
        assert!(d.contains_key("PatternType"));
        if let Some(Object::Integer(pt)) = d.get("PatternType") {
            assert_eq!(*pt, 1);
        }
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_shading_pattern_builder() {
    let dict = ShadingPatternBuilder::new()
        .shading_id(5)
        .matrix(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        .build();

    if let Object::Dictionary(d) = dict {
        assert!(d.contains_key("PatternType"));
        if let Some(Object::Integer(pt)) = d.get("PatternType") {
            assert_eq!(*pt, 2);
        }
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_pattern_presets() {
    let _ = PatternPresets::horizontal_stripes(10.0, 10.0, 5.0, Color::new(0.0, 0.0, 1.0));
    let _ = PatternPresets::checkerboard(5.0, Color::white(), Color::black());
    let _ = PatternPresets::dots(10.0, 2.0, Color::new(1.0, 0.0, 0.0));
    let _ = PatternPresets::diagonal_lines(10.0, 0.5, Color::black());
}
