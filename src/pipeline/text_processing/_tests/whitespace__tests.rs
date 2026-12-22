use super::*;

#[test]
fn test_normalize_single_space() {
    let normalizer = WhitespaceNormalizer::new(false);
    assert_eq!(normalizer.normalize("hello world"), "hello world");
}

#[test]
fn test_normalize_multiple_spaces() {
    let normalizer = WhitespaceNormalizer::new(false);
    assert_eq!(normalizer.normalize("hello   world"), "hello world");
}

#[test]
fn test_normalize_tabs() {
    let normalizer = WhitespaceNormalizer::new(false);
    assert_eq!(normalizer.normalize("hello\t\tworld"), "hello world");
}

#[test]
fn test_preserve_layout_mode() {
    let normalizer = WhitespaceNormalizer::new(true);
    let text = "hello   world";
    assert_eq!(normalizer.normalize(text), text);
}
