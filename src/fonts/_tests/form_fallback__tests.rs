use super::*;

#[test]
fn latin_needs_no_fallback() {
    assert_eq!(classify('A'), None);
    assert_eq!(classify('ñ'), None); // U+00F1, within Latin-1
}

#[cfg(feature = "cjk-form-fonts")]
#[test]
fn a_script_the_bundled_faces_lack_has_no_face() {
    assert_eq!(classify('\u{0628}'), Some(Fallback::Cjk));
    assert_eq!(face_for('\u{0628}'), None);
    assert_eq!(face_for('\u{6771}'), Some(Fallback::Cjk));
}

#[cfg(not(feature = "cjk-form-fonts"))]
#[test]
fn without_a_face_the_flatten_path_can_embed_no_character_has_one() {
    assert_eq!(face_for('\u{6771}'), None);
}

#[test]
fn a_winansi_character_beyond_latin_one_needs_no_fallback() {
    for c in ['\u{20ac}', '\u{201c}', '\u{2014}', '\u{160}', '\u{153}'] {
        assert_eq!(classify(c), None, "{c:?}");
    }
    assert_eq!(classify('\u{3a9}'), Some(Fallback::Cjk));
}

#[test]
fn cjk_and_emoji_classified() {
    assert_eq!(classify('や'), Some(Fallback::Cjk));
    assert_eq!(classify('東'), Some(Fallback::Cjk));
    assert_eq!(classify('🍺'), Some(Fallback::Emoji));
}

#[test]
fn runs_split_mixed_cjk_emoji() {
    let runs = split_runs("やまだ🍺A");
    let classes: Vec<_> = runs.iter().map(|r| r.fallback).collect();
    assert_eq!(classes, vec![Some(Fallback::Cjk), Some(Fallback::Emoji), None]);
    assert_eq!(runs[0].text, "やまだ");
    assert_eq!(runs[1].text, "🍺");
    assert_eq!(runs[2].text, "A");
}
