use super::*;

#[test]
fn music_font_needles_match_case_insensitive() {
    assert!(is_music_font_name("Maestro"));
    assert!(is_music_font_name("maestro"));
    assert!(is_music_font_name("MAESTRO"));
    assert!(is_music_font_name("XVSURQ+Maestro"));
    assert!(is_music_font_name("ABCDEF+Bravura-Regular"));
    assert!(is_music_font_name("Sonata"));
    assert!(is_music_font_name("Emmentaler-20"));
}

#[test]
fn music_font_needles_reject_general_fonts() {
    assert!(!is_music_font_name("Times New Roman"));
    assert!(!is_music_font_name("Calibri"));
    assert!(!is_music_font_name("Helvetica"));
    assert!(!is_music_font_name("ABCDEF+TeXGyreTermes-Regular"));
    assert!(!is_music_font_name("Arial"));
    assert!(!is_music_font_name(""));
}
