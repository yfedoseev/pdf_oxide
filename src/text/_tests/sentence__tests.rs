use super::*;

#[test]
fn test_sentence_ends_of_every_script_end_a_sentence() {
    for c in [
        '.', '!', '?', '。', '！', '？', '।', '॥', '؟', '۔', '።', '၊', '។',
    ] {
        assert!(ends_sentence(c), "{c}");
    }
    for c in [',', ';', ':', '、', '，', '-', 'a', '河'] {
        assert!(!ends_sentence(c), "{c}");
    }
}
