use super::{fnv1a_64, sketch_column, word_sketch, SKETCH_K};

#[test]
fn test_a_sketch_keeps_the_smallest_distinct_word_hashes() {
    let text: String = (0..1000).map(|i| format!("w{i} w{i} ")).collect();
    let sketch = word_sketch(&text);
    assert_eq!(sketch.len(), SKETCH_K);
    assert!(sketch.windows(2).all(|w| w[0] < w[1]), "not ascending and distinct");
    let mut all: Vec<u64> = (0..1000)
        .map(|i| fnv1a_64(format!("w{i}").as_bytes()) >> 16)
        .collect();
    all.sort_unstable();
    all.dedup();
    assert_eq!(sketch, all[..SKETCH_K]);
}

#[test]
fn test_glued_words_change_the_sketch() {
    assert_ne!(word_sketch("one two three"), word_sketch("one twothree"));
    assert_eq!(word_sketch("one  two\nthree"), word_sketch("three two one"));
}

#[test]
fn test_a_document_without_words_has_an_empty_sketch() {
    assert_eq!(sketch_column(" \n\t"), "-");
    assert_eq!(sketch_column("a").len(), 12);
}

/// The published FNV-1a 64 test values, and a non-ASCII string's: the
/// hash is a fixed function of the text's bytes.
#[test]
fn test_the_text_hash_is_fnv1a_64_of_the_utf8_bytes() {
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a_64(b"abc"), 0xe71f_a219_0541_574b);
    assert_eq!(fnv1a_64("日本語 ✓ é".as_bytes()), 0x2c47_e80a_e5ed_1388);
}
