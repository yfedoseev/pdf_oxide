//! A subset font's six-letter tag (`ABCDEF+Name`, Section 9.6.4) is derived
//! from the font program and the used glyph ids with a fixed, specified
//! algorithm, so the same document written by any toolchain carries the same
//! `/BaseFont` name, and two different fonts sharing a name and glyph ids —
//! different subsets — carry different tags.
//!
//! The tag is the first eight bytes (big-endian) of the SHA-256 digest of the
//! font program's 32-byte SHA-256 followed by the ascending glyph ids, each
//! as a big-endian `u16`, written as six base-26 letters, least significant
//! first. A tag taken from the standard library's `DefaultHasher` differs
//! from this value and may change between Rust releases.

use pdf_oxide::writer::EmbeddedFont;
use sha2::{Digest, Sha256};
use std::path::Path;

const FONT: &str = "tests/fixtures/fonts/DejaVuSans.ttf";

fn expected_tag(program: &[u8], glyphs: impl IntoIterator<Item = u16>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(&Sha256::digest(program)[..]);
    for gid in glyphs {
        hasher.update(gid.to_be_bytes());
    }
    let digest = hasher.finalize();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    let mut h = u64::from_be_bytes(head);
    let mut tag = String::with_capacity(6);
    for _ in 0..6 {
        tag.push(((h % 26) as u8 + b'A') as char);
        h /= 26;
    }
    tag
}

fn tag_of(name: &str) -> &str {
    name.split_once('+').expect("subset name has a tag").0
}

#[test]
fn test_subset_tag_of_an_embedded_font_follows_its_program_and_glyph_ids() {
    let program = std::fs::read(FONT).expect("fixture font reads");
    let mut font = EmbeddedFont::from_file(Path::new(FONT)).expect("fixture font parses");
    font.use_string("HIJ");
    let glyphs: Vec<u16> = font.used_glyphs().iter().copied().collect();
    assert_eq!(glyphs.len(), 3, "three distinct glyphs recorded");

    let name = font.subset_name().to_string();
    assert_eq!(
        tag_of(&name),
        expected_tag(&program, glyphs),
        "subset tag is not derived from SHA-256 of the font program and glyph ids"
    );
}

#[test]
fn test_same_glyphs_give_the_same_subset_tag_in_two_fonts() {
    let load = || EmbeddedFont::from_file(Path::new(FONT)).expect("fixture font parses");
    let mut a = load();
    let mut b = load();
    a.use_string("HIJ");
    b.use_string("JIH");
    assert_eq!(a.subset_name(), b.subset_name());
}

/// Two font programs under one name with the same glyph ids are different
/// subsets, so they must not share a tag. The second program is the first
/// with four bytes appended past its tables, so its glyphs are the same.
#[test]
fn test_two_font_programs_with_one_name_and_the_same_glyphs_get_different_tags() {
    let program = std::fs::read(FONT).expect("fixture font reads");
    let mut altered = program.clone();
    altered.extend_from_slice(&[0, 0, 0, 0]);

    let mut a = EmbeddedFont::from_data(Some("SharedName".to_string()), program)
        .expect("fixture font parses");
    let mut b = EmbeddedFont::from_data(Some("SharedName".to_string()), altered)
        .expect("altered font parses");
    a.use_string("HIJ");
    b.use_string("HIJ");
    assert_eq!(a.used_glyphs(), b.used_glyphs(), "both record the same glyph ids");

    let (name_a, name_b) = (a.subset_name().to_string(), b.subset_name().to_string());
    assert_ne!(tag_of(&name_a), tag_of(&name_b), "{name_a} vs {name_b}");
}
