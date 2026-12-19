//! An invalid code's length follows the best partially matching codespace
//! range.
//!
//! §9.7.6.3: "If the first byte extracted from the string to be shown does not
//! match the first byte of any codespace range, the range having the shortest
//! codes shall be chosen. Otherwise … the code accumulated so far shall be
//! matched against the beginnings of all longer codespace ranges until the
//! longest such partial match has been found. If multiple codespace ranges
//! have partial matches of the same length, the one having the shortest codes
//! shall be chosen." Recovery took one byte when no first byte matched, and on
//! a partial match took the shortest range whose first byte matched without
//! testing the longer prefixes.

use pdf_oxide::fonts::parse_cid_cmap;

fn cmap(ranges: &str) -> pdf_oxide::fonts::CidCMap {
    let n = ranges.matches('<').count() / 2;
    parse_cid_cmap(
        format!(
            "begincmap {n} begincodespacerange {ranges} endcodespacerange \
             1 begincidrange <8140> <817F> 1 endcidrange endcmap"
        )
        .as_bytes(),
    )
}

#[test]
fn test_no_first_byte_match_takes_the_shortest_codes() {
    // Two- and four-byte ranges only; 0x20 starts neither.
    let map = cmap("<8140> <9FFC> <A1A1A1A1> <FEFEFEFE>");
    assert_eq!(map.code_len_at(&[0x20, 0x41, 0x42, 0x43]), 2);
}

#[test]
fn test_the_longest_partial_match_decides_the_length() {
    // 0x81 0x30 matches the first two bytes of the four-byte range and only
    // the first byte of the two-byte range, so four bytes are consumed.
    let map = cmap("<8140> <81FE> <81308130> <8139FE39>");
    assert_eq!(map.code_len_at(&[0x81, 0x30, 0x00, 0x00, 0x41]), 4);
}

#[test]
fn test_equal_partial_matches_take_the_shorter_codes() {
    // One byte matches in both; the two-byte range wins the tie.
    let map = cmap("<8140> <81FE> <81308130> <8139FE39>");
    assert_eq!(map.code_len_at(&[0x81, 0x00, 0x00, 0x00]), 2);
}

#[test]
fn test_a_valid_code_is_unaffected() {
    let map = cmap("<00> <80> <8140> <9FFC>");
    assert_eq!(map.code_len_at(&[0x41, 0x81]), 1);
    assert_eq!(map.code_len_at(&[0x81, 0x40]), 2);
}
