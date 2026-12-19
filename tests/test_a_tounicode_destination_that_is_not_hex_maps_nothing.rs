//! A `bfchar` or `bfrange` destination must be hexadecimal digits
//! (ISO 32000-1:2008 §7.3.4.3). One that is not — an invalid byte, a
//! multi-byte character, a sign — is dropped like any entry that cannot be
//! parsed; it neither panics nor maps a code to something it never wrote, and
//! the valid entries around it still map.

use pdf_oxide::fonts::cmap::parse_tounicode_cmap;

fn cmap(sections: &[u8]) -> pdf_oxide::fonts::cmap::CMap {
    let mut data = b"begincmap\n".to_vec();
    data.extend_from_slice(sections);
    data.extend_from_slice(b"\nendcmap\n");
    parse_tounicode_cmap(&data).expect("a CMap with a bad entry still parses")
}

fn text(cmap: &pdf_oxide::fonts::cmap::CMap, code: u32) -> Option<String> {
    cmap.get(&code).map(|s| s.into_owned())
}

/// A bad destination of every length the parser branches on, in `bfchar`,
/// followed by one good entry that must survive.
#[test]
fn test_a_bfchar_destination_with_a_non_hex_byte_is_dropped() {
    for bad in [
        &b"0041004\xFF42"[..],
        &b"\xFF"[..],
        &b"00\xFF0041"[..],
        &b"004\xFF0042"[..],
        "0041004é42".as_bytes(),
        "日本語日本語".as_bytes(),
        "😀😀".as_bytes(),
        &b"00410042004\xFF"[..],
    ] {
        let mut sections = b"1 beginbfchar\n<0001> <".to_vec();
        sections.extend_from_slice(bad);
        sections.extend_from_slice(b">\n<0002> <0042>\nendbfchar");
        let map = cmap(&sections);
        assert_eq!(text(&map, 1), None, "bad destination {bad:?}");
        assert_eq!(text(&map, 2).as_deref(), Some("B"), "the next entry survives {bad:?}");
    }
}

#[test]
fn test_a_bfrange_destination_with_a_non_hex_byte_is_dropped() {
    for bad in [
        &b"0041004\xFF42"[..],
        "0041004é42".as_bytes(),
        &b"\xFF\xFF"[..],
    ] {
        // Sequential form.
        let mut seq = b"1 beginbfrange\n<0010> <0012> <".to_vec();
        seq.extend_from_slice(bad);
        seq.extend_from_slice(b">\nendbfrange\n1 beginbfchar\n<0002> <0042>\nendbfchar");
        let map = cmap(&seq);
        assert_eq!(text(&map, 0x10), None, "sequential {bad:?}");
        assert_eq!(text(&map, 2).as_deref(), Some("B"));

        // Array form: the bad member maps nothing, its neighbours do.
        let mut arr = b"1 beginbfrange\n<0010> <0012> [<0041> <".to_vec();
        arr.extend_from_slice(bad);
        arr.extend_from_slice(b"> <0043>]\nendbfrange");
        let map = cmap(&arr);
        assert_eq!(text(&map, 0x10).as_deref(), Some("A"), "array {bad:?}");
        assert_eq!(text(&map, 0x11), None, "array {bad:?}");
        assert_eq!(text(&map, 0x12).as_deref(), Some("C"), "array {bad:?}");
    }
}

/// `u32::from_str_radix` takes a leading `+`; a sign is not a hex digit.
#[test]
fn test_a_signed_destination_is_not_hex() {
    let map = cmap(b"1 beginbfchar\n<0001> <+041>\n<0002> <0042>\nendbfchar");
    assert_eq!(text(&map, 1), None);
    assert_eq!(text(&map, 2).as_deref(), Some("B"));

    let map = cmap(b"1 beginbfrange\n<0010> <0011> <+041>\nendbfrange");
    assert_eq!(text(&map, 0x10), None);
}

/// Guard: valid destinations of each length still map.
#[test]
fn test_valid_destinations_still_map() {
    let map = cmap(
        b"2 beginbfchar\n<0001> <0041>\n<0002> <00660066>\nendbfchar\n\
          1 beginbfrange\n<0010> <0011> <0061>\nendbfrange",
    );
    assert_eq!(text(&map, 1).as_deref(), Some("A"));
    assert_eq!(text(&map, 2).as_deref(), Some("ff"));
    assert_eq!(text(&map, 0x10).as_deref(), Some("a"));
    assert_eq!(text(&map, 0x11).as_deref(), Some("b"));
}

/// A source code is hex digits too: a sign does not make `<+41>` code 0x41.
#[test]
fn test_a_signed_source_code_maps_nothing() {
    let map = cmap(b"1 beginbfchar\n<+41> <0058>\n<0042> <0059>\nendbfchar");
    assert_eq!(text(&map, 0x41), None);
    assert_eq!(text(&map, 0x42).as_deref(), Some("Y"));
}

/// A member of a `bfrange` array that is a lone surrogate (no character)
/// maps nothing; the other members keep their codes.
#[test]
fn test_a_lone_surrogate_member_of_an_array_maps_nothing_and_keeps_the_others() {
    let map = cmap(b"1 beginbfrange\n<0010> <0012> [<0041> <D800> <0043>]\nendbfrange");
    assert_eq!(text(&map, 0x10).as_deref(), Some("A"));
    assert_eq!(text(&map, 0x11), None);
    assert_eq!(text(&map, 0x12).as_deref(), Some("C"));
}

/// The white space of a hex string is PDF's (NUL, tab, line feed, form feed,
/// carriage return, space); a no-break space is not hex.
#[test]
fn test_only_pdf_white_space_may_stand_inside_a_destination() {
    let map = cmap(b"1 beginbfchar\n<0001> <00 4\n1>\n<0002> <00\xC2\xA041>\nendbfchar");
    assert_eq!(text(&map, 1).as_deref(), Some("A"));
    assert_eq!(text(&map, 2), None);
}
