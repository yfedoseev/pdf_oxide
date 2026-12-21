use super::*;

/// A built-in encoding that names only a font's own glyphs (`a19`, `a23`
/// of ZapfDingbats) reads through the names the caller supplies, and is
/// nothing without them.
#[test]
fn test_a_built_in_encoding_of_font_glyph_names_reads_through_the_fonts_names() {
    let program = b"%!PS-AdobeFont-1.0: XXXXXX+Dingbats\n/Encoding 256 array\n\
            0 1 255 {1 index exch /.notdef put} for\ndup 51 /a19 put\ndup 55 /a23 put\n\
            readonly def\ncurrentdict end\ncurrentfile eexec\n";
    let names = |n: &str| match n {
        "a19" => Some('\u{2713}'),
        "a23" => Some('\u{2717}'),
        _ => None,
    };
    let map = parse_type1_encoding_text_with(program, names).expect("an encoding");
    assert_eq!(map.get(&51).map(String::as_str), Some("\u{2713}"));
    assert_eq!(map.get(&55).map(String::as_str), Some("\u{2717}"));
    assert!(parse_type1_encoding_text(program).is_none());
}

/// A compound glyph name in the built-in encoding reads as all its
/// components; the single-character map, which cannot hold it, leaves
/// the code out rather than keeping its first component.
#[test]
fn test_a_compound_glyph_name_in_a_builtin_encoding_reads_as_all_its_components() {
    let font_data = b"/Encoding 256 array\n\
            0 1 255 {1 index exch /.notdef put} for\n\
            dup 1 /f_f_i put\n\
            dup 97 /a put\n\
            readonly def\n";
    let text = parse_type1_encoding_text(font_data).unwrap();
    assert_eq!(text.get(&1).map(String::as_str), Some("ffi"));
    assert_eq!(text.get(&97).map(String::as_str), Some("a"));
    let chars = parse_type1_encoding(font_data).unwrap();
    assert_eq!(chars.get(&1), None);
    assert_eq!(chars.get(&97), Some(&'a'));
}

#[test]
fn test_parse_type1_encoding_basic() {
    let font_data = b"/Encoding 256 array\n\
            0 1 255 {1 index exch /.notdef put} for\n\
            dup 65 /A put\n\
            dup 66 /B put\n\
            dup 97 /a put\n\
            readonly def\n";

    let map = parse_type1_encoding(font_data).unwrap();
    assert_eq!(map.get(&65), Some(&'A'));
    assert_eq!(map.get(&66), Some(&'B'));
    assert_eq!(map.get(&97), Some(&'a'));
}

#[test]
fn test_parse_type1_encoding_ligatures() {
    let font_data = b"/Encoding 256 array\n\
            0 1 255 {1 index exch /.notdef put} for\n\
            dup 11 /ff put\n\
            dup 12 /fi put\n\
            dup 14 /ffi put\n\
            readonly def\n";

    let map = parse_type1_encoding(font_data).unwrap();
    assert_eq!(map.get(&11), Some(&'\u{FB00}')); // ff ligature
    assert_eq!(map.get(&12), Some(&'\u{FB01}')); // fi ligature
    assert_eq!(map.get(&14), Some(&'\u{FB03}')); // ffi ligature
}

#[test]
fn test_parse_type1_encoding_standard() {
    let font_data = b"/Encoding StandardEncoding def\n";
    assert!(parse_type1_encoding(font_data).is_none());
}

#[test]
fn test_parse_type1_encoding_empty() {
    let font_data = b"no encoding here";
    assert!(parse_type1_encoding(font_data).is_none());
}

#[test]
fn test_parse_type1_cmr_style_encoding() {
    // Simulate CMR-style Type1 font with ligatures and standard characters
    let font_data = b"%!PS-AdobeFont-1.0: CMR9 003.002\n\
            /Encoding 256 array\n\
            0 1 255 {1 index exch /.notdef put} for\n\
            dup 11 /ff put\n\
            dup 12 /fi put\n\
            dup 13 /fl put\n\
            dup 14 /ffi put\n\
            dup 15 /ffl put\n\
            dup 65 /A put\n\
            dup 97 /a put\n\
            dup 48 /zero put\n\
            dup 58 /colon put\n\
            dup 123 /endash put\n\
            readonly def\n\
            currentdict end\n\
            currentfile eexec\n";

    let map = parse_type1_encoding(font_data).unwrap();
    assert_eq!(map.len(), 10);
    assert_eq!(map.get(&11), Some(&'\u{FB00}')); // ff ligature
    assert_eq!(map.get(&12), Some(&'\u{FB01}')); // fi ligature
    assert_eq!(map.get(&13), Some(&'\u{FB02}')); // fl ligature
    assert_eq!(map.get(&14), Some(&'\u{FB03}')); // ffi ligature
    assert_eq!(map.get(&15), Some(&'\u{FB04}')); // ffl ligature
    assert_eq!(map.get(&65), Some(&'A'));
    assert_eq!(map.get(&97), Some(&'a'));
    assert_eq!(map.get(&48), Some(&'0'));
    assert_eq!(map.get(&58), Some(&':'));
    assert_eq!(map.get(&123), Some(&'\u{2013}')); // endash
}
