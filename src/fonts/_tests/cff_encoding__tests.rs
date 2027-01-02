use super::*;

// ==========================================
// sid_to_name tests
// ==========================================

#[test]
fn test_sid_to_name_notdef() {
    assert_eq!(sid_to_name(0), Some(".notdef"));
}

#[test]
fn test_sid_to_name_space() {
    assert_eq!(sid_to_name(1), Some("space"));
}

#[test]
fn test_sid_to_name_letters() {
    assert_eq!(sid_to_name(34), Some("A"));
    assert_eq!(sid_to_name(59), Some("Z"));
    assert_eq!(sid_to_name(66), Some("a"));
    assert_eq!(sid_to_name(91), Some("z"));
}

#[test]
fn test_sid_to_name_digits() {
    assert_eq!(sid_to_name(17), Some("zero"));
    assert_eq!(sid_to_name(26), Some("nine"));
}

#[test]
fn test_sid_to_name_punctuation() {
    assert_eq!(sid_to_name(2), Some("exclam"));
    assert_eq!(sid_to_name(15), Some("period"));
    assert_eq!(sid_to_name(13), Some("comma"));
}

#[test]
fn test_sid_to_name_ligatures() {
    assert_eq!(sid_to_name(109), Some("fi"));
    assert_eq!(sid_to_name(110), Some("fl"));
    assert_eq!(sid_to_name(266), Some("ff"));
    assert_eq!(sid_to_name(267), Some("ffi"));
    assert_eq!(sid_to_name(268), Some("ffl"));
}

#[test]
fn test_sid_to_name_accented() {
    assert_eq!(sid_to_name(171), Some("Aacute"));
    assert_eq!(sid_to_name(200), Some("aacute"));
    assert_eq!(sid_to_name(227), Some("ydieresis"));
}

#[test]
fn test_sid_to_name_last_entries() {
    assert_eq!(sid_to_name(388), Some("Regular"));
    assert_eq!(sid_to_name(389), Some("Roman"));
    assert_eq!(sid_to_name(390), Some("Semibold"));
}

#[test]
fn test_sid_to_name_out_of_range() {
    assert_eq!(sid_to_name(391), None);
    assert_eq!(sid_to_name(500), None);
    assert_eq!(sid_to_name(u16::MAX), None);
}

// ==========================================
// parse_index tests
// ==========================================

#[test]
fn test_parse_index_too_short() {
    assert_eq!(parse_index(&[0x00], 0), None);
}

#[test]
fn test_parse_index_empty() {
    // count = 0
    let data = [0x00, 0x00];
    let result = parse_index(&data, 0);
    assert!(result.is_some());
    let (entries, next) = result.unwrap();
    assert!(entries.is_empty());
    assert_eq!(next, 2);
}

#[test]
fn test_parse_index_single_entry() {
    // count=1, off_size=1, offsets=[1, 4] (entry is 3 bytes)
    let data = vec![
        0x00, 0x01, // count = 1
        0x01, // off_size = 1
        0x01, // offset[0] = 1
        0x04, // offset[1] = 4
        b'A', b'B', b'C', // data: "ABC"
    ];
    let result = parse_index(&data, 0);
    assert!(result.is_some());
    let (entries, _next) = result.unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0], b"ABC");
}

#[test]
fn test_parse_index_multiple_entries() {
    // count=2, off_size=1, offsets=[1, 3, 5]
    let data = vec![
        0x00, 0x02, // count = 2
        0x01, // off_size = 1
        0x01, // offset[0] = 1
        0x03, // offset[1] = 3
        0x05, // offset[2] = 5
        b'H', b'i', // entry 0: "Hi"
        b'O', b'K', // entry 1: "OK"
    ];
    let result = parse_index(&data, 0);
    assert!(result.is_some());
    let (entries, _next) = result.unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0], b"Hi");
    assert_eq!(entries[1], b"OK");
}

#[test]
fn test_parse_index_invalid_off_size_zero() {
    let data = vec![0x00, 0x01, 0x00]; // off_size = 0
    assert_eq!(parse_index(&data, 0), None);
}

#[test]
fn test_parse_index_invalid_off_size_too_large() {
    let data = vec![0x00, 0x01, 0x05]; // off_size = 5
    assert_eq!(parse_index(&data, 0), None);
}

#[test]
fn test_parse_index_truncated_offset_array() {
    // count=1, off_size=1, but not enough data for offsets
    let data = vec![0x00, 0x01, 0x01, 0x01]; // missing second offset
    assert_eq!(parse_index(&data, 0), None);
}

#[test]
fn test_parse_index_with_offset() {
    // Parse index starting at offset 3
    let data = vec![
        0xFF, 0xFF, 0xFF, // padding
        0x00, 0x01, // count = 1
        0x01, // off_size = 1
        0x01, // offset[0] = 1
        0x02, // offset[1] = 2
        b'X', // data: "X"
    ];
    let result = parse_index(&data, 3);
    assert!(result.is_some());
    let (entries, _) = result.unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0], b"X");
}

#[test]
fn test_parse_index_off_size_2() {
    // count=1, off_size=2, offsets=[0x0001, 0x0003]
    let data = vec![
        0x00, 0x01, // count = 1
        0x02, // off_size = 2
        0x00, 0x01, // offset[0] = 1
        0x00, 0x03, // offset[1] = 3
        b'A', b'B', // data: "AB"
    ];
    let result = parse_index(&data, 0);
    assert!(result.is_some());
    let (entries, _) = result.unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0], b"AB");
}

#[test]
fn test_parse_index_data_out_of_bounds() {
    // offsets reference data beyond the buffer
    let data = vec![
        0x00, 0x01, // count = 1
        0x01, // off_size = 1
        0x01, // offset[0] = 1
        0xFF, // offset[1] = 255 (way out of bounds)
    ];
    assert_eq!(parse_index(&data, 0), None);
}

// ==========================================
// parse_dict_operand tests
// ==========================================

#[test]
fn test_parse_dict_operand_empty() {
    assert_eq!(parse_dict_operand(&[], 0), None);
}

#[test]
fn test_parse_dict_operand_single_byte_zero() {
    // b0 = 139 => value = 139 - 139 = 0
    assert_eq!(parse_dict_operand(&[139], 0), Some((0, 1)));
}

#[test]
fn test_parse_dict_operand_single_byte_positive() {
    // b0 = 246 => value = 246 - 139 = 107
    assert_eq!(parse_dict_operand(&[246], 0), Some((107, 1)));
}

#[test]
fn test_parse_dict_operand_single_byte_negative() {
    // b0 = 32 => value = 32 - 139 = -107
    assert_eq!(parse_dict_operand(&[32], 0), Some((-107, 1)));
}

#[test]
fn test_parse_dict_operand_two_byte_positive() {
    // b0=247, b1=0 => (247-247)*256 + 0 + 108 = 108
    assert_eq!(parse_dict_operand(&[247, 0], 0), Some((108, 2)));
    // b0=250, b1=255 => (250-247)*256 + 255 + 108 = 1131
    assert_eq!(parse_dict_operand(&[250, 255], 0), Some((1131, 2)));
}

#[test]
fn test_parse_dict_operand_two_byte_negative() {
    // b0=251, b1=0 => -(251-251)*256 - 0 - 108 = -108
    assert_eq!(parse_dict_operand(&[251, 0], 0), Some((-108, 2)));
    // b0=254, b1=255 => -(254-251)*256 - 255 - 108 = -1131
    assert_eq!(parse_dict_operand(&[254, 255], 0), Some((-1131, 2)));
}

#[test]
fn test_parse_dict_operand_two_byte_truncated() {
    // b0=247 but no b1
    assert_eq!(parse_dict_operand(&[247], 0), None);
    assert_eq!(parse_dict_operand(&[251], 0), None);
}

#[test]
fn test_parse_dict_operand_three_byte_int16() {
    // b0=28, then 16-bit signed int
    // 0x00, 0x01 => 1
    assert_eq!(parse_dict_operand(&[28, 0x00, 0x01], 0), Some((1, 3)));
    // 0xFF, 0xFF => -1
    assert_eq!(parse_dict_operand(&[28, 0xFF, 0xFF], 0), Some((-1, 3)));
    // 0x7F, 0xFF => 32767
    assert_eq!(parse_dict_operand(&[28, 0x7F, 0xFF], 0), Some((32767, 3)));
}

#[test]
fn test_parse_dict_operand_three_byte_truncated() {
    assert_eq!(parse_dict_operand(&[28, 0x00], 0), None);
}

#[test]
fn test_parse_dict_operand_five_byte_int32() {
    // b0=29, then 32-bit signed int
    // 0x00, 0x00, 0x00, 0x01 => 1
    assert_eq!(parse_dict_operand(&[29, 0x00, 0x00, 0x00, 0x01], 0), Some((1, 5)));
    // 0xFF, 0xFF, 0xFF, 0xFF => -1
    assert_eq!(parse_dict_operand(&[29, 0xFF, 0xFF, 0xFF, 0xFF], 0), Some((-1, 5)));
}

#[test]
fn test_parse_dict_operand_five_byte_truncated() {
    assert_eq!(parse_dict_operand(&[29, 0x00, 0x00, 0x00], 0), None);
}

#[test]
fn test_parse_dict_operand_real_number() {
    // b0=30, then nibble pairs terminated by 0xF
    // 1.5 would be encoded as: 0x1A 0x5F (1, '.', 5, end)
    // But since we just skip real numbers and return 0...
    let data = [30, 0x1A, 0x5F];
    let result = parse_dict_operand(&data, 0);
    assert!(result.is_some());
    let (val, consumed) = result.unwrap();
    assert_eq!(val, 0); // Real numbers return 0
    assert_eq!(consumed, 3);
}

#[test]
fn test_parse_dict_operand_real_nibble1_end() {
    // nibble1 = 0xF => end marker in high nibble
    let data = [30, 0xF0];
    let result = parse_dict_operand(&data, 0);
    assert!(result.is_some());
    assert_eq!(result.unwrap(), (0, 2));
}

#[test]
fn test_parse_dict_operand_real_unterminated() {
    // Real number that runs off the end without terminator
    let data = [30, 0x12, 0x34];
    assert_eq!(parse_dict_operand(&data, 0), None);
}

#[test]
fn test_parse_dict_operand_unknown_byte() {
    // Byte values 0-21 are operators, not operands => None
    assert_eq!(parse_dict_operand(&[0], 0), None);
    assert_eq!(parse_dict_operand(&[21], 0), None);
    // Byte 255 should be handled by the 251..=254 range => this is 255
    assert_eq!(parse_dict_operand(&[255], 0), None);
}

#[test]
fn test_parse_dict_operand_with_offset() {
    // Parse from a non-zero position
    let data = [0x00, 0x00, 139]; // value 0 at position 2
    assert_eq!(parse_dict_operand(&data, 2), Some((0, 1)));
}

// ==========================================
// parse_top_dict tests
// ==========================================

#[test]
fn test_parse_top_dict_empty() {
    let (enc, charset) = parse_top_dict(&[]);
    assert_eq!(enc, 0);
    assert_eq!(charset, 0);
}

#[test]
fn test_parse_top_dict_encoding_offset() {
    // Push operand 42 (139+42=181), then operator 16 (encoding)
    let data = [181, 16];
    let (enc, charset) = parse_top_dict(&data);
    assert_eq!(enc, 42);
    assert_eq!(charset, 0); // default
}

#[test]
fn test_parse_top_dict_charset_offset() {
    // Push operand 99 (139+99=238), then operator 15 (charset)
    let data = [238, 15];
    let (enc, charset) = parse_top_dict(&data);
    assert_eq!(enc, 0); // default
    assert_eq!(charset, 99);
}

#[test]
fn test_parse_top_dict_both_offsets() {
    // encoding=50 (189), op 16, charset=100 (239), op 15
    let data = [189, 16, 239, 15];
    let (enc, charset) = parse_top_dict(&data);
    assert_eq!(enc, 50);
    assert_eq!(charset, 100);
}

#[test]
fn test_parse_top_dict_two_byte_operator() {
    // b0=12 signals two-byte operator; b0=12, b1=X => operator (12<<8)|X
    // e.g. operator 12, sub 0 => (3072) => not encoding/charset, should be ignored
    let data = [139, 12, 0]; // push 0, then op 12.0
    let (enc, charset) = parse_top_dict(&data);
    assert_eq!(enc, 0);
    assert_eq!(charset, 0);
}

#[test]
fn test_parse_top_dict_unknown_operator() {
    // Unknown operator 17 (not encoding=16 or charset=15)
    let data = [181, 17]; // push 42, operator 17
    let (enc, charset) = parse_top_dict(&data);
    assert_eq!(enc, 0); // not set
    assert_eq!(charset, 0); // not set
}

#[test]
fn test_parse_top_dict_skip_unparseable() {
    // If operand parse fails, we just skip the byte
    // Use byte 255 which is not a valid operand (nor operator)
    let data = [255, 181, 16]; // 255 skipped, then 42 + encoding op
    let (enc, charset) = parse_top_dict(&data);
    assert_eq!(enc, 42);
    assert_eq!(charset, 0);
}

// ==========================================
// parse_charset tests
// ==========================================

#[test]
fn test_parse_charset_out_of_bounds() {
    assert_eq!(parse_charset(&[0x00], 5, 10), None);
}

#[test]
fn test_parse_charset_format0() {
    // format=0, then SIDs for GID 1,2,3...
    let data = vec![
        0x00, // format 0
        0x00, 0x01, // SID 1 (space)
        0x00, 0x22, // SID 34 (A)
        0x00, 0x42, // SID 66 (a)
    ];
    let result = parse_charset(&data, 0, 4);
    assert!(result.is_some());
    let sids = result.unwrap();
    assert_eq!(sids.len(), 4);
    assert_eq!(sids[0], 0); // .notdef
    assert_eq!(sids[1], 1); // space
    assert_eq!(sids[2], 34); // A
    assert_eq!(sids[3], 66); // a
}

#[test]
fn test_parse_charset_format1() {
    // format=1, range: first_sid=34, n_left=2 => SIDs 34,35,36
    let data = vec![
        0x01, // format 1
        0x00, 0x22, // first_sid = 34
        0x02, // n_left = 2
    ];
    let result = parse_charset(&data, 0, 4);
    assert!(result.is_some());
    let sids = result.unwrap();
    assert_eq!(sids.len(), 4);
    assert_eq!(sids[0], 0); // .notdef
    assert_eq!(sids[1], 34); // A
    assert_eq!(sids[2], 35); // B
    assert_eq!(sids[3], 36); // C
}

/// A charset range names consecutive SIDs from its first; SIDs are 16-bit,
/// so a range from 0xFF00 cannot run 0xFFFF further. `first_sid + i`
/// overflowed; the range now stops at the last SID.
#[test]
fn test_a_charset_range_stops_at_the_last_sid() {
    // Format 2, one range: first SID 0xFFFE, nLeft 0xFFFF.
    let data = [2u8, 0xFF, 0xFE, 0xFF, 0xFF];
    let sids = parse_charset(&data, 0, 10).unwrap();
    assert_eq!(sids, vec![0, 0xFFFE, 0xFFFF]);
}

#[test]
fn test_parse_charset_format2() {
    // format=2, range: first_sid=66, n_left=3 => SIDs 66,67,68,69
    let data = vec![
        0x02, // format 2
        0x00, 0x42, // first_sid = 66
        0x00, 0x03, // n_left = 3
    ];
    let result = parse_charset(&data, 0, 5);
    assert!(result.is_some());
    let sids = result.unwrap();
    assert_eq!(sids.len(), 5);
    assert_eq!(sids[0], 0);
    assert_eq!(sids[1], 66); // a
    assert_eq!(sids[2], 67); // b
    assert_eq!(sids[3], 68); // c
    assert_eq!(sids[4], 69); // d
}

#[test]
fn test_parse_charset_unknown_format() {
    let data = vec![0x03]; // format 3 doesn't exist
    assert_eq!(parse_charset(&data, 0, 2), None);
}

#[test]
fn test_parse_charset_format0_truncated() {
    // format=0 but not enough data for SIDs
    let data = vec![0x00, 0x00]; // only 1 byte of SID data (need 2)
    let result = parse_charset(&data, 0, 3);
    assert!(result.is_some());
    let sids = result.unwrap();
    // Should get .notdef + whatever it could parse
    assert_eq!(sids[0], 0);
}

#[test]
fn test_parse_charset_format1_limits_to_num_glyphs() {
    // Range would give more SIDs than needed
    let data = vec![
        0x01, // format 1
        0x00, 0x01, // first_sid = 1
        0xFF, // n_left = 255 (way more than we need)
    ];
    let result = parse_charset(&data, 0, 3);
    assert!(result.is_some());
    let sids = result.unwrap();
    assert_eq!(sids.len(), 3); // limited to num_glyphs
}

// ==========================================
// parse_encoding_table tests
// ==========================================

#[test]
fn test_parse_encoding_table_out_of_bounds() {
    assert_eq!(parse_encoding_table(&[0x00], 5), None);
}

#[test]
fn test_parse_encoding_table_format0() {
    let data = vec![
        0x00, // format 0 (no supplement)
        0x03, // n_codes = 3
        0x41, // code 0x41 => GID 1
        0x42, // code 0x42 => GID 2
        0x43, // code 0x43 => GID 3
    ];
    let result = parse_encoding_table(&data, 0);
    assert!(result.is_some());
    let map = result.unwrap();
    assert_eq!(map.get(&0x41), Some(&1));
    assert_eq!(map.get(&0x42), Some(&2));
    assert_eq!(map.get(&0x43), Some(&3));
}

#[test]
fn test_parse_encoding_table_format1() {
    let data = vec![
        0x01, // format 1
        0x01, // n_ranges = 1
        0x41, // first = 0x41
        0x02, // n_left = 2 (codes 0x41, 0x42, 0x43)
    ];
    let result = parse_encoding_table(&data, 0);
    assert!(result.is_some());
    let map = result.unwrap();
    assert_eq!(map.get(&0x41), Some(&1));
    assert_eq!(map.get(&0x42), Some(&2));
    assert_eq!(map.get(&0x43), Some(&3));
}

#[test]
fn test_parse_encoding_table_unknown_format() {
    let data = vec![0x02]; // format 2 doesn't exist for encoding
                           // 0x02 & 0x7F = 2
    assert_eq!(parse_encoding_table(&data, 0), None);
}

#[test]
fn test_parse_encoding_table_format0_truncated() {
    let data = vec![
        0x00, // format 0
        0x05, // n_codes = 5 but only 2 bytes of data follow
        0x41, 0x42,
    ];
    let result = parse_encoding_table(&data, 0);
    assert!(result.is_some());
    let map = result.unwrap();
    assert_eq!(map.len(), 2);
}

#[test]
fn test_parse_encoding_table_with_supplement() {
    let data = vec![
        0x80, // format 0 with supplement flag (bit 7 set)
        0x01, // n_codes = 1
        0x41, // code 0x41 => GID 1
        0x01, // n_sups = 1
        0x42, // supplement code = 0x42
        0x00, 0x22, // supplement SID = 34
    ];
    let result = parse_encoding_table(&data, 0);
    assert!(result.is_some());
    let map = result.unwrap();
    assert_eq!(map.get(&0x41), Some(&1));
    assert_eq!(map.get(&0x42), Some(&34)); // supplement
}

#[test]
fn test_parse_encoding_table_format1_truncated() {
    let data = vec![
        0x01, // format 1
        0x02, // n_ranges = 2, but only 1 range of data follows
        0x41, 0x01, // range 1: first=0x41, n_left=1
    ];
    let result = parse_encoding_table(&data, 0);
    assert!(result.is_some());
    let map = result.unwrap();
    assert_eq!(map.len(), 2); // Only first range parsed
}

#[test]
fn test_parse_encoding_table_format0_empty_pos() {
    // format 0, but pos after format byte is at end
    let data = vec![0x00];
    assert_eq!(parse_encoding_table(&data, 0), None);
}

#[test]
fn test_parse_encoding_table_format1_empty_pos() {
    let data = vec![0x01];
    assert_eq!(parse_encoding_table(&data, 0), None);
}

// ==========================================
// resolve_glyph_name tests
// ==========================================

#[test]
fn test_resolve_glyph_name_predefined() {
    let string_index: Vec<&[u8]> = vec![];
    assert_eq!(resolve_glyph_name(0, &string_index), Some(".notdef".to_string()));
    assert_eq!(resolve_glyph_name(1, &string_index), Some("space".to_string()));
    assert_eq!(resolve_glyph_name(34, &string_index), Some("A".to_string()));
    assert_eq!(resolve_glyph_name(390, &string_index), Some("Semibold".to_string()));
}

#[test]
fn test_resolve_glyph_name_custom_string() {
    let custom: Vec<&[u8]> = vec![b"MyGlyph", b"AnotherGlyph"];
    // SID 391 => index 0 in string_index
    assert_eq!(resolve_glyph_name(391, &custom), Some("MyGlyph".to_string()));
    // SID 392 => index 1
    assert_eq!(resolve_glyph_name(392, &custom), Some("AnotherGlyph".to_string()));
}

#[test]
fn test_resolve_glyph_name_custom_out_of_range() {
    let custom: Vec<&[u8]> = vec![b"OnlyOne"];
    assert_eq!(resolve_glyph_name(393, &custom), None); // index 2, but only 1 entry
}

#[test]
fn test_resolve_glyph_name_custom_invalid_utf8() {
    let invalid_utf8: Vec<&[u8]> = vec![&[0xFF, 0xFE]];
    assert_eq!(resolve_glyph_name(391, &invalid_utf8), None);
}

// ==========================================
// extract_cff_from_opentype tests
// ==========================================

#[test]
fn test_extract_cff_from_opentype_too_short() {
    assert_eq!(extract_cff_from_opentype(&[0; 8]), None);
}

#[test]
fn test_extract_cff_from_opentype_not_opentype() {
    let data = vec![0x00; 16];
    assert_eq!(extract_cff_from_opentype(&data), None);
}

#[test]
fn test_extract_cff_from_opentype_otto_no_cff_table() {
    // "OTTO" magic, 0 tables
    let data = vec![
        0x4F, 0x54, 0x54, 0x4F, // "OTTO"
        0x00, 0x00, // num_tables = 0
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // searchRange, entrySelector, rangeShift
    ];
    assert_eq!(extract_cff_from_opentype(&data), None);
}

#[test]
fn test_extract_cff_from_opentype_with_cff_table() {
    let cff_data = b"\x01\x00\x04\x01"; // Minimal CFF header
    let cff_offset: u32 = 28; // 12 (header) + 16 (one table record)
    let cff_length: u32 = cff_data.len() as u32;

    let mut data = vec![
        0x4F, 0x54, 0x54, 0x4F, // "OTTO"
        0x00, 0x01, // num_tables = 1
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // searchRange etc
    ];
    // Table record: tag "CFF ", checksum, offset, length
    data.extend_from_slice(b"CFF "); // tag
    data.extend_from_slice(&[0, 0, 0, 0]); // checksum
    data.extend_from_slice(&cff_offset.to_be_bytes()); // offset
    data.extend_from_slice(&cff_length.to_be_bytes()); // length
    data.extend_from_slice(cff_data);

    let result = extract_cff_from_opentype(&data);
    assert!(result.is_some());
    assert_eq!(result.unwrap(), cff_data);
}

#[test]
fn test_extract_cff_from_opentype_truncated_table_dir() {
    // OTTO with 1 table but data too short
    let data = vec![
        0x4F, 0x54, 0x54, 0x4F, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // table record starts but is truncated
        b'C', b'F',
    ];
    assert_eq!(extract_cff_from_opentype(&data), None);
}

// ==========================================
// parse_cff_encoding (integration) tests
// ==========================================

#[test]
fn test_parse_cff_encoding_too_short() {
    assert_eq!(parse_cff_encoding(&[0, 1, 2]), None);
}

#[test]
fn test_parse_cff_encoding_wrong_version() {
    // Not version 1, and not an OpenType wrapper
    let data = vec![0x02, 0x00, 0x04, 0x01, 0x00];
    assert_eq!(parse_cff_encoding(&data), None);
}

#[test]
fn test_parse_cff_encoding_version1_too_short_after_check() {
    // Version byte is 1 but too small overall
    let data = vec![0x01, 0x00, 0x04];
    assert_eq!(parse_cff_encoding(&data), None);
}

#[test]
fn test_parse_cff_encoding_expert_encoding() {
    // Build a minimal valid CFF with encoding_offset=1 (ExpertEncoding)
    // This requires: header, name INDEX, top dict INDEX (with encoding=1), string INDEX
    let data = build_minimal_cff(1, 0);
    let result = parse_cff_encoding(&data);
    assert_eq!(result, None); // ExpertEncoding => None
}

#[test]
fn test_parse_cff_encoding_standard_encoding_default_charset() {
    // encoding_offset=0, charset_offset=0 (both defaults)
    let data = build_minimal_cff(0, 0);
    let result = parse_cff_encoding(&data);
    assert_eq!(result, None); // StandardEncoding with default charset => None
}

/// Helper: builds a minimal CFF font binary with specified encoding and charset offsets.
fn build_minimal_cff(encoding_offset: i32, charset_offset: i32) -> Vec<u8> {
    // CFF Header: major=1, minor=0, hdrSize=4, offSize=1
    let mut data = vec![1, 0, 4, 1];

    // Name INDEX: 1 entry "Test"
    append_index(&mut data, &[b"Test"]);

    // Top DICT INDEX: encode encoding_offset and charset_offset
    let top_dict = build_top_dict(encoding_offset, charset_offset);
    append_index(&mut data, &[&top_dict]);

    // String INDEX: empty
    append_index(&mut data, &[]);

    // Global Subr INDEX: empty
    append_index(&mut data, &[]);

    data
}

/// Encode a CFF DICT with encoding (op 16) and charset (op 15) operands.
fn build_top_dict(encoding_offset: i32, charset_offset: i32) -> Vec<u8> {
    let mut dict = Vec::new();
    // Encode encoding_offset as operand, then op 16
    encode_dict_int(&mut dict, encoding_offset);
    dict.push(16); // encoding operator
                   // Encode charset_offset as operand, then op 15
    encode_dict_int(&mut dict, charset_offset);
    dict.push(15); // charset operator
    dict
}

/// Encode a CFF integer operand into DICT format.
fn encode_dict_int(out: &mut Vec<u8>, val: i32) {
    if (-107..=107).contains(&val) {
        out.push((val + 139) as u8);
    } else if (108..=1131).contains(&val) {
        let v = val - 108;
        out.push((v / 256 + 247) as u8);
        out.push((v % 256) as u8);
    } else if (-1131..=-108).contains(&val) {
        let v = -val - 108;
        out.push((v / 256 + 251) as u8);
        out.push((v % 256) as u8);
    } else if (-32768..=32767).contains(&val) {
        out.push(28);
        let bytes = (val as i16).to_be_bytes();
        out.push(bytes[0]);
        out.push(bytes[1]);
    } else {
        out.push(29);
        let bytes = val.to_be_bytes();
        out.extend_from_slice(&bytes);
    }
}

/// Append a CFF INDEX to a data vector.
fn append_index(data: &mut Vec<u8>, entries: &[&[u8]]) {
    let count = entries.len() as u16;
    data.extend_from_slice(&count.to_be_bytes());
    if count == 0 {
        return;
    }
    data.push(1); // off_size = 1

    // Offsets (1-based)
    let mut offset: u8 = 1;
    data.push(offset);
    for entry in entries {
        offset += entry.len() as u8;
        data.push(offset);
    }
    // Data
    for entry in entries {
        data.extend_from_slice(entry);
    }
}

/// A name-keyed CFF subset with no `Encoding` operator and a format-0
/// charset: glyph 1 `space`, glyph 2 `H`, glyph 3 `e`, glyphs 4..=128
/// the standard strings 96..=220. Codes 0x20, 0x48 and 0x65 are glyph
/// ids of other glyphs.
fn standard_encoding_subset_cff() -> Vec<u8> {
    let last_glyph: u16 = 128;
    let mut charset = vec![0u8];
    for gid in 1u16..=last_glyph {
        let sid: u16 = match gid {
            1 => 1,
            2 => 41,
            3 => 70,
            _ => 96 + (gid - 4),
        };
        charset.extend_from_slice(&sid.to_be_bytes());
    }
    let glyphs: Vec<&[u8]> = vec![&[14]; usize::from(last_glyph) + 1];
    let mut charstrings = Vec::new();
    append_index(&mut charstrings, &glyphs);
    let mut data = vec![1, 0, 4, 1];
    append_index(&mut data, &[b"SubsetSerif"]);
    // Top DICT: charset and CharStrings offsets in the five-byte form,
    // so its length does not depend on their values.
    let top_len = 12;
    let top_index_len = 2 + 1 + 2 + top_len;
    let charset_at = data.len() + top_index_len + 2 + 2;
    let charstrings_at = charset_at + charset.len();
    let mut top = vec![29];
    top.extend_from_slice(&(charset_at as i32).to_be_bytes());
    top.push(15);
    top.push(29);
    top.extend_from_slice(&(charstrings_at as i32).to_be_bytes());
    top.push(17);
    assert_eq!(top.len(), top_len);
    append_index(&mut data, &[&top]);
    append_index(&mut data, &[]);
    append_index(&mut data, &[]);
    assert_eq!(data.len(), charset_at);
    data.extend_from_slice(&charset);
    data.extend_from_slice(&charstrings);
    data
}

#[test]
fn test_a_standard_encoding_subset_reads_codes_by_glyph_name() {
    let map = parse_cff_builtin_encoding(&standard_encoding_subset_cff())
        .expect("StandardEncoding is the program's built-in encoding");
    assert_eq!(map.get(&0x48).map(String::as_str), Some("H"));
    assert_eq!(map.get(&0x65).map(String::as_str), Some("e"));
    assert_eq!(map.get(&0x20).map(String::as_str), Some(" "));
    // `A` sits at 0x41 in StandardEncoding but the subset's charset has
    // no glyph of that name, so the code shows `.notdef`.
    assert_eq!(map.get(&0x41), None);
}

#[test]
fn test_a_standard_encoding_program_with_the_isoadobe_charset_reads_every_standard_code() {
    let map = parse_cff_builtin_encoding(&build_minimal_cff(0, 0))
        .expect("the ISOAdobe charset holds every StandardEncoding name");
    assert_eq!(map.get(&0x41).map(String::as_str), Some("A"));
    assert_eq!(map.get(&0x27).map(String::as_str), Some("\u{2019}"));
}

// ==========================================
// glyph_name_to_sid tests
// ==========================================

#[test]
fn test_glyph_name_to_sid_known_names() {
    assert_eq!(glyph_name_to_sid(".notdef"), Some(0));
    assert_eq!(glyph_name_to_sid("space"), Some(1));
    assert_eq!(glyph_name_to_sid("A"), Some(34));
    assert_eq!(glyph_name_to_sid("B"), Some(35));
    assert_eq!(glyph_name_to_sid("Z"), Some(59));
    assert_eq!(glyph_name_to_sid("a"), Some(66));
    assert_eq!(glyph_name_to_sid("z"), Some(91));
    assert_eq!(glyph_name_to_sid("zero"), Some(17));
    assert_eq!(glyph_name_to_sid("nine"), Some(26));
}

#[test]
fn test_glyph_name_to_sid_unknown() {
    assert_eq!(glyph_name_to_sid("nonexistent_glyph_xyz"), None);
    assert_eq!(glyph_name_to_sid(""), None);
}

#[test]
fn test_glyph_name_to_sid_roundtrip() {
    // Verify sid_to_name and glyph_name_to_sid are consistent
    for sid in 0u16..391 {
        if let Some(name) = sid_to_name(sid) {
            assert_eq!(
                glyph_name_to_sid(name),
                Some(sid),
                "Roundtrip failed for SID {} (name '{}')",
                sid,
                name
            );
        }
    }
}

// ==========================================
// parse_cff_gid_mapping tests
// ==========================================

#[test]
fn test_parse_cff_gid_mapping_invalid_data() {
    assert!(parse_cff_gid_mapping(&[]).is_none());
    assert!(parse_cff_gid_mapping(&[0, 1, 2]).is_none());
    assert!(parse_cff_gid_mapping(&[2, 0, 4, 2]).is_none()); // wrong version
}

// ==========================================
// resolve_bytes_via_pdf_encoding tests
//
// These exercise the name-resolution layer in isolation — the layer
// that was missing in `parse_cff_gid_mapping` and is the substantive
// fix here. The CFF binary parser is reused unchanged, so its tests
// remain authoritative for the parsing path.
// ==========================================

use crate::fonts::font_dict::Encoding;

/// Pin a real-world sparse-CFF subset pattern: charset enumerates
/// space, A, B, C, O, V, N (SIDs 1, 34, 35, 36, 48, 55, 47) on GIDs
/// 1..=7. PDF /Encoding is WinAnsiEncoding. The resolver must produce
/// GIDs for every charset entry — not just for byte 0x41 ("A") as the
/// sparse CFF Encoding table would have implied.
#[test]
fn resolve_via_pdf_encoding_recovers_all_charset_glyphs() {
    // GID order: 0 = .notdef (implicit), 1 = space, 2 = A, 3 = B,
    // 4 = C, 5 = O, 6 = V, 7 = N.
    let charset = [0u16, 1, 34, 35, 36, 48, 55, 47];
    let string_index: Vec<&[u8]> = Vec::new();
    let pdf_enc = Encoding::Standard("WinAnsiEncoding".to_string());
    let differences: HashMap<u8, String> = HashMap::new();

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);

    assert_eq!(map.get(&0x20), Some(&1), "0x20 (space) → GID 1");
    assert_eq!(map.get(&0x41), Some(&2), "0x41 (A) → GID 2");
    assert_eq!(map.get(&0x42), Some(&3), "0x42 (B) → GID 3");
    assert_eq!(map.get(&0x43), Some(&4), "0x43 (C) → GID 4");
    assert_eq!(map.get(&0x4f), Some(&5), "0x4f (O) → GID 5");
    assert_eq!(map.get(&0x56), Some(&6), "0x56 (V) → GID 6");
    assert_eq!(map.get(&0x4e), Some(&7), "0x4e (N) → GID 7");

    // Bytes whose glyph name is not in the Charset stay out.
    assert!(!map.contains_key(&0x7e), "0x7e (asciitilde) not in charset");
}

/// /Differences entries override the base predefined encoding.
#[test]
fn resolve_via_pdf_encoding_honors_differences_array() {
    // Charset includes "bullet" (SID 116) at GID 1.
    let charset = [0u16, 116];
    let string_index: Vec<&[u8]> = Vec::new();
    let pdf_enc = Encoding::Standard("WinAnsiEncoding".to_string());
    let mut differences = HashMap::new();
    // Override byte 0x95 to glyph name "bullet" — WinAnsi's native
    // 0x95 is also "bullet", but we want to pin that the /Differences
    // path is exercised (and would beat a divergent base encoding).
    differences.insert(0x95u8, "bullet".to_string());

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert_eq!(map.get(&0x95), Some(&1));
}

/// A /Differences name of `.notdef` selects GID 0 (§9.6.6.2), not the
/// base glyph — except over the base `space`, which producers rename
/// `.notdef` and still draw word spaces with.
#[test]
fn resolve_via_pdf_encoding_differences_notdef_selects_gid_zero() {
    // GID 1 = space (SID 1), 2 = A (SID 34), 3 = B (SID 35).
    let charset = [0u16, 1, 34, 35];
    let string_index: Vec<&[u8]> = Vec::new();
    let pdf_enc = Encoding::Standard("WinAnsiEncoding".to_string());
    let mut differences = HashMap::new();
    differences.insert(0x41u8, ".notdef".to_string());
    differences.insert(0x20u8, ".notdef".to_string());

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert_eq!(map.get(&0x41), Some(&0), "0x41 → .notdef, not A");
    assert_eq!(map.get(&0x42), Some(&3), "0x42 keeps B");
    assert_eq!(map.get(&0x20), Some(&1), "0x20 keeps the space");
}

/// Table 114: an encoding dictionary's codes keep their base encoding's
/// glyphs. With `/BaseEncoding /MacRomanEncoding`, byte 0x80 is
/// `Adieresis` (the character the encoding map holds), not WinAnsi's
/// `Euro`.
#[test]
fn resolve_via_pdf_encoding_custom_keeps_its_base_encodings_glyph() {
    // GID 1 = Adieresis, 2 = Euro (custom strings, SIDs 391 and 392).
    let charset = [0u16, 391, 392];
    let string_index: Vec<&[u8]> = vec![b"Adieresis", b"Euro"];
    let mut map = HashMap::new();
    map.insert(0x80u8, '\u{00C4}');
    let pdf_enc = Encoding::Custom(map);
    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &HashMap::new());
    assert_eq!(map.get(&0x80), Some(&1), "0x80 → Adieresis, not Euro");
}

/// Annex D.4: the name `MacExpertEncoding` selects expert glyphs, byte
/// 0x61 (octal 141) is `Asmall`.
#[test]
fn resolve_via_pdf_encoding_mac_expert_names_expert_glyphs() {
    // GID 1 = A (standard SID 34), 2 = Asmall (custom string, SID 391).
    let charset = [0u16, 34, 391];
    let string_index: Vec<&[u8]> = vec![b"Asmall"];
    let pdf_enc = Encoding::Standard("MacExpertEncoding".to_string());
    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &HashMap::new());
    assert_eq!(map.get(&0x61), Some(&2), "0x61 → Asmall");
}

/// Identity encoding short-circuits via the outer function; the
/// helper itself is a no-op for Identity.
#[test]
fn resolve_via_pdf_encoding_skips_identity() {
    let charset = [0u16, 34];
    let string_index: Vec<&[u8]> = Vec::new();
    let pdf_enc = Encoding::Identity;
    let differences: HashMap<u8, String> = HashMap::new();
    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert!(map.is_empty(), "Identity → no base byte→name resolution");
}

/// Custom-string SIDs (>=391) resolved through the String INDEX
/// land in the name→GID map.
#[test]
fn resolve_via_pdf_encoding_resolves_custom_string_sids() {
    // GID 1 is a glyph named "customGlyph" via custom SID 391.
    let charset = [0u16, 391];
    let custom: &[u8] = b"customGlyph";
    let string_index: Vec<&[u8]> = vec![custom];
    let pdf_enc = Encoding::Standard("WinAnsiEncoding".to_string());
    let mut differences = HashMap::new();
    differences.insert(0x21u8, "customGlyph".to_string());

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert_eq!(map.get(&0x21), Some(&1));
}

// ==========================================
// Base-encoding selection (§9.6.6.1 / Annex D)
//
// /BaseEncoding picks which byte→glyph-name table resolves high bytes
// 0x80-0xFF. The three predefined bases diverge:
//   - WinAnsi 0x80   = "Euro"      (Annex D Table D.2)
//   - MacRoman 0x80  = "Adieresis" (Annex D Table D.2)
//   - Standard 0xA4  = "fraction"  (Annex D Table D.1; WinAnsi = "currency")
// Resolving the wrong table for a non-WinAnsi base would mis-route bytes.
// ==========================================

/// MacRomanEncoding: byte 0x80 must resolve via "Adieresis", not "Euro".
#[test]
fn resolve_via_pdf_encoding_uses_mac_roman_table_for_mac_base() {
    // GID 1 = Adieresis (SID 173, predefined)
    // GID 2 = Euro (custom SID 391 → string_index[0])
    let charset: Vec<u16> = vec![0, 173, 391];
    let string_index: Vec<&[u8]> = vec![b"Euro"];
    let differences: HashMap<u8, String> = HashMap::new();
    let pdf_enc = Encoding::Standard("MacRomanEncoding".to_string());

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert_eq!(map.get(&0x80), Some(&1), "MacRoman 0x80 → Adieresis (GID 1)");
}

/// MacRomanEncoding is Annex D's column, with the Mac OS Roman symbols at
/// codes Annex D leaves undefined; StandardEncoding is Annex D's column.
#[test]
fn test_named_base_encodings_follow_annex_d() {
    assert_eq!(mac_roman_byte_to_name(0x27), Some("quotesingle"));
    assert_eq!(mac_roman_byte_to_name(0xDB), Some("currency"));
    assert_eq!(mac_roman_byte_to_name(0xAD), Some("notequal"));
    assert_eq!(mac_roman_byte_to_name(0xF0), None);
    assert_eq!(standard_encoding_byte_to_name(0x27), Some("quoteright"));
    assert_eq!(standard_encoding_byte_to_name(0xD0), Some("emdash"));
    assert_eq!(standard_encoding_byte_to_name(0x80), None);
}

/// StandardEncoding: byte 0xA4 must resolve via "fraction", not "currency".
#[test]
fn resolve_via_pdf_encoding_uses_standard_encoding_table_for_standard_base() {
    // GID 1 = fraction (SID 99), GID 2 = currency (SID 103).
    let charset: Vec<u16> = vec![0, 99, 103];
    let string_index: Vec<&[u8]> = vec![];
    let differences: HashMap<u8, String> = HashMap::new();
    let pdf_enc = Encoding::Standard("StandardEncoding".to_string());

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert_eq!(map.get(&0xA4), Some(&1), "StandardEncoding 0xA4 → fraction (GID 1)");
}

/// WinAnsiEncoding regression guard: byte 0x80 still resolves to "Euro".
#[test]
fn resolve_via_pdf_encoding_uses_winansi_table_for_winansi_base() {
    // Same fixture as the MacRoman test — only the declared base differs.
    let charset: Vec<u16> = vec![0, 173, 391];
    let string_index: Vec<&[u8]> = vec![b"Euro"];
    let differences: HashMap<u8, String> = HashMap::new();
    let pdf_enc = Encoding::Standard("WinAnsiEncoding".to_string());

    let map = resolve_bytes_via_pdf_encoding(&charset, &string_index, &pdf_enc, &differences);
    assert_eq!(map.get(&0x80), Some(&2), "WinAnsi 0x80 → Euro (GID 2)");
}

// ==========================================
// Charset capacity: full nGlyphs, not capped at 256
// ==========================================

/// `parse_charset` already handles arbitrary nGlyphs; the cap lives in the
/// caller (`parse_cff_gid_mapping_with_pdf_encoding`). This pins the
/// parser's tolerance for >256 entries so a regression there would
/// surface independently of the caller refactor.
#[test]
fn parse_charset_format0_handles_more_than_256_entries() {
    // Format 0: 1-byte format + 2-byte SID per non-.notdef GID.
    let mut data = vec![0x00u8];
    for gid in 1u16..=299u16 {
        data.extend_from_slice(&gid.to_be_bytes());
    }
    let sids = parse_charset(&data, 0, 300).expect("parse_charset returned None");
    assert_eq!(sids.len(), 300, "300 entries (GID 0 + 299 enumerated)");
    assert_eq!(sids[0], 0, "GID 0 is .notdef (SID 0)");
    assert_eq!(sids[1], 1, "GID 1 → SID 1");
    assert_eq!(sids[256], 256, "GID 256 → SID 256 (past the old 256 cap)");
    assert_eq!(sids[299], 299, "GID 299 → SID 299 (last entry)");
}

/// CFF Top DICT must surface the CharStrings INDEX offset (op 17) so
/// callers can read the real nGlyphs from the INDEX header instead of
/// guessing 256.
#[test]
fn parse_top_dict_surfaces_charstrings_offset() {
    // Minimal top DICT: one operand + op 17 (CharStrings).
    // Operand 1234 encoded as a 3-byte int per CFF DICT encoding:
    //   b0 = 29 (4-byte int marker is 29? Actually 28 = 2-byte, 29 = 4-byte)
    // Use the 2-byte form: b0=28, then 2 BE bytes.
    let mut dict = vec![28u8];
    dict.extend_from_slice(&1234i16.to_be_bytes());
    dict.push(17u8); // op 17 = CharStrings

    let (charstrings_offset, _enc, _charset) = parse_top_dict_with_charstrings(&dict);
    assert_eq!(charstrings_offset, 1234, "Top DICT op 17 → CharStrings offset");
}

/// Read the count field of a CFF INDEX header. nGlyphs is the count of
/// the CharStrings INDEX.
#[test]
fn read_index_count_returns_header_count() {
    // INDEX header: 2-byte count, 1-byte offSize, then offsets+data.
    // For this helper we only need the first 2 bytes.
    let data = [0x01u8, 0x2C]; // count = 300 (0x012C)
    assert_eq!(read_index_count(&data, 0), Some(300));
}

/// A bare CFF whose Top DICT declares `/FontMatrix [1/2048 0 0 1/2048 0 0]`.
///
/// Built here rather than embedded as a fixture. Layout: header
/// `01 00 04 01`, Name INDEX ("Test"), Top DICT INDEX carrying six real
/// operands then operator `12 7`, then an integer and operator `17`
/// (CharStrings), empty String and GlobalSubr INDEXes, and a CharStrings
/// INDEX with two trivial glyphs.
///
/// `1E 0A 00 04 88 28 12 FF` is the real-number encoding of 0.00048828125
/// — nibbles `. 0 0 0 4 8 8 2 8 1 2` terminated by `F`.
const CFF_2048: &[u8] = &[
    0x01, 0x00, 0x04, 0x01, 0x00, 0x01, 0x01, 0x01, 0x05, 0x54, 0x65, 0x73, 0x74, 0x00, 0x01, 0x01,
    0x01, 0x21, 0x1E, 0x0A, 0x00, 0x04, 0x88, 0x28, 0x12, 0xFF, 0x1E, 0x0A, 0xFF, 0x1E, 0x0A, 0xFF,
    0x1E, 0x0A, 0x00, 0x04, 0x88, 0x28, 0x12, 0xFF, 0x1E, 0x0A, 0xFF, 0x1E, 0x0A, 0xFF, 0x0C, 0x07,
    0xC1, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x01, 0x01, 0x06, 0x0B, 0x1C, 0x04, 0x00, 0x8B,
    0x0E, 0x1C, 0x04, 0x00, 0x8B, 0x0E,
];

/// The same font with the `/FontMatrix` operator removed, so the CFF
/// default of 1/1000 applies and nothing should be folded in.
fn cff_without_font_matrix() -> Vec<u8> {
    let mut v = CFF_2048.to_vec();
    // Strip the six real operands and the `0C 07` operator from the Top
    // DICT, leaving only the CharStrings offset — then fix the INDEX
    // offset byte that follows the count/offSize header.
    let start = 18; // first byte of the Top DICT data
    let end = 48; // one past the `0C 07`
    v.drain(start..end);
    v[17] = 0x21 - (end - start) as u8;
    v
}

/// A subsetter targeting a 2048-unit em declares it, and the glyph-space
/// scale must come from the font rather than from the 1000-unit
/// assumption in ISO 32000-1 §9.2.2 ("For **most** types of fonts").
#[test]
fn test_font_matrix_of_one_over_2048_is_read() {
    let sx = parse_cff_font_matrix_scale(CFF_2048)
        .expect("the Top DICT declares a FontMatrix, so a scale must come back");
    assert!(
        (1.0 / sx - 2048.0).abs() < 1.0,
        "expected a 2048-unit em, got 1/{sx} = {}",
        1.0 / sx
    );
}

/// No `/FontMatrix` means the CFF default, and the caller must keep its own
/// 1000-unit assumption rather than being handed a value to fold in.
#[test]
fn test_absent_font_matrix_yields_nothing_to_fold_in() {
    assert_eq!(
        parse_cff_font_matrix_scale(&cff_without_font_matrix()),
        None,
        "a CFF with no FontMatrix must not override the default em size"
    );
}

/// The real-number decoder handles the forms Adobe TN #5176 §4 defines:
/// a decimal point, a leading minus, and an exponent.
#[test]
fn dict_reals_decode() {
    // 0.001 -> nibbles . 0 0 1, terminated
    assert_eq!(parse_dict_real(&[0x1E, 0x0A, 0x00, 0x1F], 0), Some((0.001, 4)));
    // -2.5 -> minus, 2, point, 5
    let (v, _) = parse_dict_real(&[0x1E, 0xE2, 0xA5, 0xFF], 0).expect("negative real");
    assert!((v + 2.5).abs() < 1e-9, "expected -2.5, got {v}");
}

/// A minimal **CID-keyed** CFF: the Top DICT carries ROS (operator `12 30`)
/// and a format-0 charset mapping GID 1 to **CID 100**.
///
/// Built here rather than embedded as a fixture. Layout: header, Name INDEX
/// ("CIDT"), Top DICT INDEX with ROS / CIDCount / charset / CharStrings,
/// empty String and GlobalSubr INDEXes, the charset, then a CharStrings
/// INDEX of two glyphs.
const CFF_CID_KEYED: &[u8] = &[
    0x01, 0x00, 0x04, 0x01, 0x00, 0x01, 0x01, 0x01, 0x05, 0x43, 0x49, 0x44, 0x54, 0x00, 0x01, 0x01,
    0x01, 0x13, 0x1C, 0x01, 0x87, 0x1C, 0x01, 0x88, 0x8B, 0x0C, 0x1E, 0x1C, 0x03, 0xE8, 0x0C, 0x22,
    0xB3, 0x0F, 0xB6, 0x11, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x64, 0x00, 0x02, 0x01, 0x01, 0x05,
    0x09, 0x1C, 0x03, 0xE8, 0x0E, 0x1C, 0x03, 0xE8, 0x0E,
];

/// §9.7.4.2 (`docs/spec/pdf.md`:18641-18644): when the Top DICT uses
/// CIDFont operators the CID must be resolved through the charset, and the
/// NOTE at :18646 warns the CID and GID "may differ". Here CID 100 is
/// glyph 1, so treating the CID as a GID would ask for glyph 100 of a
/// two-glyph font and paint nothing.
#[test]
fn test_cid_keyed_charset_maps_cid_to_gid() {
    let map = parse_cff_cid_to_gid(CFF_CID_KEYED)
        .expect("the Top DICT carries ROS, so this font is CID-keyed");
    assert_eq!(map.get(&100), Some(&1), "CID 100 is GID 1 in this charset; got {map:?}");
}

/// A CFF with no ROS is not CID-keyed, and the same clause (:18649-18650)
/// then says "the CIDs shall be used directly as GID values" — so the
/// caller must get nothing to override that with.
#[test]
fn test_font_without_ros_yields_no_mapping() {
    // CFF_2048 is the FontMatrix fixture above: a plain, non-CID-keyed font.
    assert_eq!(
        parse_cff_cid_to_gid(CFF_2048),
        None,
        "a font whose Top DICT has no ROS operator must not produce a CID map"
    );
}

/// Every glyph of a CFF table is named as `cff::Table::glyph_name` names
/// it, on generated charsets of formats 0, 1 and 2 and the predefined
/// ISOAdobe charset: standard strings, the font's own strings, string
/// ids past both, and ranges running past the last string id.
#[test]
fn test_cff_glyph_names_read_in_one_pass_are_the_tables_names() {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    for round in 0..120 {
        let glyphs = 1 + next(400) as u16;
        let strings: Vec<String> = (0..next(30)).map(|i| format!("g{round}x{i}")).collect();
        let sid = |next: &mut dyn FnMut(u64) -> u64| -> u16 {
            match next(4) {
                0 => next(391) as u16,
                1 => 391 + next(strings.len() as u64 + 3) as u16,
                2 => u16::MAX - next(4) as u16,
                _ => next(500) as u16,
            }
        };
        let format = round % 4;
        let charset: Option<Vec<u8>> = match format {
            0 => {
                let mut c = vec![0];
                for _ in 1..glyphs {
                    c.extend_from_slice(&sid(&mut next).to_be_bytes());
                }
                Some(c)
            },
            1 | 2 => {
                let mut c = vec![format as u8];
                let mut left = usize::from(glyphs) - 1;
                while left > 0 {
                    let take =
                        1 + next(left.min(if format == 1 { 256 } else { 600 }) as u64) as usize;
                    c.extend_from_slice(&sid(&mut next).to_be_bytes());
                    if format == 1 {
                        c.push((take - 1) as u8);
                    } else {
                        c.extend_from_slice(&((take - 1) as u16).to_be_bytes());
                    }
                    left -= take;
                }
                Some(c)
            },
            _ => None,
        };
        let data = cff_with_charset(charset.as_deref(), &strings, glyphs);
        let table = ttf_parser::cff::Table::parse(&data).expect("a valid table");
        let names = CffGlyphNames::parse(&data).expect("a name-keyed table");
        for gid in 0..glyphs.saturating_add(300) {
            assert_eq!(
                names.name(gid),
                table.glyph_name(ttf_parser::GlyphId(gid)),
                "round {round} format {format} glyph {gid}"
            );
        }
    }
}

/// Naming every glyph of a large font whose charset is one range per
/// glyph is linear in its glyph count.
#[test]
fn test_naming_every_glyph_of_a_large_range_charset_is_linear() {
    let glyphs: u16 = 60_000;
    let mut charset = vec![1];
    for g in 1..glyphs {
        charset.extend_from_slice(&(g % 391).to_be_bytes());
        charset.push(0);
    }
    let data = cff_with_charset(Some(&charset), &[], glyphs);
    let started = crate::test_clock::thread_cpu();
    let names = CffGlyphNames::parse(&data).expect("a name-keyed table");
    let named = (0..glyphs).filter(|&g| names.name(g).is_some()).count();
    assert_eq!(named, usize::from(glyphs));
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(2),
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(started)
    );
}

/// Annex C, Table C.1: a name has at most 127 bytes. Every glyph of a font may
/// name one string, so a longer one is no glyph's name.
#[test]
fn test_a_glyph_name_past_the_limit_is_none() {
    let (longest, longer) = (vec![b'n'; 127], vec![b'n'; 128]);
    let strings: Vec<&[u8]> = vec![&longest, &longer];
    assert_eq!(resolve_glyph_name(391, &strings), Some("n".repeat(127)));
    assert_eq!(resolve_glyph_name(392, &strings), None);
}

/// A real number that is not ended takes the rest of the dictionary: reading
/// does not begin again at each byte of it.
#[test]
fn test_a_top_dict_of_unended_real_numbers_is_read_once() {
    // charset 100, Encoding 7, then only the first byte of real numbers.
    let mut dict = vec![239, 15, 146, 16];
    dict.resize(4_000_000, 30);
    let started = crate::test_clock::thread_cpu();
    assert_eq!(parse_top_dict(&dict), (7, 100));
    assert_eq!(parse_top_dict_with_charstrings(&dict), (0, 7, 100));
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}

/// The number of glyphs is that of an INDEX, which has an offset for each of them: one
/// that the program has no room for makes no table of that many entries.
#[test]
fn test_a_program_has_no_more_glyphs_than_it_has_room_for() {
    const CHARSTRINGS: usize = 0xB6 - 139;
    assert_eq!(CFF_CID_KEYED[CHARSTRINGS..CHARSTRINGS + 3], [0, 2, 1]);
    let with = |bytes: [u8; 3]| {
        let mut program = CFF_CID_KEYED.to_vec();
        program[CHARSTRINGS..CHARSTRINGS + 3].copy_from_slice(&bytes);
        parse_cff_cid_to_gid(&program).map(|map| map.len())
    };
    assert_eq!(with([0, 2, 1]), Some(2));
    assert_eq!(with([0xFF, 0xFF, 1]), None);
    assert_eq!(with([0, 2, 0]), None);
    assert_eq!(with([0, 2, 200]), None);
}
