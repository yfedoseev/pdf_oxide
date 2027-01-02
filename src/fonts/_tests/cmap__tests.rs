/// Two CMap streams that land on one slot of the global cache never
/// share a parsed CMap: a hit is taken only for the same bytes.
#[test]
fn test_two_cmaps_on_one_cache_slot_keep_their_own_mappings() {
    let a = LazyCMap::new(b"beginbfchar\n<41> <0058>\nendbfchar".to_vec());
    let mut b = LazyCMap::new(b"beginbfchar\n<41> <0059>\nendbfchar".to_vec());
    b.cache_key = a.cache_key;
    assert_eq!(a.get().expect("a").get(&0x41).as_deref(), Some("X"));
    assert_eq!(b.get().expect("b").get(&0x41).as_deref(), Some("Y"));
    // And a stream read again takes its own entry from the cache.
    let again = LazyCMap::new(b"beginbfchar\n<41> <0058>\nendbfchar".to_vec());
    assert_eq!(again.get().expect("again").get(&0x41).as_deref(), Some("X"));
}

/// The slot depends on every byte of the stream and on its length.
#[test]
fn test_the_cache_slot_reads_every_byte_of_the_stream() {
    let base = compute_stream_hash(b"beginbfchar <41> <0058> endbfchar");
    assert_ne!(base, compute_stream_hash(b"beginbfchar <41> <0059> endbfchar"));
    assert_ne!(base, compute_stream_hash(b"beginbfchar <41> <0058> endbfchar "));
    assert_eq!(base, compute_stream_hash(b"beginbfchar <41> <0058> endbfchar"));
}
/// A ToUnicode CMap that maps the whole two-byte code space through a
/// few sequential ranges keeps them as ranges, with no table of a
/// string per code left behind: a font's `<0000> <00ff> <0000>` and
/// the like are read as runs.
#[test]
fn test_a_tounicode_map_of_whole_sequential_ranges_keeps_no_per_code_table() {
    let data = "1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                    3 beginbfrange\n<0000> <00ff> <0000>\n<0100> <01ff> <0100>\n\
                    <0200> <ffff> <0200>\nendbfrange\n";
    let cmap = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
    assert_eq!(cmap.get(&0x0041).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x4E2D).as_deref(), Some("\u{4E2D}"));
    assert!(
        cmap.chars.capacity() < 1024,
        "a table of {} entries was kept for the ranges",
        cmap.chars.capacity()
    );
}

/// Kept as runs or read a code at a time, a ToUnicode CMap maps every
/// code alike, the later of two definitions of a code winning
/// (§9.10.3): a run over earlier entries, an entry over an earlier run,
/// overlapping runs, a run crossing the surrogates or past the last
/// scalar, a notdef range falling back on a code a run maps, and a map
/// cut at its budget.
#[test]
fn test_a_tounicode_map_read_as_runs_maps_every_code_as_read_code_by_code() {
    let space = "1 begincodespacerange <0000> <FFFF> endcodespacerange\n";
    let cases = [
        "1 beginbfrange\n<0000> <0fff> <0000>\nendbfrange\n\
             2 beginbfchar\n<0041> <0062>\n<0800> <4e2d>\nendbfchar\n",
        "2 beginbfchar\n<0041> <0062>\n<0800> <4e2d>\nendbfchar\n\
             1 beginbfrange\n<0000> <0fff> <0000>\nendbfrange\n",
        "2 beginbfrange\n<0000> <0fff> <0000>\n<0800> <17ff> <3000>\nendbfrange\n\
             1 beginbfrange\n<0400> <04ff> <0100>\nendbfrange\n",
        "1 beginbfrange\n<1000> <1fff> <0100>\nendbfrange\n\
             1 beginbfrange\n<0000> <2fff> <0000>\nendbfrange\n\
             1 beginbfchar\n<1800> <00410042>\nendbfchar\n",
        "1 beginbfrange\n<d000> <e8ff> <d000>\nendbfrange\n",
        "1 beginbfrange\n<0000> <03ff> <10fe00>\nendbfrange\n",
        "1 beginbfrange\n<0000> <00ff> <0000>\nendbfrange\n\
             1 beginnotdefrange\n<f000> <f0ff> <0041>\nendnotdefrange\n",
        "1 beginbfrange\n<0000> <0fff> <0000>\nendbfrange\n\
             1 beginbfrange\n<0100> <0102> [<0066> <00660069> <0067>]\nendbfrange\n",
        "4 beginbfrange\n<0000> <ffff> <0000>\n<0000> <ffff> <1000>\n\
             <0000> <ffff> <2000>\n<0000> <ffff> <3000>\nendbfrange\n",
    ];
    for (i, case) in cases.iter().enumerate() {
        let data = format!("{space}{case}");
        let as_runs = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
        super::RUNS_OFF.with(|off| off.set(true));
        let by_code = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
        super::RUNS_OFF.with(|off| off.set(false));
        assert_eq!(as_runs.is_cut(), by_code.is_cut(), "case {i}: the cut");
        for code in 0..=0xFFFFu32 {
            assert_eq!(as_runs.get(&code), by_code.get(&code), "case {i}: code {code:#06x}");
        }
        for ch in ['A', 'b', ' ', '\u{4E2D}', '\u{3000}', '\u{0100}'] {
            assert_eq!(
                as_runs.lowest_code_for(ch),
                by_code.lowest_code_for(ch),
                "case {i}: the lowest code for {ch:?}"
            );
        }
    }
}

/// A CMap of many ranges, each mapping only a few valid characters (a
/// target just below the last scalar), keeps no run for them: every run
/// spends at least [`MIN_RANGE_RUN`] codes of the budget, so the number
/// of runs a map holds is bounded whatever its ranges, and such ranges
/// are read a code at a time, mapping as they always did.
#[test]
fn test_ranges_of_a_few_valid_codes_each_keep_no_runs() {
    let mut data = String::from("1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
    data.push_str("100 beginbfrange\n");
    for k in 0..100u32 {
        let lo = k * 0x100;
        data.push_str(&format!("<{lo:04x}> <{:04x}> <10fffe>\n", lo + 0xff));
    }
    data.push_str("endbfrange\n");
    let cmap = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
    assert!(cmap.ranges.is_empty(), "{} runs kept", cmap.ranges.len());
    assert_eq!(cmap.get(&0x0000).as_deref(), Some("\u{10FFFE}"));
    assert_eq!(cmap.get(&0x0001).as_deref(), Some("\u{10FFFF}"));
    assert_eq!(cmap.get(&0x0002), None);
}

/// A ToUnicode CMap whose mappings come in several `bfchar` sections and
/// `bfrange` entries is sized once, from the number of mappings read,
/// and does not grow while it is filled.
#[test]
fn test_a_tounicode_map_is_sized_once_from_the_mappings_it_reads() {
    let mut data = String::from("1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
    for block in 0..3u32 {
        data.push_str("100 beginbfchar\n");
        for k in 0..100u32 {
            // Targets out of code order, so no run is folded into a range.
            let code = 0x4000 + block * 100 + k;
            data.push_str(&format!("<{code:04X}> <{:04X}>\n", 0x9FFF - (k * 37 % 1000)));
        }
        data.push_str("endbfchar\n");
    }
    data.push_str("8 beginbfrange\n");
    for r in 0..8u32 {
        let lo = 0x100 + r * 0x200;
        let hi = lo + 0x1FF;
        let mut dst = String::from("[");
        for k in 0..=0x1FFu32 {
            dst.push_str(&format!("<{:04X}>", 0x6000 + (k * 61) % 0x1000));
        }
        dst.push(']');
        data.push_str(&format!("<{lo:04X}> <{hi:04X}> {dst}\n"));
    }
    data.push_str("endbfrange\n");
    CODE_MAP_GROWTHS.with(|g| g.set(0));
    let cmap = parse_tounicode_cmap(data.as_bytes()).expect("parse");
    assert_eq!(cmap.get(&0x4005).as_deref(), Some("\u{9F46}"));
    assert_eq!(CODE_MAP_GROWTHS.with(std::cell::Cell::get), 0, "growths while filling");
}

use super::*;

#[test]
fn test_lowest_code_for_reads_chars_and_ranges() {
    let cmap = parse_tounicode_cmap(
        b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
              2 beginbfchar\n<0030> <0020>\n<0005> <0041>\n endbfchar\n",
    )
    .unwrap();
    assert_eq!(cmap.lowest_code_for(' '), Some(0x30));
    // The space code is found once and kept.
    assert_eq!(cmap.space_code(), Some(0x30));
    assert_eq!(cmap.space_code(), Some(0x30));
    assert_eq!(cmap.lowest_code_for('A'), Some(5));
    assert_eq!(cmap.lowest_code_for('B'), None);
    // A long contiguous run is kept as a range; its codes are found too.
    let cmap = parse_tounicode_cmap(
        b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
              1 beginbfrange\n<0100> <04FF> <0000>\n endbfrange\n",
    )
    .unwrap();
    assert_eq!(cmap.lowest_code_for(' '), Some(0x120));
}

#[test]
fn cid_cmap_reads_cidrange_and_cidchar_entries() {
    let data = b"1 begincodespacerange <0000> <ffff> endcodespacerange\n\
            2 begincidrange <0041> <0050> 19 <0052> <0057> 35 endcidrange\n\
            1 begincidchar <2019> 70 endcidchar";
    let m = parse_cid_cmap(data);
    assert_eq!(m.code_width, 2);
    assert!(m.all_codes_two_byte);
    assert_eq!(m.cid(0x41), Some(19));
    assert_eq!(m.cid(0x50), Some(34));
    assert_eq!(m.cid(0x51), None);
    assert_eq!(m.cid(0x54), Some(37));
    assert_eq!(m.cid(0x2019), Some(70));
    assert_eq!(m.cid(0x60), None);
}

/// A later mapping replaces an earlier one for the codes they share, in
/// program order, whether either is a `cidchar` or a `cidrange` and
/// whichever range starts higher.
#[test]
fn test_a_later_cmap_mapping_replaces_an_earlier_one_for_the_codes_they_share() {
    let cid_of = |body: &str, code: u32| {
        let data = format!("1 begincodespacerange <0000> <FFFF> endcodespacerange\n{body}");
        parse_cid_cmap(data.as_bytes()).cid(code)
    };
    // A later wide range over an earlier narrow one.
    let wide_last = "1 begincidrange <0010> <001F> 50 endcidrange\n\
                         1 begincidrange <0000> <00FF> 20 endcidrange";
    assert_eq!(cid_of(wide_last, 0x15), Some(41));
    assert_eq!(cid_of(wide_last, 0x05), Some(25));
    assert_eq!(cid_of(wide_last, 0x30), Some(68));
    // A later narrow range over an earlier wide one, which keeps the
    // codes on either side.
    let narrow_last = "1 begincidrange <0000> <00FF> 20 endcidrange\n\
                           1 begincidrange <0010> <001F> 50 endcidrange";
    assert_eq!(cid_of(narrow_last, 0x15), Some(55));
    assert_eq!(cid_of(narrow_last, 0x0F), Some(35));
    assert_eq!(cid_of(narrow_last, 0x20), Some(52));
    // A range after a cidchar replaces it; a cidchar after a range
    // replaces the range at its code.
    let range_last = "1 begincidchar <0015> 50 endcidchar\n\
                          1 begincidrange <0000> <00FF> 20 endcidrange";
    assert_eq!(cid_of(range_last, 0x15), Some(41));
    let char_last = "1 begincidrange <0000> <00FF> 20 endcidrange\n\
                         1 begincidchar <0015> 50 endcidchar";
    assert_eq!(cid_of(char_last, 0x15), Some(50));
    assert_eq!(cid_of(char_last, 0x16), Some(42));
    // Within one section, the later entry wins too.
    let one_section = "2 begincidrange <0010> <001F> 50 <0000> <00FF> 20 endcidrange";
    assert_eq!(cid_of(one_section, 0x15), Some(41));
}

#[test]
fn cid_cmap_entries_on_one_line_and_split_lines_are_read() {
    let data = b"begincidrange<0001> <0002> 5<0010>\n<0011> 9 endcidrange";
    let m = parse_cid_cmap(data);
    assert_eq!(m.cid(0x02), Some(6));
    assert_eq!(m.cid(0x11), Some(10));
    assert!(!m.is_empty());
    assert!(!m.all_codes_two_byte, "no codespace declared");
    let mixed = b"2 begincodespacerange <00> <80> <8140> <9ffc> endcodespacerange";
    assert!(!parse_cid_cmap(mixed).all_codes_two_byte);
}

#[test]
fn test_parse_bfchar_single() {
    let data = b"beginbfchar\n<0041> <0041>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
}

#[test]
fn test_parse_bfchar_multiple() {
    let data = b"beginbfchar\n<0041> <0041>\n<0042> <0042>\n<0043> <0043>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
    assert_eq!(cmap.get(&0x43).as_deref(), Some("C"));
}

#[test]
fn a_bfrange_array_written_over_several_lines_is_read_whole() {
    // §9.10.3: a bfrange destination may be an array of strings, one per
    // code. A CMap is PostScript and its line breaks are white space, so
    // an array whose elements stand on lines of their own is one entry.
    let data = b"beginbfrange\n<0010> <0012> [\n<0041>\n<00660069>\n<0043>\n]\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x10).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x11).as_deref(), Some("fi"));
    assert_eq!(cmap.get(&0x12).as_deref(), Some("C"));
}

#[test]
fn bfrange_entries_written_on_one_line_are_all_read() {
    // A CMap is PostScript; its whitespace is not significant. One
    // typesetter's export puts a hundred entries on one line and glues
    // the first to the operator.
    let data = b"1 begincodespacerange <0000> <ffff> endcodespacerange\
                     3 beginbfrange<0bb9> <0bb9> <788d><0bba> <0bba> <7231><0bbe> <0bbe> <5b89>endbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x0bb9).as_deref(), Some("\u{788d}"));
    assert_eq!(cmap.get(&0x0bba).as_deref(), Some("\u{7231}"), "second entry on the line");
    assert_eq!(cmap.get(&0x0bbe).as_deref(), Some("\u{5b89}"), "third entry on the line");
    assert_eq!(cmap.code_width, 2);
}

#[test]
fn bfrange_entry_broken_across_lines_is_one_entry() {
    let data = b"beginbfrange\n<0100>\n<0102>\n<0041>\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x100).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x102).as_deref(), Some("C"));
}

#[test]
fn bfrange_array_entries_on_one_line_are_all_read() {
    let data = b"beginbfrange <0001> <0002> [<0041> <0042>] <0003> <0003> [<0043>] endbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&1).as_deref(), Some("A"));
    assert_eq!(cmap.get(&2).as_deref(), Some("B"));
    assert_eq!(cmap.get(&3).as_deref(), Some("C"), "second array entry on the line");
}

#[test]
fn bfchar_pair_broken_across_lines_is_one_pair() {
    let data = b"beginbfchar\n<0041>\n<0061>\n<0042> <0062>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x41).as_deref(), Some("a"));
    assert_eq!(cmap.get(&0x42).as_deref(), Some("b"));
}

#[test]
fn test_large_bfrange_compresses_and_resolves() {
    // A 513-code contiguous range collapses into `ranges`, leaving `chars`
    // empty, and still resolves via computed range lookup.
    let data = b"beginbfrange\n<0100> <0300> <0500>\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert!(!cmap.ranges.is_empty(), "large contiguous range should compress");
    assert!(cmap.chars.is_empty(), "compressed codes should leave `chars`");
    assert_eq!(cmap.get(&0x100).as_deref(), Some("\u{0500}"));
    assert_eq!(cmap.get(&0x300).as_deref(), Some("\u{0700}"));
    assert_eq!(cmap.get(&0x0FF), None);
    assert_eq!(cmap.get(&0x301), None);
}

#[test]
fn test_bfchar_override_survives_range_compression() {
    // A bfchar after a bfrange wins for that code (§9.10.3); compression must
    // not swallow it (it breaks contiguity and stays in `chars`).
    let data = b"beginbfrange\n<0100> <0300> <0500>\nendbfrange\n\
                     beginbfchar\n<0200> <0041>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x200).as_deref(), Some("A"), "later bfchar must win");
    assert_eq!(cmap.get(&0x1FF).as_deref(), Some("\u{05FF}"));
    assert_eq!(cmap.get(&0x201).as_deref(), Some("\u{0601}"));
}

#[test]
fn test_parse_bfchar_non_ascii() {
    let data = b"beginbfchar\n<00E9> <00E9>\nendbfchar"; // é
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0xE9).as_deref(), Some("é"));
}

#[test]
fn test_parse_bfrange_simple() {
    let data = b"beginbfrange\n<0041> <0043> <0041>\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
    assert_eq!(cmap.get(&0x43).as_deref(), Some("C"));
}

#[test]
fn test_parse_bfrange_ascii_printable() {
    let data = b"beginbfrange\n<0020> <007E> <0020>\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();

    // Check space
    assert_eq!(cmap.get(&0x20).as_deref(), Some(" "));
    // Check '0'
    assert_eq!(cmap.get(&0x30).as_deref(), Some("0"));
    // Check 'A'
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    // Check 'z'
    assert_eq!(cmap.get(&0x7A).as_deref(), Some("z"));
    // Check '~'
    assert_eq!(cmap.get(&0x7E).as_deref(), Some("~"));
}

#[test]
fn test_parse_mixed_bfchar_bfrange() {
    let data =
        b"beginbfchar\n<0041> <0058>\nendbfchar\nbeginbfrange\n<0042> <0044> <0042>\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();

    assert_eq!(cmap.get(&0x41).as_deref(), Some("X")); // Custom mapping
    assert_eq!(cmap.get(&0x42).as_deref(), Some("B")); // Range mapping
    assert_eq!(cmap.get(&0x43).as_deref(), Some("C"));
    assert_eq!(cmap.get(&0x44).as_deref(), Some("D"));
}

#[test]
fn test_parse_empty_cmap() {
    let data = b"";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert!(cmap.is_empty());
}

#[test]
fn test_parse_cmap_with_whitespace() {
    let data = b"beginbfchar\n  <0041>    <0041>  \n  <0042>  <0042>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
}

#[test]
fn test_parse_bfchar_line() {
    assert_eq!(parse_bfchar_line("<0041> <0041>"), vec![(0x41, "A".to_string())]);
    assert_eq!(parse_bfchar_line("<00E9> <00E9>"), vec![(0xE9, "é".to_string())]);
    assert!(parse_bfchar_line("invalid line").is_empty());
}

#[test]
fn test_parse_bfchar_multiple_pairs_per_line() {
    let result = parse_bfchar_line("<01> <0041> <02> <0042> <03> <0043>");
    assert_eq!(result.len(), 3);
    assert_eq!(result[0], (0x01, "A".to_string()));
    assert_eq!(result[1], (0x02, "B".to_string()));
    assert_eq!(result[2], (0x03, "C".to_string()));
}

#[test]
fn test_a_notdefrange_destination_that_is_not_hex_maps_nothing() {
    assert_eq!(
        parse_notdefrange_line("<0001> <0002> <FFFD>", 16),
        Some(vec![(1, "\u{FFFD}".to_string()), (2, "\u{FFFD}".to_string())])
    );
    for bad in [
        "<0001> <0002> <+FFD>",
        "<0001> <0002> <FF\u{FFFD}D>",
        "<0001> <0002> <\u{A0}FFFD>",
    ] {
        assert_eq!(parse_notdefrange_line(bad, 16), None, "{bad:?}");
    }
}

#[test]
fn test_pdf_white_space_inside_a_hex_string_is_ignored_and_other_space_is_not() {
    assert_eq!(hex_digits("00 4\n1\t\r\x0c\0"), Some("0041".to_string()));
    assert_eq!(hex_digits("00\u{A0}41"), None);
    assert_eq!(hex_digits("00\u{3000}41"), None);
    assert_eq!(hex_digits(""), Some(String::new()));
}

/// §9.7.6.2–3: a four-byte codespace is four bytes long, and notdef
/// mappings give the CID of a code no character mapping covers.
#[test]
fn test_cid_cmap_four_byte_codespace_and_notdef() {
    let map = parse_cid_cmap(
        b"1 begincodespacerange <00000000> <FFFFFFFF> endcodespacerange \
              1 begincidrange <00000041> <0000005A> 34 endcidrange \
              1 beginnotdefrange <00000000> <0000001F> 1 endnotdefrange \
              1 beginnotdefchar <00000060> 2 endnotdefchar",
    );
    assert!(!map.all_codes_two_byte, "four bytes is not two");
    assert_eq!(map.code_len_at(&[0, 0, 0, 0x41]), 4);
    assert_eq!(map.cid(0x41), Some(34));
    assert_eq!(map.cid(0x05), None);
    assert_eq!(map.notdef_cid(0x05), Some(1));
    assert_eq!(map.notdef_cid(0x60), Some(2));
    assert_eq!(map.notdef_cid(0x61), None);
}

/// A CMap of many wide ranges is expanded only as far as its budget:
/// the mappings stop at the budget, and no range is built past it.
#[test]
fn test_tounicode_expansion_stops_at_its_budget() {
    let mut data = String::from("1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
    data.push_str("100 beginbfrange\n");
    for _ in 0..100 {
        data.push_str("<0000> <FFFF> <0041>\n");
    }
    data.push_str("endbfrange\n");
    let started = crate::test_clock::thread_cpu();
    let cmap = parse_tounicode_cmap(data.as_bytes()).unwrap();
    assert!(cmap.len() <= 0x10000, "one code space's worth: {}", cmap.len());
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started)
            < std::time::Duration::from_secs(20)
    );
}

/// Overlapping notdef ranges: the lookup finds a covering range however
/// they are ordered and nested.
#[test]
fn test_notdef_lookup_with_overlapping_ranges() {
    let map = parse_cid_cmap(
        b"1 begincodespacerange <00> <FF> endcodespacerange \
              3 beginnotdefrange <00> <FF> 1 <10> <1F> 2 <40> <41> 3 endnotdefrange",
    );
    assert!(map.notdef_cid(0x05).is_some());
    assert!(map.notdef_cid(0x15).is_some());
    assert!(map.notdef_cid(0x80).is_some(), "only the wide range reaches 0x80");
    assert_eq!(map.notdef_cid(0x80), Some(1));
    assert_eq!(map.notdef_cid(0x41), Some(3));
}

#[test]
fn test_bfrange_maps_every_code_of_a_wide_range() {
    // §9.10.3: every code maps, past the first 10 001 too.
    let m = parse_bfrange_line("<4E00> <9FA5> <4E00>").unwrap();
    assert_eq!(m.len(), 0x9FA5 - 0x4E00 + 1);
    assert_eq!(m.last(), Some(&(0x9FA5, "\u{9FA5}".to_string())));
    // A reversed range maps nothing.
    assert!(parse_bfrange_line("<0058> <0041> <0058>")
        .unwrap_or_default()
        .is_empty());
    // A range wider than every two-byte code is cut there.
    // (Destinations in the surrogate block have no character and are
    // left out.)
    let m = parse_bfrange_line("<00000000> <FFFFFFFF> <0041>").unwrap();
    assert_eq!(m.last().map(|e| e.0), Some(MAX_RANGE_CODES - 1));
}

#[test]
fn test_parse_bfrange_line() {
    let result = parse_bfrange_line("<0041> <0043> <0041>").unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result[0], (0x41, "A".to_string()));
    assert_eq!(result[1], (0x42, "B".to_string()));
    assert_eq!(result[2], (0x43, "C".to_string()));
}

/// An eight-digit destination is two UTF-16 units: two BMP characters,
/// counted up in the last one, or a surrogate pair; a zero first unit
/// is padding.
#[test]
fn test_eight_digit_bfrange_destination_is_two_units() {
    let pairs = |line| parse_bfrange_line(line).unwrap();
    assert_eq!(
        pairs("<0041> <0043> <00660066>"),
        vec![
            (0x41, "ff".into()),
            (0x42, "fg".into()),
            (0x43, "fh".into())
        ]
    );
    assert_eq!(pairs("<0041> <0041> <00010041>"), vec![(0x41, "\u{1}A".into())]);
    assert_eq!(
        pairs("<0050> <0051> <D835DC00>"),
        vec![(0x50, "\u{1D400}".into()), (0x51, "\u{1D401}".into())]
    );
    assert_eq!(pairs("<0041> <0042> <00000041>"), vec![(0x41, "A".into()), (0x42, "B".into())]);
    assert_eq!(decode_utf16_surrogate_pair(0x0066_0069).as_deref(), Some("fi"));
}

#[test]
fn test_parse_bfrange_line_single_char() {
    let result = parse_bfrange_line("<0041> <0041> <0041>").unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0], (0x41, "A".to_string()));
}

#[test]
fn test_parse_bfrange_line_invalid() {
    assert!(parse_bfrange_line("invalid").is_none());
}

#[test]
fn test_extract_sections() {
    let content =
        "before\nbeginbfchar\ndata1\nendbfchar\nmiddle\nbeginbfchar\ndata2\nendbfchar\nafter";
    let sections = extract_sections(content, "beginbfchar", "endbfchar");
    assert_eq!(sections.len(), 2);
    assert!(sections[0].contains("data1"));
    assert!(sections[1].contains("data2"));
}

#[test]
fn test_extract_sections_none() {
    let content = "no sections here";
    let sections = extract_sections(content, "beginbfchar", "endbfchar");
    assert_eq!(sections.len(), 0);
}

#[test]
fn test_parse_cid_to_unicode() {
    let data = b"beginbfchar\n<0041> <0041>\nendbfchar";
    let cmap = parse_cid_to_unicode(data).unwrap();
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
}

#[test]
fn test_parse_hex_case_insensitive() {
    let data = b"beginbfchar\n<00aB> <00Ab>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0xAB).as_deref(), Some("«"));
}

#[test]
fn test_parse_multiple_sections() {
    let data = b"beginbfchar\n<0041> <0041>\nendbfchar\nbeginbfchar\n<0042> <0042>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.len(), 2);
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
}

#[test]
fn test_parse_bfchar_ligature() {
    // Test single glyph to multiple characters (ligature expansion)
    let data = b"beginbfchar\n<000C> <00660069>\nendbfchar"; // fi ligature
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x0C).as_deref(), Some("fi"));
}

#[test]
fn test_parse_bfchar_multiple_ligatures() {
    // Test multiple ligature mappings
    let data = b"beginbfchar\n<000B> <00660066>\n<000C> <00660069>\n<000D> <0066006C>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x0B).as_deref(), Some("ff")); // ff
    assert_eq!(cmap.get(&0x0C).as_deref(), Some("fi")); // fi
    assert_eq!(cmap.get(&0x0D).as_deref(), Some("fl")); // fl
}

/// The array form of `bfrange` computed `end - start + 1` and `start + i`
/// unchecked, as the sequential form no longer did: a reversed range
/// underflowed and `<00000000> <FFFFFFFF>` overflowed the `+ 1`.
#[test]
fn test_a_reversed_bfrange_array_maps_nothing() {
    assert!(parse_bfrange_line("<0005> <0001> [<0041> <0042>]").is_none_or(|m| m.is_empty()));
}

#[test]
fn test_a_full_width_bfrange_array_maps_only_its_entries() {
    let m = parse_bfrange_line("<00000000> <FFFFFFFF> [<0041> <0042>]").unwrap();
    assert_eq!(m, vec![(0, "A".to_string()), (1, "B".to_string())]);
}

#[test]
fn test_a_bfrange_array_ending_at_the_last_code_stops_there() {
    let m = parse_bfrange_line("<FFFFFFFE> <FFFFFFFF> [<0041> <0042> <0043>]").unwrap();
    assert_eq!(
        m,
        vec![
            (0xFFFF_FFFE, "A".to_string()),
            (0xFFFF_FFFF, "B".to_string())
        ]
    );
}

#[test]
fn test_parse_bfrange_array_ligatures() {
    // Test bfrange with array format containing ligature mappings
    // Example from PDF spec: <005F> <0061> [<00660066> <00660069> <00660066006C>]
    let data = b"beginbfrange\n<005F> <0061> [<00660066> <00660069> <00660066006C>]\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x5F).as_deref(), Some("ff")); // code 0x5F -> "ff"
    assert_eq!(cmap.get(&0x60).as_deref(), Some("fi")); // code 0x60 -> "fi"
    assert_eq!(cmap.get(&0x61).as_deref(), Some("ffl")); // code 0x61 -> "ffl"
}

#[test]
fn test_parse_bfrange_array_mixed() {
    // Test bfrange with array containing both single and multi-character mappings
    let data = b"beginbfrange\n<0010> <0012> [<0041> <00660069> <0043>]\nendbfrange";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.get(&0x10).as_deref(), Some("A")); // code 0x10 -> "A"
    assert_eq!(cmap.get(&0x11).as_deref(), Some("fi")); // code 0x11 -> "fi"
    assert_eq!(cmap.get(&0x12).as_deref(), Some("C")); // code 0x12 -> "C"
}

#[test]
fn test_parse_zekat_cmap() {
    let cmap_data = r#"
/CIDInit /ProcSet findresource begin
19 dict begin
begincmap
/CIDSystemInfo
<< /Registry (Adobe)
/Ordering (UCS)
/Supplement 0
>> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfrange
<0003> <0004> <0020>
endbfrange
3 beginbfchar
<000F> <002C>
<0011> <002E>
<0024> <0041>
endbfchar
1 beginbfrange
<0027> <0029> <0044>
endbfrange
2 beginbfchar
<002C> <0049>
<002E> <004B>
endbfchar
2 beginbfrange
<0030> <0032> <004D>
<0035> <0037> <0052>
endbfrange
2 beginbfchar
<0039> <0056>
<003D> <005A>
endbfchar
5 beginbfrange
<0044> <0048> <0061>
<004A> <004C> <0067>
<004E> <0053> <006B>
<0055> <0059> <0072>
<005C> <005D> <0079>
endbfrange
5 beginbfchar
<006B> <00E2>
<006F> <00E7>
<007C> <00F6>
<0081> <00FC>
<00AB> <2026>
endbfchar
1 beginbfrange
<00B3> <00B4> <201C>
endbfrange
4 beginbfchar
<00C6> <00C2>
<00D5> <0131>
<00F7> <011F>
<00FA> <015F>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"#
    .as_bytes();

    let cmap = parse_tounicode_cmap(cmap_data).expect("Failed to parse CMap");

    // Letters at their offset codes
    assert_eq!(cmap.get(&0x3D).as_deref(), Some("Z"));
    assert_eq!(cmap.get(&0x24).as_deref(), Some("A"));
    assert_eq!(cmap.get(&0xC6).as_deref(), Some("\u{00C2}")); // Â
}

/// `/WMode 1 def` on a CMap stream marks the font as vertical writing,
/// even when the CMap name does not advertise a `-V` suffix. This is the
/// authoritative signal per ISO 32000-1 §9.7.5.4 and is required for
/// embedded CMap streams used by tategaki layouts where the writer keeps
/// a horizontal-shaped CMap name but flips the writing mode internally.
#[test]
fn test_parse_wmode_vertical() {
    let data = b"\
/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
/WMode 1 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.wmode, 1, "explicit /WMode 1 def must set vertical writing");
    // Sanity: rest of the CMap still parses correctly.
    assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    assert_eq!(cmap.code_width, 2);
}

/// Default WMode is `0` (horizontal) when the directive is absent. Most
/// ToUnicode CMaps for horizontal text omit `/WMode` entirely; this
/// guards the dominant code path.
#[test]
fn test_parse_wmode_default_horizontal() {
    let data = b"beginbfchar\n<0041> <0041>\nendbfchar";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.wmode, 0, "missing /WMode must default to horizontal");
}

/// `/WMode 0 def` is a no-op but must be parsed without warning.
#[test]
fn test_parse_wmode_explicit_horizontal() {
    let data = b"\
begincmap
/WMode 0 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.wmode, 0);
}

/// M5: a `/WMode N def` directive that lives inside a PostScript
/// comment (`%` to end-of-line, §3.3.1) must NOT flip the writing
/// mode. Without comment-stripping, this commented-out producer
/// debug line would silently switch a horizontal CMap to vertical.
#[test]
fn test_parse_wmode_ignored_inside_postscript_comment() {
    // First-line commented-out directive — must be ignored.
    let data = b"\
begincmap
% /WMode 1 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.wmode, 0, "/WMode 1 def inside a PostScript comment must be ignored");
}

/// M5 corollary: a legitimate `/WMode 1 def` on a later line is
/// still picked up even when an earlier line carries an unrelated
/// comment.
#[test]
fn test_parse_wmode_after_comment_still_seen() {
    let data = b"\
begincmap
% some prologue comment unrelated to wmode
/WMode 1 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(cmap.wmode, 1);
}

/// M6: a non-standard `/WMode 2 def` must NOT silently flip writing
/// mode; the spec only defines 0 and 1 (§9.7.5.4). Parser returns
/// None (callers fall back to horizontal default) and emits a warn
/// log so producer bugs are diagnosable.
#[test]
fn test_parse_wmode_non_standard_value_falls_back() {
    let data = b"\
begincmap
/WMode 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
    let cmap = parse_tounicode_cmap(data).unwrap();
    assert_eq!(
        cmap.wmode, 0,
        "/WMode 2 def is non-standard; parser must fall back to horizontal"
    );
}

/// The fields of a CID CMap in a fixed order, for comparing two maps.
fn cid_cmap_fields(m: &CidCMap) -> String {
    let mut chars: Vec<_> = m.chars.iter().map(|(k, v)| (*k, *v)).collect();
    chars.sort_unstable();
    format!(
        "{chars:?}|{:?}|{}|{}|{:?}|{:?}|{:?}|{:?}|{}|{}",
        m.ranges,
        m.code_width,
        m.all_codes_two_byte,
        m.codespaces,
        m.notdef,
        m.notdef_reach,
        m.predefined,
        m.notdef_cut,
        m.base.is_some(),
    )
}

/// The scanner that reads `cidrange`, `cidchar`, `notdef…` and codespace
/// entries builds the same map the regular-expression reader built, on
/// well-formed programs and on generated malformed ones: stray brackets,
/// non-hex characters inside `<…>`, white space inside codes, digits of
/// other scripts and numerals that are no decimal digits (superscripts,
/// fractions, Roman numerals, circled digits) after a CID, codes and
/// CIDs past their range, sections left open.
#[test]
fn test_the_cid_cmap_scanner_reads_what_the_regex_reader_read() {
    let mut cases: Vec<String> = vec![
        "begincodespacerange <00> <FF> endcodespacerange".into(),
        "begincodespacerange <0000> <FFFF> endcodespacerange \
             begincidrange <0000> <00FF> 1 <0100> <01FF> 300 endcidrange \
             begincidchar <0041> 65 <0042> 70000 endcidchar"
            .into(),
        "begincodespacerange <00> <80> <8140> <FFFF> endcodespacerange \
             begincidrange <0 0> <0 F> 10 endcidrange \
             beginnotdefrange <00> <1F> 1 endnotdefrange \
             beginnotdefchar <7F> 2 endnotdefchar"
            .into(),
        "begincidrange <00> <0G> 5 <10> <1F> 7 endcidrange".into(),
        "begincidchar <<41> 3 <42> x <43> \u{663} <44>\u{a0}9 endcidchar".into(),
        "begincidrange <20> <10> 1 <30> <40> endcidrange <50> <60> 2".into(),
        "begincodespacerange <0000> foo <FFFF> <00> <FF> endcodespacerange".into(),
        "begincidchar <123456789> 1 <41> 65536 endcidchar".into(),
        "begincidchar <41> 12\u{b3} endcidchar".into(),
        "begincidrange <41> <42> 7\u{bd} <43> <44> 3\u{2163} endcidrange".into(),
        "begincidchar <41> 1\u{2460} <42> 4\u{663} <43> \u{967}2 endcidchar".into(),
    ];
    let pieces = [
        "<",
        ">",
        "00",
        "0A",
        "ff",
        "FFFF",
        "8140",
        " ",
        "\n",
        "\t",
        "1",
        "12",
        "65535",
        "70000",
        "x",
        "<<",
        ">>",
        "\u{663}",
        "\u{967}",
        "\u{b3}",
        "\u{b2}",
        "\u{bd}",
        "\u{2163}",
        "\u{2460}",
        "\u{a0}",
        "[",
        "]",
        "begincidrange",
        "endcidrange",
        "begincidchar",
        "endcidchar",
        "begincodespacerange",
        "endcodespacerange",
        "beginnotdefrange",
        "endnotdefrange",
        "beginnotdefchar",
        "endnotdefchar",
    ];
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    for _ in 0..4000 {
        let len = 4 + next(80);
        cases.push((0..len).map(|_| pieces[next(pieces.len())]).collect());
    }
    for case in &cases {
        assert_eq!(
            cid_cmap_fields(&parse_cid_cmap(case.as_bytes())),
            cid_cmap_fields(&parse_cid_cmap_regex(case.as_bytes())),
            "{case:?}"
        );
    }
}

/// A section of hundreds of thousands of `<`, with and without a `>`
/// after them, is read in time linear in its length.
#[test]
fn test_a_section_of_open_brackets_is_read_in_linear_time() {
    let opens = "<".repeat(400_000);
    for tail in ["", ">", "> x", "> <", "<41"] {
        for section in ["codespacerange", "cidrange", "cidchar"] {
            let program = format!("begin{section} {opens}{tail} end{section}");
            let started = crate::test_clock::thread_cpu();
            let _ = parse_cid_cmap(program.as_bytes());
            assert!(
                crate::test_clock::thread_cpu().saturating_sub(started)
                    < std::time::Duration::from_secs(5),
                "{section} {tail:?}: {:?}",
                crate::test_clock::thread_cpu().saturating_sub(started)
            );
        }
    }
}

/// The fields of a ToUnicode CMap in a fixed order, for comparing two
/// maps.
fn tounicode_fields(m: &CMap) -> String {
    let mut chars: Vec<_> = m.chars.iter().map(|(k, v)| (*k, v.clone())).collect();
    chars.sort_unstable();
    format!(
        "{chars:?}|{:?}|{:?}|{}|{}|{}",
        m.ranges, m.notdef_ranges, m.code_width, m.wmode, m.cut
    )
}

/// `/WMode` as the reader found it with a regular expression, comments
/// stripped from every stream.
fn wmode_by_regex(content: &str) -> Option<u8> {
    let cleaned: String = content
        .lines()
        .map(|line| match line.find('%') {
            Some(idx) => &line[..idx],
            None => line,
        })
        .collect::<Vec<_>>()
        .join("\n");
    match CMapRegexOracle::wmode_digits(&cleaned)?
        .parse::<u32>()
        .ok()?
    {
        0 => Some(0),
        1 => Some(1),
        _ => None,
    }
}

/// Programs for the reader oracles: hand-written ones, then `count`
/// generated from `pieces` with a fixed seed.
fn generated_programs(seed: u64, pieces: &[&str], count: usize) -> Vec<String> {
    let mut state = seed;
    let mut next = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    (0..count)
        .map(|_| {
            let len = 4 + next(90);
            (0..len).map(|_| pieces[next(pieces.len())]).collect()
        })
        .collect()
}

/// The scanner that reads a ToUnicode CMap — codespace widths, `bfchar`,
/// `bfrange` in both forms, `notdefrange` and `/WMode` — builds the map
/// the regular-expression reader built, on well-formed programs and on
/// generated malformed ones: stray and nested brackets, arrays left
/// open or empty, words for destinations, white space of other scripts,
/// comments, sections left open.
#[test]
fn test_the_tounicode_scanner_reads_what_the_regex_reader_read() {
    let mut cases: Vec<String> = vec![
        "begincodespacerange <00> <FF> endcodespacerange beginbfchar <41> <0041> \
             endbfchar"
            .into(),
        "begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n2 beginbfchar\n<01> \
             <0041><02> <00660066>\nendbfchar\nbeginbfrange <10> <12> [<0061> <0062> <0063>] \
             <20> <22> <0030> <30> <31> [<> <0041>] <40> <41> [ ] endbfrange"
            .into(),
        "/WMode 1 def beginbfrange <00> <02> <D835DF0C> endbfrange".into(),
        "% /WMode 1 def\n/WMode\t0  def beginbfchar <41> <space> <42> <Tab> endbfchar".into(),
        "beginnotdefrange <00> <1F> <FFFD> <20> <21> <space> endnotdefrange".into(),
        "beginbfrange <0 1> <0 3> [<00 41> <0042>\n<0043>] <<50> <51> <0050> endbfrange".into(),
        "beginbfrange <60> <62> [<0061> <0062> endbfrange beginbfrange <70> <71> \
             <0070> endbfrange"
            .into(),
        "beginbfchar <41>\u{a0}<0041> <42>\u{2028}<0042> <4\u{663}> <0043> endbfchar".into(),
        "beginbfrange <00> <01> [<0041>]] <02> <03> [[<0041> <0042>] endbfrange".into(),
    ];
    let pieces = [
        "<",
        ">",
        "<>",
        "[",
        "]",
        "00",
        "01",
        "1F",
        "41",
        "0041",
        "0062",
        "01FF",
        "D835",
        "DF0C",
        "00660066",
        "space",
        "Tab",
        "x",
        " ",
        "  ",
        "\n",
        "\r\n",
        "\t",
        "\u{a0}",
        "\u{2028}",
        "\u{663}",
        "%",
        "/WMode",
        "0",
        "1",
        "2",
        "def",
        "beginbfchar",
        "endbfchar",
        "beginbfrange",
        "endbfrange",
        "beginnotdefrange",
        "endnotdefrange",
        "begincodespacerange",
        "endcodespacerange",
    ];
    cases.extend(generated_programs(0x9e37_79b9_7f4a_7c15, &pieces, 4000));
    for case in &cases {
        let scanned = parse_tounicode_with::<CMapScanner>(case.as_bytes()).unwrap();
        let matched = parse_tounicode_with::<CMapRegexOracle>(case.as_bytes()).unwrap();
        assert_eq!(tounicode_fields(&scanned), tounicode_fields(&matched), "{case:?}");
        assert_eq!(parse_wmode_directive_public(case), wmode_by_regex(case), "{case:?}");
    }
}

/// The `usecmap` operand is found where the regular expression found it:
/// the first name followed by white space and the whole word, whatever
/// script the characters around it are in.
#[test]
fn test_the_usecmap_scanner_finds_what_the_regex_found() {
    let mut cases: Vec<String> = vec![
        "/90ms-RKSJ-H usecmap".into(),
        "/CMapName /Custom def /Base-H\nusecmap begincmap".into(),
        "/A usecmapX /B usecmap".into(),
        "/A usecmap_ /B usecmap\u{301} /C usecmap\u{b2}".into(),
        "//A  usecmap".into(),
        "/A(usecmap /B usecmap(".into(),
        "/\u{e9}t\u{e9}\u{a0}usecmap".into(),
    ];
    let pieces = [
        "/", "A", "Base-H", "\u{e9}", " ", "\n", "\u{a0}", "usecmap", "usecmap", "X", "_",
        "\u{301}", "\u{b2}", "\u{663}", "(", ")", "<", ">", "[", "]", ".", "\u{2028}",
    ];
    cases.extend(generated_programs(0x2545_f491_4f6c_dd1d, &pieces, 4000));
    for case in &cases {
        assert_eq!(
            usecmap_operand(case.as_bytes()),
            usecmap_operand_regex(case.as_bytes()),
            "{case:?}"
        );
    }
}

/// A `bfrange` or `bfchar` section of hundreds of thousands of `<`, or
/// of entries whose arrays are never closed, is read in time linear in
/// its length.
#[test]
fn test_a_tounicode_section_of_open_brackets_is_read_in_linear_time() {
    let opens = "<".repeat(400_000);
    let unclosed = "<00> <01> [".repeat(100_000);
    for body in [
        opens.clone(),
        format!("{opens}>"),
        format!("{opens}> <"),
        unclosed,
    ] {
        for section in ["bfrange", "bfchar", "notdefrange", "codespacerange"] {
            let program = format!("begin{section} {body} end{section}");
            let started = crate::test_clock::thread_cpu();
            let _ = parse_tounicode_cmap(program.as_bytes());
            assert!(
                crate::test_clock::thread_cpu().saturating_sub(started)
                    < std::time::Duration::from_secs(5),
                "{section}: {:?}",
                crate::test_clock::thread_cpu().saturating_sub(started)
            );
        }
    }
}

/// The code readers that work on characters give what the string
/// readers they replaced gave, on generated strings of hex digits,
/// white space of both kinds, signs and other characters.
#[test]
fn test_hex_codes_read_from_characters_match_the_string_readers() {
    let pieces = [
        "0", "7", "9", "a", "F", "f", "1F", " ", "\t", "\n", "\u{a0}", "\u{2028}", "+", "-", "x",
        "\u{663}", "FFFFFFFF", "1", "\0", "\x0c",
    ];
    let strings = generated_programs(0x1234_5678_9abc_def1, &pieces, 20_000);
    for h in strings
        .iter()
        .map(|s| s.chars().take(12).collect::<String>())
    {
        let h = h.as_str();
        assert_eq!(
            hex_code(h),
            hex_digits(h).and_then(|d| u32::from_str_radix(&d, 16).ok()),
            "{h:?}"
        );
        assert_eq!(
            spaced_hex_value(h),
            u32::from_str_radix(&h.replace(char::is_whitespace, ""), 16).ok(),
            "{h:?}"
        );
        assert_eq!(spaced_hex_len(h), h.replace(char::is_whitespace, "").len(), "{h:?}");
    }
}

/// A section without an end is passed over, and the end of its kind is not
/// looked for again in all that follows.
#[test]
fn test_sections_that_do_not_end_are_passed_over_in_one_reading() {
    let mut cmap = String::from("beginbfchar <41> <0058> endbfchar ");
    cmap += &"beginbfchar ".repeat(300_000);
    cmap += "beginbfrange <42> <43> <0059> endbfrange ";
    cmap += &"beginbfrange ".repeat(300_000);
    let started = crate::test_clock::thread_cpu();
    let sections: Vec<(bool, &str)> = bf_sections_in_document_order(&cmap)
        .map(|(kind, body)| (matches!(kind, BfSectionKind::Range), body))
        .collect();
    assert_eq!(sections, [(false, " <41> <0058> "), (true, " <42> <43> <0059> ")]);
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}

/// §9.10.3: a destination is a string of up to 512 bytes. A longer one is not given to
/// every code of a range.
#[test]
fn test_a_range_does_not_repeat_a_string_longer_than_a_destination() {
    let mapped = |units: usize| {
        let entry = format!("<0000> <0FFF> <{}>", "0061".repeat(units));
        let mappings = parse_bfrange_line(&entry)?;
        Some((mappings.len(), mappings[1].1.clone()))
    };
    assert_eq!(mapped(3), Some((4096, "aab".to_string())));
    assert_eq!(mapped(256), Some((4096, format!("{}b", "a".repeat(255)))));
    assert_eq!(mapped(257), None);
}
