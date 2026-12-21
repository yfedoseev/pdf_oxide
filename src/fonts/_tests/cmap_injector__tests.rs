use super::*;

fn minimal_otf() -> Vec<u8> {
    // 12-byte SFNT header + zero tables. Not a valid font on its
    // own (no required tables) but a usable test scaffold for the
    // table-directory rewriting code paths.
    let mut buf = Vec::new();
    write_be_u32(&mut buf, SFNT_OTTO);
    write_be_u16(&mut buf, 0); // numTables
    write_be_u16(&mut buf, 0); // searchRange
    write_be_u16(&mut buf, 0); // entrySelector
    write_be_u16(&mut buf, 0); // rangeShift
    buf
}

#[test]
fn empty_map_returns_none() {
    let font = minimal_otf();
    let map = HashMap::new();
    assert!(inject_unicode_cmap(&font, &map).is_none());
}

#[test]
fn invalid_sfnt_returns_none() {
    let font = vec![0u8; 32];
    let mut map = HashMap::new();
    map.insert(0x41u32, 65u16);
    assert!(inject_unicode_cmap(&font, &map).is_none());
}

#[test]
fn injects_into_empty_otf() {
    let font = minimal_otf();
    let mut map = HashMap::new();
    map.insert(b'A' as u32, 65u16);
    map.insert(b'B' as u32, 66u16);
    let patched = inject_unicode_cmap(&font, &map).expect("patch ok");
    // Should have one table now (the cmap).
    assert_eq!(read_u16(&patched, 4).unwrap(), 1);
    // First table tag should be 'cmap'.
    assert_eq!(read_u32(&patched, 12).unwrap(), TAG_CMAP);
}

#[test]
fn segment_coalescing_consecutive_cps_consecutive_gids() {
    let mut map = HashMap::new();
    for i in 0..10u32 {
        map.insert(b'A' as u32 + i, 100 + i as u16);
    }
    let cmap = build_format4_cmap(&map).expect("build cmap");
    // segCountX2 lives at offset 6 of the format-4 header (cmap
    // header is 4 + 8 = 12 bytes before subtable; segCountX2 is
    // at subtable+6 → byte 18).
    let seg_count_x2 = read_u16(&cmap, 18).unwrap();
    // Should have 1 real segment + 1 sentinel = 2 segments → 4.
    assert_eq!(seg_count_x2, 4);
}
