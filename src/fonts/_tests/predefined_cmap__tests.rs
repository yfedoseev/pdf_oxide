use super::*;

fn cid(name: &str, code: u32) -> Option<u16> {
    predefined_cmap(name).unwrap().cid(code)
}

/// Every name of Table 118 but Identity-H and Identity-V is present,
/// with the collection its file declares.
#[test]
fn test_table_118_is_complete() {
    assert_eq!(directory().len(), 59);
    for (name, ordering) in [
        ("GBK2K-V", "GB1"),
        ("UniCNS-UTF16-H", "CNS1"),
        ("83pv-RKSJ-H", "Japan1"),
        ("H", "Japan1"),
        ("KSCpc-EUC-H", "Korea1"),
    ] {
        assert_eq!(collection_of(name).map(|c| c.0), Some(ordering), "{name}");
    }
    assert!(predefined_cmap("Identity-H").is_none());
    assert!(predefined_cmap("UniJIS-UTF32-H").is_none());
}

/// The writing mode is read off a CMap's name without unpacking the tables,
/// so every table must declare the mode its name implies.
#[test]
fn test_each_name_implies_the_writing_mode_its_table_declares() {
    let implied: Vec<_> = directory()
        .iter()
        .map(|e| (e.name, crate::fonts::font_dict::wmode_from_predefined_cmap_name(e.name)))
        .collect();
    let declared: Vec<_> = directory().iter().map(|e| (e.name, e.wmode)).collect();
    assert_eq!(implied, declared);
}

/// Values read from Adobe's files: GBK-EUC-H `<20>` is CID 7716 and
/// `<21>`–`<7E>` start at 814, so `1` (`<31>`) is 830.
#[test]
fn test_single_byte_codes_of_gbk_euc() {
    assert_eq!(cid("GBK-EUC-H", 0x20), Some(7716));
    assert_eq!(cid("GBK-EUC-H", 0x21), Some(814));
    assert_eq!(cid("GBK-EUC-H", 0x31), Some(830));
    assert_eq!(cid("GBK-EUC-H", 0xB0A1), Some(940));
}

/// Two-byte codes in each family, and the four-byte codes of GBK2K
/// (GB 18030) and CNS-EUC (EUC-TW planes 1–3).
#[test]
fn test_multi_byte_codes() {
    assert_eq!(cid("90ms-RKSJ-H", 0x8140), Some(633)); // ideographic space
    assert_eq!(cid("90ms-RKSJ-H", 0x889F), Some(1125)); // 亜
    assert_eq!(cid("ETen-B5-H", 0xA440), Some(595)); // 一
    assert_eq!(cid("KSCms-UHC-H", 0xB0A1), Some(1086)); // 가
    assert_eq!(cid("CNS-EUC-H", 0xC4A1), Some(595)); // 一, plane 1 in two bytes
    assert_eq!(cid("CNS-EUC-H", 0x8EA1C4A1), Some(595)); // the same, in four
    assert_eq!(cid("GBK2K-H", 0x81308436), Some(22354));
    assert_eq!(cid("GBK2K-H", 0x81308130), None);
}

/// A vertical CMap maps only the codes it changes and reads the rest
/// through the horizontal CMap it uses; it shares that CMap's codespace.
#[test]
fn test_vertical_cmap_over_its_horizontal_base() {
    let v = predefined_cmap("90ms-RKSJ-V").unwrap();
    let h = predefined_cmap("90ms-RKSJ-H").unwrap();
    assert_eq!(h.cid(0x8141), Some(634)); // 、
    assert_eq!(v.cid(0x8141), Some(7887)); // its vertical form
    assert_eq!(v.cid(0x889F), h.cid(0x889F));
    assert_eq!(v.codespaces, h.codespaces);
    assert!(v.has_mixed_codespaces());
}

#[test]
fn test_code_lengths_follow_the_codespace() {
    let gbk2k = predefined_cmap("GBK2K-H").unwrap();
    assert_eq!(gbk2k.code_len_at(&[0x41, 0x81]), 1);
    assert_eq!(gbk2k.code_len_at(&[0x81, 0x40]), 2);
    assert_eq!(gbk2k.code_len_at(&[0x81, 0x30, 0x81, 0x30]), 4);
    let ucs2 = predefined_cmap("UniJIS-UCS2-H").unwrap();
    assert!(ucs2.all_codes_two_byte);
}

#[test]
fn test_unmapped_code_has_no_cid_and_its_notdef() {
    assert_eq!(cid("90ms-RKSJ-H", 0x85A0), None);
    assert!(predefined_cmap("90ms-RKSJ-H").unwrap().is_predefined());
    // `<00>`–`<1F>` are notdef CID 231 in the horizontal CMap, which the
    // vertical one uses.
    let v = predefined_cmap("90ms-RKSJ-V").unwrap();
    assert_eq!(v.notdef_cid(0x05), Some(231));
    assert_eq!(v.notdef_cid(0x8140), None);
}
