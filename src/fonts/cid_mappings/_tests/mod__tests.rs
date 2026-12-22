use super::*;

#[test]
fn test_inverse_lists_every_cid_of_a_shared_code_point() {
    use crate::fonts::predefined_cidfont::CharacterCollection;
    // '1' is the proportional CID 18 and the half-width CID 830 in
    // Adobe-GB1 (half-width '!' is CID 814).
    let ones = cids_for_unicode(CharacterCollection::AdobeGB1, '1' as u32);
    assert!(ones.contains(&18) && ones.contains(&830), "{ones:?}");
    assert!(ones.windows(2).all(|w| w[0] < w[1]));
    // 正 has one CID.
    let zheng = cids_for_unicode(CharacterCollection::AdobeGB1, 0x6B63);
    assert_eq!(zheng.len(), 1, "{zheng:?}");
    assert_eq!(lookup_adobe_gb1(zheng[0]), Some(0x6B63));
    assert!(cids_for_unicode(CharacterCollection::AdobeJapan1, 0x1F600).is_empty());
}

/// Every CID each Adobe CMap maps is in the table: the counts are those of
/// `Adobe-<Ordering>-UCS2`, plus the Adobe-GB1-6 CIDs (288) and the one
/// Adobe-Korea1 CID (8637) that only the `Uni*-UTF32-H` CMaps map.
#[test]
fn test_tables_hold_every_cid_of_the_adobe_cmaps() {
    assert_eq!(adobe_japan1::len(), 23060);
    assert_eq!(adobe_gb1::len(), 30284 + 288);
    assert_eq!(adobe_cns1::len(), 19179);
    assert_eq!(adobe_korea1::len(), 18076 + 1);
    assert_eq!(adobe_kr::len(), 22897);
    assert_eq!(max_cid(CharacterCollection::AdobeJapan1), 23059);
    assert_eq!(max_cid(CharacterCollection::AdobeGB1), 30571);
    assert_eq!(max_cid(CharacterCollection::AdobeCNS1), 19178);
    assert_eq!(max_cid(CharacterCollection::AdobeKorea1), 18351);
    assert_eq!(max_cid(CharacterCollection::AdobeKR), 22896);
}

/// Sample values, as the Adobe CMaps give them.
#[test]
fn test_values_follow_the_adobe_cmaps() {
    use CharacterCollection::*;
    let one = |c, cid| lookup(c, cid);
    assert_eq!(one(AdobeJapan1, 93), Some(CidUnicode::One(0xA6))); // brokenbar
    assert_eq!(one(AdobeJapan1, 115), Some(CidUnicode::One(0x2020))); // dagger
    assert_eq!(one(AdobeJapan1, 231), Some(CidUnicode::One(0x2002)));
    assert_eq!(one(AdobeJapan1, 23059), Some(CidUnicode::One(0x32FF)));
    assert_eq!(one(AdobeGB1, 99), Some(CidUnicode::One(0xB7)));
    assert_eq!(one(AdobeGB1, 22048), Some(CidUnicode::One(0x20087)));
    assert_eq!(one(AdobeGB1, 30571), Some(CidUnicode::One(0x2CE93)));
    assert_eq!(one(AdobeCNS1, 548), Some(CidUnicode::One(0x590A)));
    assert_eq!(one(AdobeCNS1, 19178), Some(CidUnicode::One(0x9C47)));
    assert_eq!(one(AdobeKorea1, 176), Some(CidUnicode::One(0x226A)));
    assert_eq!(one(AdobeKorea1, 8637), Some(CidUnicode::One(0x2756)));
    assert_eq!(one(AdobeKR, 221), Some(CidUnicode::One(0xAC00)));
    assert_eq!(one(AdobeKR, 22896), Some(CidUnicode::One(0x30FC)));
}

/// A CID registered with a variation selector, or as a jamo cluster, maps
/// to the whole sequence; its first code point is the base character.
#[test]
fn test_sequence_values_keep_every_code_point() {
    use CharacterCollection::*;
    let v = lookup(AdobeJapan1, 1133).unwrap();
    assert_eq!(v, CidUnicode::Sequence(&[0x9022, 0xE0100]));
    assert_eq!(v.first(), 0x9022);
    assert_eq!(v.to_text().as_deref(), Some("\u{9022}\u{E0100}"));
    assert_eq!(lookup(AdobeKR, 12239), Some(CidUnicode::Sequence(&[0x1100, 0x119E, 0x11A8])));
    assert_eq!(lookup(AdobeGB1, 22031), Some(CidUnicode::Sequence(&[0x90CE, 0xFE00])));
}

/// A CID the collection does not have maps to nothing: it is not read as
/// a code point.
#[test]
fn test_cid_past_the_collection_maps_to_nothing() {
    use CharacterCollection::*;
    assert_eq!(lookup(AdobeJapan1, 23060), None);
    assert_eq!(lookup_adobe_japan1(0x5A14), None);
    assert_eq!(lookup(AdobeCNS1, 19179), None);
    assert_eq!(lookup(AdobeKR, 22897), None);
    assert_eq!(lookup_adobe_gb1(0x9000), None);
}

#[test]
fn test_adobe_gb1_ascii_from_cid() {
    // CID 34 maps to 'A' (U+0041), CID 91 maps to 'z' (U+007A)
    // Note: CIDs are indices in the character collection, not Unicode values
    assert_eq!(lookup_adobe_gb1(34), Some(0x41)); // CID 34 -> A
    assert_eq!(lookup_adobe_gb1(91), Some(0x7A)); // CID 91 -> z
}

#[test]
fn test_adobe_japan1_ascii_from_cid() {
    // CID 34 maps to 'A' (U+0041)
    assert_eq!(lookup_adobe_japan1(34), Some(0x41)); // CID 34 -> A
    assert_eq!(lookup_adobe_japan1(91), Some(0x7A)); // CID 91 -> z
}

#[test]
fn test_adobe_japan1_hiragana() {
    // Test Hiragana from CID
    assert_eq!(lookup_adobe_japan1(843), Some(0x3042)); // CID 843 -> あ
}

#[test]
fn test_adobe_cns1_ascii_from_cid() {
    // CID 34 maps to 'A' (U+0041)
    assert_eq!(lookup_adobe_cns1(34), Some(0x41)); // CID 34 -> A
}

#[test]
fn test_adobe_korea1_ascii_from_cid() {
    // CID 34 maps to 'A' (U+0041)
    assert_eq!(lookup_adobe_korea1(34), Some(0x41)); // CID 34 -> A
}

#[test]
fn test_adobe_korea1_hangul() {
    // Test Hangul syllable from CID (from Adobe cid2code.txt)
    assert_eq!(lookup_adobe_korea1(1086), Some(0xAC00)); // CID 1086 -> 가
}
