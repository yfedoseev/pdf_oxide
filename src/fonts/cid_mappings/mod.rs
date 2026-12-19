//! CID to Unicode mappings for predefined Adobe character collections.
//!
//! ISO 32000-1:2008 §9.10.2 maps a CID of a registered Adobe character
//! collection to Unicode through the collection's `Adobe-<Ordering>-UCS2`
//! CMap. The tables here are generated from those CMaps, published by Adobe,
//! with `scripts/gen_cid_unicode_tables.py`; each table's header names the
//! files and versions it was built from.
//!
//! # Supported Character Collections
//!
//! - **Adobe-GB1**: Simplified Chinese
//! - **Adobe-Japan1**: Japanese
//! - **Adobe-CNS1**: Traditional Chinese
//! - **Adobe-Korea1**: Korean
//! - **Adobe-KR**: Korean, a collection of its own with other CID numbers
//!
//! A CID maps to one code point or, for a glyph variant registered with a
//! variation selector or a jamo cluster, to a sequence of code points.

mod adobe_arabic;
mod adobe_cns1;
mod adobe_gb1;
mod adobe_japan1;
mod adobe_korea1;
mod adobe_kr;

use crate::fonts::predefined_cidfont::CharacterCollection;

/// The Unicode value of a CID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CidUnicode {
    /// One code point.
    One(u32),
    /// A sequence of code points: a base character and a variation
    /// selector, or several jamo.
    Sequence(&'static [u32]),
}

impl CidUnicode {
    /// The first code point: the character itself, or the base character of
    /// a sequence.
    pub fn first(self) -> u32 {
        match self {
            CidUnicode::One(u) => u,
            CidUnicode::Sequence(s) => s[0],
        }
    }

    /// The value as text, or `None` if a code point is not a scalar value.
    pub fn to_text(self) -> Option<String> {
        match self {
            CidUnicode::One(u) => char::from_u32(u).map(String::from),
            CidUnicode::Sequence(s) => s.iter().map(|&u| char::from_u32(u)).collect(),
        }
    }
}

/// The Unicode value of `cid` in `collection`, or `None` for a CID the
/// collection's CMap does not map.
pub fn lookup(collection: CharacterCollection, cid: u16) -> Option<CidUnicode> {
    match collection {
        CharacterCollection::AdobeGB1 => adobe_gb1::lookup(cid),
        CharacterCollection::AdobeJapan1 => adobe_japan1::lookup(cid),
        CharacterCollection::AdobeCNS1 => adobe_cns1::lookup(cid),
        CharacterCollection::AdobeKorea1 => adobe_korea1::lookup(cid),
        CharacterCollection::AdobeKR => adobe_kr::lookup(cid),
    }
}

/// The highest CID `collection`'s table maps.
pub fn max_cid(collection: CharacterCollection) -> u16 {
    match collection {
        CharacterCollection::AdobeGB1 => adobe_gb1::MAX_GB1_CID,
        CharacterCollection::AdobeJapan1 => adobe_japan1::MAX_JAPAN1_CID,
        CharacterCollection::AdobeCNS1 => adobe_cns1::MAX_CNS1_CID,
        CharacterCollection::AdobeKorea1 => adobe_korea1::MAX_KOREA1_CID,
        CharacterCollection::AdobeKR => adobe_kr::MAX_KR_CID,
    }
}

/// Look up the Unicode code point for a CID in Adobe-GB1 (Simplified
/// Chinese): the first code point of its value.
#[inline]
pub fn lookup_adobe_gb1(cid: u16) -> Option<u32> {
    adobe_gb1::lookup(cid).map(CidUnicode::first)
}

/// Look up the Unicode code point for a CID in Adobe-Japan1 (Japanese): the
/// first code point of its value.
#[inline]
pub fn lookup_adobe_japan1(cid: u16) -> Option<u32> {
    adobe_japan1::lookup(cid).map(CidUnicode::first)
}

/// Look up the Unicode code point for a CID in Adobe-CNS1 (Traditional
/// Chinese): the first code point of its value.
#[inline]
pub fn lookup_adobe_cns1(cid: u16) -> Option<u32> {
    adobe_cns1::lookup(cid).map(CidUnicode::first)
}

/// Look up the Unicode code point for a CID in Adobe-Korea1 (Korean): the
/// first code point of its value.
#[inline]
pub fn lookup_adobe_korea1(cid: u16) -> Option<u32> {
    adobe_korea1::lookup(cid).map(CidUnicode::first)
}

/// Look up the Unicode code point for a CID in Adobe-KR (Korean): the first
/// code point of its value.
#[inline]
pub fn lookup_adobe_kr(cid: u16) -> Option<u32> {
    adobe_kr::lookup(cid).map(CidUnicode::first)
}

/// look up Unicode code point for a CID in
/// Adobe-Arabic-1 / Adobe-Persian-1 (used by Persian / Farsi /
/// Pashto / Urdu fonts that ship without ToUnicode CMaps).
///
/// Stub implementation: identity mapping for the Arabic block
/// (U+0600–U+06FF) and Arabic Presentation Forms (U+FB50–U+FDFF +
/// U+FE70–U+FEFF). The official Adobe-Arabic-1-UCS2 CMap is
/// follow-up work.
///
/// Returns the Unicode code point, or `None` if the CID isn't in
/// the supported range (caller falls back to the existing chain).
///
/// # Arguments
///
/// * `cid` - Character Identifier
#[inline]
pub fn lookup_adobe_arabic(cid: u16) -> Option<u32> {
    adobe_arabic::lookup(cid)
}

/// The CIDs of a collection whose Unicode value is `unicode`, in ascending
/// CID order — usually one, but a collection carries the proportional,
/// half-width and full-width forms of Latin letters and digits as distinct
/// CIDs with one code point.
///
/// The inverse of the CID→Unicode tables, built once per collection on first
/// use. It stands in for the predefined code→CID CMaps this crate does not
/// ship: a non-Identity CMap's code decodes to Unicode through its legacy
/// encoding, and this recovers the CIDs that `/W` is keyed by.
pub fn cids_for_unicode(collection: CharacterCollection, unicode: u32) -> &'static [u16] {
    use crate::fonts::predefined_cidfont::CharacterCollection as C;
    use std::collections::HashMap;
    use std::sync::OnceLock;
    type Inverse = HashMap<u32, Vec<u16>>;
    static GB1: OnceLock<Inverse> = OnceLock::new();
    static JAPAN1: OnceLock<Inverse> = OnceLock::new();
    static CNS1: OnceLock<Inverse> = OnceLock::new();
    static KOREA1: OnceLock<Inverse> = OnceLock::new();
    static KR: OnceLock<Inverse> = OnceLock::new();
    fn build(entries: impl Iterator<Item = (u16, u32)>) -> Inverse {
        let mut inv: Inverse = HashMap::new();
        for (cid, u) in entries {
            inv.entry(u).or_default().push(cid);
        }
        #[expect(clippy::iter_over_hash_type, reason = "each list is sorted on its own")]
        for cids in inv.values_mut() {
            cids.sort_unstable();
        }
        inv
    }
    let table = match collection {
        C::AdobeGB1 => GB1.get_or_init(|| build(adobe_gb1::entries())),
        C::AdobeJapan1 => JAPAN1.get_or_init(|| build(adobe_japan1::entries())),
        C::AdobeCNS1 => CNS1.get_or_init(|| build(adobe_cns1::entries())),
        C::AdobeKorea1 => KOREA1.get_or_init(|| build(adobe_korea1::entries())),
        C::AdobeKR => KR.get_or_init(|| build(adobe_kr::entries())),
    };
    table.get(&unicode).map(Vec::as_slice).unwrap_or(&[])
}

#[cfg(test)]
mod tests {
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
}
