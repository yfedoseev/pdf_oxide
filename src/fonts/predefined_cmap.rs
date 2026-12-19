//! The predefined CMaps of ISO 32000-1:2008 Table 118.
//!
//! §9.7.5.2: a Type 0 font's `/Encoding` may name one of these CMaps, which a
//! conforming reader supplies; §9.7.6.2 then maps each code of a show string
//! to a CID through it. The tables are Adobe's (adobe-type-tools
//! `cmap-resources`, BSD-3-Clause, see NOTICE), compiled by
//! `scripts/gen_predefined_cmaps.py` into `predefined_cmaps.bin`, whose
//! format that script documents. A CMap built on another with `usecmap` (a
//! vertical CMap over its horizontal one, a variant over its base) keeps only
//! its own mappings and reads every other code through that base, as the
//! files do.

use super::cmap::CidCMap;
use std::sync::{Arc, OnceLock};

static DATA: &[u8] = include_bytes!("predefined_cmaps.bin");

/// The character collections Table 118's CMaps belong to, by the `ordering`
/// byte of the table.
const ORDERINGS: [&str; 4] = ["Japan1", "GB1", "CNS1", "Korea1"];

/// One CMap's directory entry.
struct Entry {
    name: &'static str,
    ordering: &'static str,
    supplement: u8,
    wmode: u8,
    parent: Option<usize>,
    codespaces: Vec<(u8, u32, u32)>,
    /// `(lo, hi, cid)` notdef ranges (§9.7.6.3).
    notdef: Vec<(u32, u32, u16)>,
    runs: &'static [u8],
}

const RUN_LEN: usize = 8;

/// The parsed directory of `predefined_cmaps.bin`. The file is generated and
/// built into the crate, so a malformed one is a build defect, not input.
fn directory() -> &'static [Entry] {
    static DIR: OnceLock<Vec<Entry>> = OnceLock::new();
    DIR.get_or_init(|| {
        let mut r = Reader { at: 0 };
        assert_eq!(r.take(6), b"PCMAP\x01", "predefined_cmaps.bin: bad header");
        let count = usize::from(r.u16());
        let mut entries = Vec::with_capacity(count);
        let mut run_spans = Vec::with_capacity(count);
        for _ in 0..count {
            let len = usize::from(r.u8());
            let name = std::str::from_utf8(r.take(len)).expect("predefined CMap name");
            let ordering = ORDERINGS[usize::from(r.u8())];
            let supplement = r.u8();
            let wmode = r.u8();
            let parent = match r.u16() {
                0xFFFF => None,
                i => Some(usize::from(i)),
            };
            let codespaces = (0..r.u8()).map(|_| (r.u8(), r.u32(), r.u32())).collect();
            let notdef = (0..r.u16())
                .map(|_| {
                    let (_n_bytes, lo, last, cid) = (r.u8(), r.u32(), r.u8(), r.u16());
                    (lo, (lo & !0xFF) | u32::from(last), cid)
                })
                .collect();
            run_spans.push((r.u32() as usize, r.u32() as usize));
            entries.push(Entry {
                name,
                ordering,
                supplement,
                wmode,
                parent,
                codespaces,
                notdef,
                runs: &[],
            });
        }
        let body = &DATA[r.at..];
        for (e, (offset, n)) in entries.iter_mut().zip(run_spans) {
            e.runs = &body[offset * RUN_LEN..(offset + n) * RUN_LEN];
        }
        assert_eq!(
            body.len(),
            entries.iter().map(|e| e.runs.len()).sum::<usize>(),
            "predefined_cmaps.bin: run section length"
        );
        entries
    })
}

struct Reader {
    at: usize,
}

impl Reader {
    fn take(&mut self, n: usize) -> &'static [u8] {
        let s = &DATA[self.at..self.at + n];
        self.at += n;
        s
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
}

fn index_of(name: &str) -> Option<usize> {
    directory().iter().position(|e| e.name == name)
}

/// The character collection (`Japan1`, `GB1`, `CNS1`, `Korea1`) and
/// supplement of predefined CMap `name`.
pub(crate) fn collection_of(name: &str) -> Option<(&'static str, u8)> {
    let e = &directory()[index_of(name)?];
    Some((e.ordering, e.supplement))
}

/// The writing mode (0 horizontal, 1 vertical) of predefined CMap `name`.
pub(crate) fn wmode_of(name: &str) -> Option<u8> {
    Some(directory()[index_of(name)?].wmode)
}

/// Predefined CMap `name` as a [`CidCMap`], built once and shared.
pub(crate) fn predefined_cmap(name: &str) -> Option<Arc<CidCMap>> {
    let i = index_of(name)?;
    Some(build(i))
}

fn build(i: usize) -> Arc<CidCMap> {
    static BUILT: OnceLock<Vec<OnceLock<Arc<CidCMap>>>> = OnceLock::new();
    let built = BUILT.get_or_init(|| (0..directory().len()).map(|_| OnceLock::new()).collect());
    built[i]
        .get_or_init(|| {
            let e = &directory()[i];
            let ranges = e
                .runs
                .as_chunks::<RUN_LEN>()
                .0
                .iter()
                .map(|r| {
                    let lo = u32::from_le_bytes(r[0..4].try_into().unwrap());
                    let hi = (lo & !0xFF) | u32::from(r[4]);
                    (lo, hi, u16::from_le_bytes(r[6..8].try_into().unwrap()))
                })
                .collect();
            Arc::new(CidCMap::predefined(
                e.name,
                e.codespaces.clone(),
                ranges,
                e.notdef.clone(),
                e.parent.map(build),
            ))
        })
        .clone()
}

#[cfg(test)]
mod tests {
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
        assert_eq!(wmode_of("90ms-RKSJ-V"), Some(1));
        assert_eq!(wmode_of("90ms-RKSJ-H"), Some(0));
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
}
