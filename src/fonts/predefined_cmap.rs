//! The predefined CMaps of ISO 32000-1:2008 Table 118.
//!
//! §9.7.5.2: a Type 0 font's `/Encoding` may name one of these CMaps, which a
//! conforming reader supplies; §9.7.6.2 then maps each code of a show string
//! to a CID through it. The tables are Adobe's (adobe-type-tools
//! `cmap-resources`, BSD-3-Clause, see NOTICE), compiled by
//! `scripts/gen_predefined_cmaps.py` into `predefined_cmaps.bin.br` (the table,
//! Brotli-compressed to keep the published crate small), whose format that
//! script documents. A CMap built on another with `usecmap` (a
//! vertical CMap over its horizontal one, a variant over its base) keeps only
//! its own mappings and reads every other code through that base, as the
//! files do.

use super::cmap::CidCMap;
use std::sync::{Arc, OnceLock};

static COMPRESSED: &[u8] = include_bytes!("predefined_cmaps.bin.br");

/// The decompressed table, read once on first use. It is generated and built
/// into the crate, so one that does not decompress is a build defect, not input.
fn data() -> &'static [u8] {
    static DECOMPRESSED: OnceLock<Vec<u8>> = OnceLock::new();
    DECOMPRESSED.get_or_init(|| {
        crate::work::add(crate::work::Work::PredefinedCmapUnpacks, 1);
        let mut out = Vec::new();
        std::io::Read::read_to_end(&mut brotli::Decompressor::new(COMPRESSED, 4096), &mut out)
            .expect("predefined_cmaps.bin.br: not valid Brotli data");
        out
    })
}

/// The character collections Table 118's CMaps belong to, by the `ordering`
/// byte of the table.
const ORDERINGS: [&str; 4] = ["Japan1", "GB1", "CNS1", "Korea1"];

/// One CMap's directory entry.
struct Entry {
    name: &'static str,
    ordering: &'static str,
    supplement: u8,
    /// 0 horizontal, 1 vertical, as the CMap file declares it; its name says
    /// the same (`wmode_from_predefined_cmap_name`).
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "a test compares it with the names")
    )]
    wmode: u8,
    parent: Option<usize>,
    codespaces: Vec<(u8, u32, u32)>,
    /// `(lo, hi, cid)` notdef ranges (§9.7.6.3).
    notdef: Vec<(u32, u32, u16)>,
    runs: &'static [u8],
}

const RUN_LEN: usize = 8;

/// The parsed directory of `predefined_cmaps.bin.br`. The file is generated and
/// built into the crate, so a malformed one is a build defect, not input.
fn directory() -> &'static [Entry] {
    static DIR: OnceLock<Vec<Entry>> = OnceLock::new();
    DIR.get_or_init(|| {
        let mut r = Reader { at: 0 };
        assert_eq!(r.take(6), b"PCMAP\x01", "predefined_cmaps.bin.br: bad header");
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
        let body = &data()[r.at..];
        for (e, (offset, n)) in entries.iter_mut().zip(run_spans) {
            e.runs = &body[offset * RUN_LEN..(offset + n) * RUN_LEN];
        }
        assert_eq!(
            body.len(),
            entries.iter().map(|e| e.runs.len()).sum::<usize>(),
            "predefined_cmaps.bin.br: run section length"
        );
        entries
    })
}

struct Reader {
    at: usize,
}

impl Reader {
    fn take(&mut self, n: usize) -> &'static [u8] {
        let s = &data()[self.at..self.at + n];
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

/// Where the table holds CMap `name`. `Identity-H` and `Identity-V`, which most
/// composite fonts name, map a code to the CID of the same number and have no
/// table (§9.7.5.2), so they do not unpack the others.
fn index_of(name: &str) -> Option<usize> {
    if matches!(name, "Identity-H" | "Identity-V") {
        return None;
    }
    directory().iter().position(|e| e.name == name)
}

/// The character collection (`Japan1`, `GB1`, `CNS1`, `Korea1`) and
/// supplement of predefined CMap `name`.
pub(crate) fn collection_of(name: &str) -> Option<(&'static str, u8)> {
    let e = &directory()[index_of(name)?];
    Some((e.ordering, e.supplement))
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
#[path = "_tests/predefined_cmap__tests.rs"]
mod tests;
