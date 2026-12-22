//! A CID to Unicode table, decoded from its generated `.bin` file.
//!
//! The format is the one `scripts/gen_cid_unicode_tables.py` writes (see its
//! `encode`): LEB128 varints, the one-code-point entries and then the
//! sequences, each in ascending CID order. A table is decoded once, on first
//! use, into an array indexed by CID.

use super::CidUnicode;

/// Marks a CID with no one-code-point entry; no code point has this value.
const NONE: u32 = u32::MAX;

pub(super) struct Table {
    /// The code point of each CID up to the highest one-code-point CID.
    ones: Vec<u32>,
    /// `(CID, code points)` in ascending CID order.
    sequences: Vec<(u16, Box<[u32]>)>,
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    /// The generated file is built into the crate, so a malformed one is a
    /// build defect, not input.
    fn varint(&mut self) -> u32 {
        let mut value = 0u32;
        let mut shift = 0;
        loop {
            let byte = *self.data.get(self.at).expect("CID table: truncated");
            self.at += 1;
            value |= u32::from(byte & 0x7F) << shift;
            if byte & 0x80 == 0 {
                return value;
            }
            shift += 7;
        }
    }
}

impl Table {
    pub(super) fn decode(data: &[u8]) -> Table {
        let mut r = Reader { data, at: 0 };
        let count_ones = r.varint() as usize;
        let mut pairs = Vec::with_capacity(count_ones);
        let (mut cid, mut cp) = (0u32, 0i64);
        for _ in 0..count_ones {
            cid += r.varint();
            let zigzag = r.varint();
            cp += if zigzag & 1 == 0 {
                i64::from(zigzag >> 1)
            } else {
                -i64::from(zigzag >> 1) - 1
            };
            pairs.push((
                u16::try_from(cid).expect("CID table: CID out of range"),
                u32::try_from(cp).expect("CID table: code point out of range"),
            ));
        }
        let mut ones = vec![NONE; pairs.last().map_or(0, |&(c, _)| usize::from(c) + 1)];
        for (c, u) in pairs {
            ones[usize::from(c)] = u;
        }
        let count_sequences = r.varint() as usize;
        let mut sequences = Vec::with_capacity(count_sequences);
        let mut cid = 0u32;
        for _ in 0..count_sequences {
            cid += r.varint();
            let len = r.varint() as usize;
            let cps: Box<[u32]> = (0..len).map(|_| r.varint()).collect();
            sequences.push((u16::try_from(cid).expect("CID table: CID out of range"), cps));
        }
        assert_eq!(r.at, data.len(), "CID table: trailing bytes");
        Table { ones, sequences }
    }

    /// The Unicode value of `cid`, or `None` if the table does not map it.
    pub(super) fn lookup(&'static self, cid: u16) -> Option<CidUnicode> {
        if let Some(&u) = self.ones.get(usize::from(cid)) {
            if u != NONE {
                return Some(CidUnicode::One(u));
            }
        }
        let i = self
            .sequences
            .binary_search_by_key(&cid, |&(c, _)| c)
            .ok()?;
        Some(CidUnicode::Sequence(&self.sequences[i].1))
    }

    /// Every `(CID, code point)` pair of the one-code-point entries.
    pub(super) fn entries(&self) -> impl Iterator<Item = (u16, u32)> + '_ {
        self.ones
            .iter()
            .enumerate()
            .filter(|&(_, &u)| u != NONE)
            .map(|(c, &u)| (u16::try_from(c).expect("CID is a u16"), u))
    }

    /// The number of entries, one-code-point and sequence.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries().count() + self.sequences.len()
    }
}

#[cfg(test)]
#[path = "_tests/table__tests.rs"]
mod tests;
