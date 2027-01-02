//! What a glyph's outline costs to walk, found before it is walked.
//!
//! A CFF charstring calls subroutines and a TrueType composite names other
//! glyphs. The outline reader bounds how deep those go and not how many there
//! are, so a glyph whose every subroutine calls the next one eight times came
//! to 8^10 of them from about a kilobyte. The walk here takes the same steps,
//! draws nothing, and stops at [`MAX_OUTLINE_STEPS`].

use super::cff_encoding::push_operand;
use std::collections::BTreeSet;

/// The most operators, operands and points one glyph's outline may take. A
/// dense ideograph or a traced picture takes thousands.
const MAX_OUTLINE_STEPS: usize = 1_000_000;

/// The reader's own depth limits.
const MAX_SUBROUTINE_DEPTH: u8 = 10;
const MAX_COMPONENT_DEPTH: u8 = 32;

/// Whether glyph `gid` of the font program `face` can be outlined within
/// [`MAX_OUTLINE_STEPS`]; when not, that is reported and it is not to be drawn.
pub(crate) fn face_glyph_is_affordable(face: &ttf_parser::Face<'_>, gid: u16) -> bool {
    let raw = face.raw_face();
    let table = |tag: &[u8; 4]| raw.table(ttf_parser::Tag::from_bytes(tag));
    // The table the reader outlines the glyph from, of those it could parse.
    let parsed = face.tables();
    let within = if parsed.glyf.is_some() {
        let Some(font) = Glyf::of(face) else {
            return true;
        };
        let mut left = MAX_OUTLINE_STEPS;
        walk_component(&font, gid, 0, &mut left)
    } else if parsed.cff.is_some() {
        table(b"CFF ").is_none_or(|cff| charstring_is_affordable(cff, gid))
    } else if parsed.cff2.is_some() {
        table(b"CFF2").is_none_or(|cff2| cff2_charstring_is_affordable(cff2, gid))
    } else {
        true
    };
    within || report(gid)
}

/// [`face_glyph_is_affordable`] for a bare CFF program.
pub(crate) fn cff_glyph_is_affordable(cff: &[u8], gid: u16) -> bool {
    charstring_is_affordable(cff, gid) || report(gid)
}

fn report(gid: u16) -> bool {
    crate::extractors::warnings::report_content_skipped(format!(
        "the outline of glyph {gid} of an embedded font takes more than {MAX_OUTLINE_STEPS} \
         steps to draw; it is not drawn"
    ));
    false
}

fn be16(data: &[u8], at: usize) -> Option<u16> {
    let bytes = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    let b = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

struct Glyf<'a> {
    glyf: &'a [u8],
    loca: &'a [u8],
    long: bool,
}

impl<'a> Glyf<'a> {
    fn of(face: &ttf_parser::Face<'a>) -> Option<Self> {
        let raw = face.raw_face();
        let table = |tag: &[u8; 4]| raw.table(ttf_parser::Tag::from_bytes(tag));
        let format = face.tables().head.index_to_location_format;
        Some(Self {
            glyf: table(b"glyf")?,
            loca: table(b"loca")?,
            long: format == ttf_parser::head::IndexToLocationFormat::Long,
        })
    }

    fn glyph(&self, gid: u16) -> Option<&'a [u8]> {
        let at = |n: usize| -> Option<usize> {
            if self.long {
                be32(self.loca, n * 4).map(|v| v as usize)
            } else {
                be16(self.loca, n * 2).map(|v| usize::from(v) * 2)
            }
        };
        let n = usize::from(gid);
        self.glyf.get(at(n)?..at(n + 1)?)
    }
}

/// Take the steps of `gid` and its components from `left`; `false` once there
/// are none. A glyph that cannot be read ends its own walk, as in the reader.
fn walk_component(font: &Glyf<'_>, gid: u16, depth: u8, left: &mut usize) -> bool {
    if depth >= MAX_COMPONENT_DEPTH {
        return true;
    }
    let Some(data) = font.glyph(gid) else {
        return true;
    };
    let Some(contours) = be16(data, 0).map(|n| n as i16) else {
        return true;
    };
    if contours >= 0 {
        // The last contour's last point numbers the points (from 0).
        let points = (contours as usize)
            .checked_sub(1)
            .and_then(|last| be16(data, 10 + last * 2))
            .map_or(0, |n| usize::from(n) + 1);
        return spend(left, points + 1);
    }
    for component in (Components { data, at: Some(10) }) {
        if !spend(left, 1) || !walk_component(font, component.glyph, depth + 1, left) {
            return false;
        }
    }
    true
}

/// A glyph placed in a composite glyph.
struct Component {
    glyph: u16,
    /// Its horizontal offset, in font units; `None` where it is placed by
    /// matching points.
    x: Option<i32>,
}

/// The components of a composite glyph's description `data`, from the
/// component at `at`.
struct Components<'a> {
    data: &'a [u8],
    at: Option<usize>,
}

impl Iterator for Components<'_> {
    type Item = Component;

    fn next(&mut self) -> Option<Component> {
        const ARGS_ARE_WORDS: u16 = 0x0001;
        const ARGS_ARE_OFFSETS: u16 = 0x0002;
        const HAS_SCALE: u16 = 0x0008;
        const MORE_COMPONENTS: u16 = 0x0020;
        const HAS_XY_SCALE: u16 = 0x0040;
        const HAS_TWO_BY_TWO: u16 = 0x0080;
        let at = self.at.take()?;
        let flags = be16(self.data, at)?;
        let glyph = be16(self.data, at + 2)?;
        let words = flags & ARGS_ARE_WORDS != 0;
        let x = if words {
            be16(self.data, at + 4).map(|x| i32::from(x as i16))
        } else {
            self.data.get(at + 4).map(|&x| i32::from(x as i8))
        };
        let scale = if flags & HAS_SCALE != 0 {
            2
        } else if flags & HAS_XY_SCALE != 0 {
            4
        } else if flags & HAS_TWO_BY_TWO != 0 {
            8
        } else {
            0
        };
        if flags & MORE_COMPONENTS != 0 {
            self.at = Some(at + 4 + if words { 4 } else { 2 } + scale);
        }
        Some(Component {
            glyph,
            x: x.filter(|_| flags & ARGS_ARE_OFFSETS != 0),
        })
    }
}

/// What the TrueType program `face` states as the outline of glyph `gid`, empty for a glyph
/// that has none; `None` where that cannot be told.
pub(crate) fn stated_outline<'a>(face: &ttf_parser::Face<'a>, gid: u16) -> Option<&'a [u8]> {
    Glyf::of(face)?.glyph(gid)
}

/// The most glyphs a ligature is read from: `ffi` is three.
const MAX_LIGATURE_PARTS: usize = 8;

/// The glyphs a composite glyph `gid` of the TrueType program `face` sets side
/// by side, from left to right; `None` for a glyph that is not made so (a
/// simple one, or a letter with its accent over it).
pub(crate) fn glyphs_set_side_by_side(face: &ttf_parser::Face<'_>, gid: u16) -> Option<Vec<u16>> {
    let data = Glyf::of(face)?.glyph(gid)?;
    if be16(data, 0)? as i16 >= 0 {
        return None;
    }
    let mut parts = Vec::new();
    for component in (Components { data, at: Some(10) }) {
        if parts.len() == MAX_LIGATURE_PARTS {
            return None;
        }
        parts.push((component.x?, component.glyph));
    }
    parts.sort_by_key(|&(x, _)| x);
    let side_by_side = parts.len() > 1
        && parts.windows(2).all(|pair| {
            let advance = face.glyph_hor_advance(ttf_parser::GlyphId(pair[0].1));
            // A ligature may set its letters closer than their advances.
            advance.is_some_and(|w| pair[1].0 - pair[0].0 >= i32::from(w) / 2)
        });
    side_by_side.then(|| parts.into_iter().map(|(_, glyph)| glyph).collect())
}

fn spend(left: &mut usize, steps: usize) -> bool {
    match left.checked_sub(steps) {
        Some(rest) => {
            *left = rest;
            true
        },
        None => false,
    }
}

/// A CFF INDEX (Adobe TN #5176 §5).
#[derive(Clone, Copy, Default)]
struct Index<'a> {
    count: usize,
    size: usize,
    offsets: &'a [u8],
    data: &'a [u8],
}

impl<'a> Index<'a> {
    /// The index at the start of `data`, and its length.
    fn parse(data: &'a [u8]) -> Option<(Self, usize)> {
        Self::parse_counted(data, usize::from(be16(data, 0)?), 2)
    }

    /// [`Self::parse`] for CFF2, whose counts take four bytes.
    fn parse_wide(data: &'a [u8]) -> Option<(Self, usize)> {
        Self::parse_counted(data, usize::try_from(be32(data, 0)?).ok()?, 4)
    }

    /// The index of `count` entries whose count took `head` bytes.
    fn parse_counted(data: &'a [u8], count: usize, head: usize) -> Option<(Self, usize)> {
        if count == 0 {
            return Some((Self::default(), head));
        }
        let size = usize::from(*data.get(head)?);
        if !(1..=4).contains(&size) {
            return None;
        }
        let start = count
            .checked_add(1)?
            .checked_mul(size)?
            .checked_add(head + 1)?;
        let mut index = Self {
            count,
            size,
            offsets: data.get(head + 1..start)?,
            data: data.get(start..)?,
        };
        let length = index.offset(count)?;
        index.data = index.data.get(..length)?;
        Some((index, start + length))
    }

    fn offset(&self, n: usize) -> Option<usize> {
        let at = n * self.size;
        let value = self
            .offsets
            .get(at..at + self.size)?
            .iter()
            .fold(0usize, |v, &b| v << 8 | usize::from(b));
        value.checked_sub(1)
    }

    fn get(&self, n: usize) -> Option<&'a [u8]> {
        (n < self.count)
            .then(|| self.data.get(self.offset(n)?..self.offset(n + 1)?))
            .flatten()
    }

    fn subroutine(&self, number: f32) -> Option<&'a [u8]> {
        let bias = match self.count {
            0..=1239 => 107,
            1240..=33899 => 1131,
            _ => 32768,
        };
        usize::try_from((number as i32).saturating_add(bias))
            .ok()
            .and_then(|n| self.get(n))
    }
}

/// The operands of operator `wanted` in a DICT (TN #5176 §4).
fn dict_operands(data: &[u8], wanted: u16) -> Option<Vec<i64>> {
    let mut operands = Vec::new();
    let mut at = 0;
    while let Some(&b) = data.get(at) {
        at += 1;
        match b {
            0..=21 => {
                let mut operator = u16::from(b);
                if b == 12 {
                    operator = 1200 + u16::from(*data.get(at)?);
                    at += 1;
                }
                if operator == wanted {
                    return Some(operands);
                }
                operands.clear();
            },
            28 => {
                push_operand(&mut operands, i64::from(be16(data, at)? as i16))?;
                at += 2;
            },
            29 => {
                push_operand(&mut operands, i64::from(be32(data, at)? as i32))?;
                at += 4;
            },
            30 => {
                // A real number: nibbles to the first 0xf. None is an offset.
                while let Some(&nibbles) = data.get(at) {
                    at += 1;
                    if nibbles & 0x0f == 0x0f || nibbles >> 4 == 0x0f {
                        break;
                    }
                }
                push_operand(&mut operands, 0)?;
            },
            32..=246 => push_operand(&mut operands, i64::from(b) - 139)?,
            247..=250 => {
                push_operand(
                    &mut operands,
                    (i64::from(b) - 247) * 256 + i64::from(*data.get(at)?) + 108,
                )?;
                at += 1;
            },
            251..=254 => {
                push_operand(
                    &mut operands,
                    -(i64::from(b) - 251) * 256 - i64::from(*data.get(at)?) - 108,
                )?;
                at += 1;
            },
            _ => {},
        }
    }
    None
}

struct Cff<'a> {
    /// The charset, or `None` for the predefined ones, whose glyphs are
    /// numbered as their strings are.
    charset: Option<&'a [u8]>,
    global: Index<'a>,
    local: Option<Index<'a>>,
    charstrings: Index<'a>,
    /// In CFF2, how many regions each of the variation store's lists has: a
    /// `blend` takes a delta for each.
    regions: Option<Vec<usize>>,
}

/// What a CFF program has for all its glyphs.
struct CffFont<'a> {
    data: &'a [u8],
    top: &'a [u8],
    charset: Option<&'a [u8]>,
    global: Index<'a>,
    charstrings: Index<'a>,
    /// A CID-keyed font's Font DICTs, and its FDSelect.
    fonts: Option<(Index<'a>, &'a [u8])>,
}

impl<'a> CffFont<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        let mut at = usize::from(*data.get(2)?);
        let (_, length) = Index::parse(data.get(at..)?)?;
        at += length;
        let (top_dicts, length) = Index::parse(data.get(at..)?)?;
        at += length;
        let (_, length) = Index::parse(data.get(at..)?)?;
        at += length;
        let (global, _) = Index::parse(data.get(at..)?)?;
        let top = top_dicts.get(0)?;
        let from = |operator: u16| -> Option<&'a [u8]> {
            let offset = *dict_operands(top, operator)?.last()?;
            data.get(usize::try_from(offset).ok()?..)
        };
        // One without its Font DICTs or its FDSelect has no subroutines.
        let fonts = dict_operands(top, 1236).map(|_| {
            from(1236)
                .and_then(Index::parse)
                .map(|(fonts, _)| fonts)
                .zip(from(1237))
                .unwrap_or_default()
        });
        let charset = dict_operands(top, 15)
            .and_then(|operands| usize::try_from(*operands.last()?).ok())
            .filter(|&offset| offset > 2)
            .and_then(|offset| data.get(offset..));
        Some(Self {
            data,
            top,
            charset,
            global,
            charstrings: Index::parse(from(17)?)?.0,
            fonts,
        })
    }

    /// The local subroutines that `holder`, a Top or Font DICT, leads to.
    fn subroutines_of(&self, holder: &[u8]) -> Option<Index<'a>> {
        let private = dict_operands(holder, 18)?;
        let [length, start] = private[..] else {
            return None;
        };
        let start = usize::try_from(start).ok()?;
        let end = start.checked_add(usize::try_from(length).ok()?)?;
        let subroutines = *dict_operands(self.data.get(start..end)?, 19)?.last()?;
        let at = start.checked_add(usize::try_from(subroutines).ok()?)?;
        Index::parse(self.data.get(at..)?).map(|(index, _)| index)
    }

    /// A glyph's program with the local subroutines `local`.
    fn with(&self, local: Option<Index<'a>>) -> Cff<'a> {
        Cff {
            charset: self.charset,
            global: self.global,
            local,
            charstrings: self.charstrings,
            regions: None,
        }
    }
}

impl<'a> Cff<'a> {
    fn parse(data: &'a [u8], gid: u16) -> Option<Self> {
        let font = CffFont::parse(data)?;
        // A CID-keyed font's subroutines are its glyph's Font DICT's.
        let holder = match font.fonts {
            Some((fonts, select)) => fd_index(select, gid).and_then(|fd| fonts.get(fd)),
            None => Some(font.top),
        };
        Some(font.with(holder.and_then(|holder| font.subroutines_of(holder))))
    }

    /// A `CFF2` table (OpenType).
    fn parse_cff2(data: &'a [u8]) -> Option<Self> {
        let top_at = usize::from(*data.get(2)?).max(5);
        let top_end = top_at + usize::from(be16(data, 3)?);
        let top = data.get(top_at..top_end)?;
        let (global, _) = Index::parse_wide(data.get(top_end..)?)?;
        let index_at = |offset: i64| -> Option<Index<'a>> {
            Index::parse_wide(data.get(usize::try_from(offset).ok()?..)?).map(|(index, _)| index)
        };
        let charstrings = index_at(*dict_operands(top, 17)?.last()?)?;
        // The reader takes the first subroutines any Font DICT has for all.
        let fonts = dict_operands(top, 1236).and_then(|o| index_at(*o.last()?));
        let local = fonts.and_then(|fonts| {
            (0..fonts.count).find_map(|n| {
                let private = dict_operands(fonts.get(n)?, 18)?;
                let [length, start] = private[..] else {
                    return None;
                };
                let at = usize::try_from(start).ok()?;
                let end = at.checked_add(usize::try_from(length).ok()?)?;
                let subroutines = *dict_operands(data.get(at..end)?, 19)?.last()?;
                index_at(start.checked_add(subroutines)?)
            })
        });
        let regions = dict_operands(top, 24)
            .and_then(|o| {
                // Its length, then an item variation store.
                let at = usize::try_from(*o.last()?).ok()?.checked_add(2)?;
                let store = data.get(at..)?;
                (0..usize::from(be16(store, 6)?))
                    .map(|n| {
                        let list = usize::try_from(be32(store, 8 + n * 4)?).ok()?;
                        be16(store, list.checked_add(4)?).map(usize::from)
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            charset: None,
            global,
            local,
            charstrings,
            regions: Some(regions),
        })
    }

    /// The glyph the charset gives string `sid` (TN #5176 §13).
    fn glyph_of(&self, sid: u16) -> Option<usize> {
        let Some(charset) = self.charset else {
            return Some(sid.into());
        };
        let format = *charset.first()?;
        if format == 0 {
            return (1..self.charstrings.count)
                .find(|&gid| be16(charset, gid * 2 - 1) == Some(sid));
        }
        let (mut at, mut gid) = (1, 1);
        while gid < self.charstrings.count {
            let first = be16(charset, at)?;
            let more = if format == 1 {
                u16::from(*charset.get(at + 2)?)
            } else {
                be16(charset, at + 2)?
            };
            if let Some(n) = sid.checked_sub(first).filter(|&n| n <= more) {
                return Some(gid + usize::from(n));
            }
            gid += usize::from(more) + 1;
            at += if format == 1 { 3 } else { 4 };
        }
        None
    }
}

/// The Font DICT that `select`, an FDSelect, gives glyph `gid` (TN #5176 §19).
fn fd_index(select: &[u8], gid: u16) -> Option<usize> {
    match *select.first()? {
        0 => select.get(1 + usize::from(gid)).map(|&fd| fd.into()),
        3 => fd_ranges(select)
            .take_while(|&(first, _)| first <= gid)
            .last()
            .map(|(_, fd)| fd),
        _ => None,
    }
}

/// The first glyph and the Font DICT of each range of an FDSelect of format 3.
fn fd_ranges(select: &[u8]) -> impl Iterator<Item = (u16, usize)> + '_ {
    let count = be16(select, 1).unwrap_or(0);
    (0..usize::from(count)).map_while(|n| {
        let at = 3 + n * 3;
        Some((be16(select, at)?, usize::from(*select.get(at + 2)?)))
    })
}

/// [`fd_index`] of each of `count` glyphs.
fn fd_indices(select: &[u8], count: u16) -> Vec<Option<usize>> {
    if select.first() != Some(&3) {
        return (0..count).map(|gid| fd_index(select, gid)).collect();
    }
    let mut found = Vec::with_capacity(count.into());
    let mut current = None;
    for (first, fd) in fd_ranges(select) {
        // A range that starts before the one ahead of it follows it all the same.
        let first = usize::from(first.min(count));
        if first > found.len() {
            found.resize(first, current);
        }
        current = Some(fd);
    }
    found.resize(count.into(), current);
    found
}

/// `true` for a program or glyph that cannot be read: the reader refuses it.
fn charstring_is_affordable(data: &[u8], gid: u16) -> bool {
    Cff::parse(data, gid).is_none_or(|cff| glyph_is_affordable(&cff, gid))
}

/// [`charstring_is_affordable`] for a `CFF2` table.
fn cff2_charstring_is_affordable(data: &[u8], gid: u16) -> bool {
    Cff::parse_cff2(data).is_none_or(|cff| glyph_is_affordable(&cff, gid))
}

fn glyph_is_affordable(cff: &Cff<'_>, gid: u16) -> bool {
    let Some(charstring) = cff.charstrings.get(gid.into()) else {
        return true;
    };
    let mut walk = Charstring {
        cff,
        regions: cff.regions.as_ref().and_then(|r| r.first().copied()),
        stack: Vec::with_capacity(48),
        stems: 0,
        left: MAX_OUTLINE_STEPS,
        dot_sections: BTreeSet::new(),
    };
    !matches!(walk.run(charstring, 0), End::Spent)
}

enum End {
    /// Over the budget.
    Spent,
    /// `return`, or the end of the bytes.
    Returned,
    /// `endchar`, or something the reader stops at.
    Stopped,
}

/// One Type 2 charstring being walked (Adobe TN #5177; OpenType's CFF2 drops
/// `endchar` and `return` and adds `vsindex` and `blend`).
struct Charstring<'a, 'c> {
    cff: &'c Cff<'a>,
    /// In CFF2, the deltas a `blend` takes for each value.
    regions: Option<usize>,
    stack: Vec<f32>,
    stems: usize,
    left: usize,
    /// The addresses of the `dotsection` operators met.
    dot_sections: BTreeSet<usize>,
}

impl Charstring<'_, '_> {
    fn run(&mut self, code: &[u8], depth: u8) -> End {
        let mut at = 0;
        while let Some(&b) = code.get(at) {
            at += 1;
            if !spend(&mut self.left, 1) {
                return End::Spent;
            }
            let number = match b {
                1 | 3 | 18 | 23 => {
                    self.stems += self.stack.len() / 2;
                    self.stack.clear();
                    continue;
                },
                19 | 20 => {
                    self.stems += self.stack.len() / 2;
                    self.stack.clear();
                    at += self.stems.div_ceil(8);
                    continue;
                },
                10 | 29 => {
                    let subroutines = if b == 10 {
                        self.cff.local
                    } else {
                        Some(self.cff.global)
                    };
                    let called = self
                        .stack
                        .pop()
                        .and_then(|number| subroutines?.subroutine(number));
                    let Some(called) = called.filter(|_| depth < MAX_SUBROUTINE_DEPTH) else {
                        return End::Stopped;
                    };
                    match self.run(called, depth + 1) {
                        End::Returned => continue,
                        ended => return ended,
                    }
                },
                11 | 14 if self.cff.regions.is_some() => return End::Stopped,
                15 if self.cff.regions.is_some() => {
                    let list = self.stack.pop().unwrap_or(-1.0);
                    self.stack.clear();
                    self.regions = self
                        .cff
                        .regions
                        .as_ref()
                        .filter(|_| list >= 0.0)
                        .and_then(|r| r.get(list as usize).copied());
                    if self.regions.is_none() {
                        return End::Stopped;
                    }
                    continue;
                },
                16 if self.cff.regions.is_some() => {
                    // Each of `n` values and its deltas become one value,
                    // which no subroutine is numbered by.
                    let values = self.stack.pop().unwrap_or(0.0).max(0.0) as usize;
                    let taken = values.saturating_mul(self.regions.unwrap_or(0) + 1);
                    let Some(rest) = self.stack.len().checked_sub(taken) else {
                        return End::Stopped;
                    };
                    if !spend(&mut self.left, taken) {
                        return End::Spent;
                    }
                    self.stack.truncate(rest + values);
                    continue;
                },
                11 => return End::Returned,
                14 if self.stack.len() >= 4 => return self.run_accented(depth),
                14 => return End::Stopped,
                12 => {
                    if code.get(at) == Some(&0) && self.stack.is_empty() {
                        self.dot_sections.insert(code.as_ptr() as usize + at - 1);
                    }
                    at += 1;
                    self.stack.clear();
                    continue;
                },
                0 | 2 | 9 | 13 | 15..=17 => return End::Stopped,
                4..=8 | 21 | 22 | 24..=27 | 30 | 31 => {
                    self.stack.clear();
                    continue;
                },
                28 => {
                    let Some(value) = be16(code, at) else {
                        return End::Stopped;
                    };
                    at += 2;
                    f32::from(value as i16)
                },
                32..=246 => f32::from(b) - 139.0,
                247..=254 => {
                    let Some(&low) = code.get(at) else {
                        return End::Stopped;
                    };
                    at += 1;
                    if b < 251 {
                        (f32::from(b) - 247.0) * 256.0 + f32::from(low) + 108.0
                    } else {
                        -(f32::from(b) - 251.0) * 256.0 - f32::from(low) - 108.0
                    }
                },
                255 => {
                    let Some(value) = be32(code, at) else {
                        return End::Stopped;
                    };
                    at += 4;
                    value as i32 as f32 / 65536.0
                },
            };
            let most = if self.cff.regions.is_some() { 513 } else { 48 };
            if self.stack.len() == most {
                return End::Stopped;
            }
            self.stack.push(number);
        }
        End::Returned
    }

    /// `endchar` with four operands, `adx ady bchar achar` (TN #5177 appendix
    /// C), draws the two glyphs those codes name in the standard encoding.
    fn run_accented(&mut self, depth: u8) -> End {
        let parts = [self.stack.pop(), self.stack.pop()];
        self.stack.clear();
        if depth >= MAX_SUBROUTINE_DEPTH {
            return End::Stopped;
        }
        for code in parts.into_iter().flatten() {
            let part = standard_encoding_sid(code)
                .and_then(|sid| self.cff.glyph_of(sid))
                .and_then(|gid| self.cff.charstrings.get(gid));
            if let Some(part) = part {
                if matches!(self.run(part, depth + 1), End::Spent) {
                    return End::Spent;
                }
            }
        }
        End::Stopped
    }
}

/// `program`, a bare CFF or an OpenType font of one, with every `dotsection`
/// operator of its glyphs made two empty `hstem`s; `None` when it has none.
///
/// Adobe TN #5177 (appendix A) keeps `dotsection` for fonts converted from
/// Type 1 and says to treat it as no operation. The outline reader refuses it,
/// and with it the glyph: the dotted letters of such a font were not drawn. An
/// `hstem` with no operands does nothing either, and takes the same bytes.
pub(crate) fn without_dot_sections(program: &[u8]) -> Option<Vec<u8>> {
    const DOT_SECTION: [u8; 2] = [12, 0];
    const EMPTY_STEMS: [u8; 2] = [1, 1];
    /// Steps for all glyphs together; past them the rest stay as they are.
    const MAX_STEPS: usize = 10 * MAX_OUTLINE_STEPS;

    let cff_data = if program.starts_with(b"OTTO") {
        ttf_parser::RawFace::parse(program, 0)
            .ok()?
            .table(ttf_parser::Tag::from_bytes(b"CFF "))?
    } else {
        program
    };
    if cff_data.first() != Some(&1) {
        return None;
    }
    memchr::memmem::find(cff_data, &DOT_SECTION)?;
    let font = CffFont::parse(cff_data)?;
    let count = u16::try_from(font.charstrings.count).unwrap_or(u16::MAX);
    // The subroutines of each Font DICT, or the font's own.
    let (font_dicts, locals): (Vec<_>, Vec<_>) = match font.fonts {
        Some((fonts, select)) => (
            fd_indices(select, count),
            (0..=usize::from(u8::MAX))
                .map(|fd| fonts.get(fd).and_then(|dict| font.subroutines_of(dict)))
                .collect(),
        ),
        None => (vec![Some(0); count.into()], vec![font.subroutines_of(font.top)]),
    };
    let mut left = MAX_STEPS;
    let mut found = BTreeSet::new();
    for (gid, fd) in (0..count).zip(font_dicts) {
        let cff = font.with(fd.and_then(|fd| *locals.get(fd)?));
        let Some(code) = cff.charstrings.get(gid.into()) else {
            continue;
        };
        let mut walk = Charstring {
            cff: &cff,
            regions: None,
            stack: Vec::with_capacity(48),
            stems: 0,
            left: left.min(MAX_OUTLINE_STEPS),
            dot_sections: BTreeSet::new(),
        };
        let given = walk.left;
        walk.run(code, 0);
        left -= given - walk.left;
        found.append(&mut walk.dot_sections);
        if left == 0 {
            log::warn!(
                "a font's glyphs take too many steps to look for `dotsection`; those from \
                 {gid} on that have it are not drawn"
            );
            break;
        }
    }
    if found.is_empty() {
        return None;
    }
    let mut patched = program.to_vec();
    for address in &found {
        let at = address - program.as_ptr() as usize;
        patched[at..at + 2].copy_from_slice(&EMPTY_STEMS);
    }
    Some(patched)
}

/// The string number of `code` in the standard encoding (TN #5176 appendix B).
fn standard_encoding_sid(code: f32) -> Option<u16> {
    let code = u16::from(byte(code)?);
    [
        (32, 126, 1),
        (161, 175, 96),
        (177, 180, 111),
        (182, 189, 115),
        (191, 191, 123),
        (193, 200, 124),
        (202, 203, 132),
        (205, 208, 134),
        (225, 225, 138),
        (227, 227, 139),
        (232, 235, 140),
        (241, 241, 144),
        (245, 245, 145),
        (248, 251, 146),
    ]
    .into_iter()
    .find(|&(first, last, _)| (first..=last).contains(&code))
    .map(|(first, _, sid)| sid + code - first)
}

fn byte(code: f32) -> Option<u8> {
    (0.0..=255.0).contains(&code).then_some(code as u8)
}

#[cfg(test)]
#[path = "_tests/outline_cost__tests.rs"]
mod tests;
