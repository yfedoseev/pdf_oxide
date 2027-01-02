//! Content-stream text-redaction engine (T4 + the text path of
//! T11 — guarantees G1 "no recoverable text" and G2 "no width/shift
//! side channel").
//!
//! [`super::text_prune`] holds the *pure segmentation* logic over an
//! abstract [`super::text_prune::Glyph`]. This module is the piece that
//! reconstructs those glyphs from a real operator stream: it walks the
//! operators with the shared [`GraphicsStateStack`] (DRY — same CTM
//! machinery as the extractor), maintains the text state, computes each
//! glyph's page-space box via the ISO 32000-1:2008 §9.4.4 text-rendering
//! matrix, prunes the run, and re-emits survivors with a fresh **absolute**
//! `Tm` and no inter-glyph offsets. What follows removed text on its line is
//! moved back to the region (`line_shift`), since its place would
//! otherwise give the width of what was removed.
//!
//! Coordinate-space correctness is the worst failure mode for redaction
//! (feature plan §9 risk 1: a mis-composed matrix silently *under*-redacts
//! a glyph that visually sits in the region). Mitigations encoded here:
//! the §9.4.4 matrix `T_fs·T_h / T_fs / T_rise → T_m → CTM` is built
//! exactly per spec; the glyph box uses a conservative ascent/descent
//! envelope; any font whose encoding this module cannot resolve to
//! single-byte codes is treated as **one opaque mark spanning its whole
//! advance** — over-redaction, never under. Pure: a [`FontMetrics`]
//! trait abstracts width/encoding so the security-critical logic is
//! exhaustively unit-testable without a real document.

use super::known_place::{is_close, surroundings, Known, KnownMatrix, Wholes};
use super::line_shift::{LineShift, Standing};
use super::painted_path::Pen;
use super::region::RegionSet;
use super::text_prune::{Pruning, TextPruneResult};
use crate::content::graphics_state::{GraphicsStateStack, Matrix};
use crate::content::operators::{Operator, TextElement};
use crate::geometry::Rect;
use crate::object::Object;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

/// Where a named XObject paints, as far as redaction needs to know.
#[derive(Debug, Clone, PartialEq)]
pub enum XObjectPlacement {
    /// An image: it fills the unit square under the CTM (§8.9.4).
    Image,
    /// A form: it paints inside its `/BBox`, mapped by its `/Matrix` and then
    /// the CTM (§8.10.1).
    Form {
        /// The form's `/BBox`, `[llx, lly, urx, ury]` in form space.
        bbox: [f32; 4],
        /// The form's `/Matrix`, form space to user space.
        matrix: [f32; 6],
    },
    /// The name resolves to nothing the page's resources describe.
    Unknown,
}

/// The vertical extent, as fractions of the em above and below the baseline,
/// every glyph is given at least: one em up and 0.3 em down, generous for
/// any Latin face. A font's own metrics may widen it, never narrow it.
pub(crate) const GLYPH_ENVELOPE: (f32, f32) = (1.0, -0.30);

/// The widest declared extent taken from a font, in ems above and below the
/// baseline; a larger declared value is implausible and the envelope is
/// kept instead.
pub(crate) const MAX_DECLARED_EXTENT: (f32, f32) = (2.0, 1.0);

/// The parameters of a stroke that a graphics state dictionary sets; `None`
/// leaves one as it was.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct PenChange {
    /// `/LW`, the line width in user space units.
    pub width: Option<f32>,
    /// Whether `/LJ` asks for mitered joins.
    pub is_mitered: Option<bool>,
    /// `/ML`, the miter limit.
    pub miter_limit: Option<f32>,
    /// Whether `/D` gives a dash array with gaps.
    pub is_dashed: Option<bool>,
}

/// Glyph metrics + encoding for the fonts referenced by a content stream.
///
/// Implemented by the engine over the real `FontInfo` (T11/T12); a stub
/// implementation drives the unit tests. All widths are in **glyph-space
/// units** (thousandths of a text-space unit), the PDF `/Widths`
/// convention (ISO 32000-1 §9.2.4).
pub trait FontMetrics {
    /// Advance width of `code` in the current font, in /1000 units.
    fn width(&self, font: &str, code: u32) -> f32;

    /// What the XObject resource `name` is. The default knows of none, so a
    /// `Do` while regions exist is refused: taking a form for an image would
    /// judge it by the unit square under the CTM rather than by its `/BBox`
    /// (§8.10.1) and keep what it paints inside a region.
    /// [`crate::redaction::FontInfoMetrics`] resolves the page's resources.
    fn xobject(&self, _name: &str) -> XObjectPlacement {
        XObjectPlacement::Unknown
    }

    /// Whether marked content tagged `/OC` with property-list name `name`
    /// is hidden in the document's default optional-content configuration
    /// (§8.11.4.3). The default knows of no hidden content.
    fn property_is_hidden(&self, _name: &str) -> bool {
        false
    }

    /// Whether the XObject resource `name` carries an `/OC` entry that is
    /// hidden in the default configuration (§8.11.3.3).
    fn xobject_is_hidden(&self, _name: &str) -> bool {
        false
    }

    /// Whether the `/Shading` resource `name` is a smooth blend between
    /// colours: an axial or radial shading (types 2, 3; §8.7.4.5.3-4) whose
    /// functions hold no sampled data. Such a shading carries nothing of what
    /// lies under it. Function-based and mesh shadings, and any sampled
    /// function, can draw arbitrary pictures. The default knows of none.
    fn shading_is_smooth(&self, _name: &str) -> bool {
        false
    }

    /// Whether the `/Pattern` resource `name` is a shading pattern (type 2)
    /// over a smooth shading. A tiling pattern's cell is content of its own
    /// (§8.7.3). The default knows of none.
    fn pattern_is_smooth(&self, _name: &str) -> bool {
        false
    }

    /// What the `/ExtGState` resource `name` does to the soft mask
    /// (§11.6.5.2): `Some(true)` sets one, `Some(false)` clears it (`/None`),
    /// `None` leaves it as it was. The default knows of none.
    fn ext_gstate_soft_mask(&self, _name: &str) -> Option<bool> {
        None
    }

    /// What the `/ExtGState` resource `name` sets of the pen (`/LW`, `/LJ`,
    /// `/ML` and `/D`, Table 58). The default knows of none.
    fn ext_gstate_pen(&self, _name: &str) -> PenChange {
        PenChange::default()
    }

    /// Whether the `/ExtGState` resource `name` selects a font (`/Font`,
    /// Table 58). The default knows of none.
    fn ext_gstate_sets_font(&self, _name: &str) -> bool {
        false
    }

    /// Split a show string into `(code, source_bytes)` pairs in order.
    ///
    /// Simple fonts map one byte to one code; the default does exactly
    /// that. Composite (Type0/CID) fonts override this; a font whose
    /// encoding is unknown should return a **single** pair spanning the
    /// whole string so the caller treats it as one opaque mark
    /// (conservative — never under-redact).
    fn decode(&self, _font: &str, s: &[u8]) -> Vec<(u32, Vec<u8>)> {
        s.iter().map(|&b| (b as u32, vec![b])).collect()
    }

    /// `true` if this is the single-byte code 32 — only then does `Tw`
    /// apply (ISO 32000-1:2008 §9.3.3).
    ///
    /// `byte_width` is how many bytes of the show string this code consumed,
    /// and it is a parameter rather than something an implementor may derive
    /// because the rule has two halves and the second is not a property of
    /// the font. A byte of value 32 *inside* a multi-byte code is not a word
    /// space, and a font whose codespace mixes one- and two-byte ranges has
    /// both kinds at once — so no test on the font's name or its dominant
    /// byte mode can answer this, and one that tries will be wrong in both
    /// directions.
    fn is_word_space(&self, _font: &str, code: u32, byte_width: usize) -> bool {
        byte_width == 1 && code == 32
    }

    /// Whether `code` shows a blank: in a font that numbers its glyphs anew, 32 may be
    /// a letter, which word spacing widens all the same (§9.3.3), and another code a space.
    fn is_blank(&self, font: &str, code: u32, byte_width: usize) -> bool {
        self.is_word_space(font, code, byte_width)
    }

    /// Conservative glyph ascent/descent as fractions of the em
    /// (text-space units). Default envelopes the standard Latin range
    /// generously so a tall/low glyph never escapes the box.
    fn ascent_descent(&self, _font: &str) -> (f32, f32) {
        GLYPH_ENVELOPE
    }

    /// The vertical extent of the ink of `code`'s glyph, `(lowest, highest)`
    /// in ems above the baseline (negative below it), when the font's
    /// program or its standard 14 metrics give it. `None` keeps the glyph's
    /// whole envelope ([`Self::ascent_descent`]), which is the default.
    fn ink_extent(&self, _font: &str, _code: u32) -> Option<(f32, f32)> {
        None
    }

    /// The box, `[x0, y0, x1, y1]` in ems from the glyph's origin, that the
    /// glyph of `code` may draw anywhere in, whatever its width: a Type 3
    /// font's glyphs are drawings of any size (§9.6.5). The default knows of
    /// none.
    fn drawn_box(&self, _font: &str, _code: u32) -> Option<[f32; 4]> {
        None
    }

    /// Whether per-glyph boxes for `font` can be reconstructed reliably
    /// (single-byte simple fonts). Composite/Type0/CID or unknown fonts
    /// return `false`: the engine then **refuses** the redaction rather
    /// than risk a silent under-redaction from a mis-decoded multi-byte
    /// string (feature plan §9 risk 6 — fail closed, never under-redact).
    /// Default `true` (the stub/simple case).
    fn is_simple(&self, _font: &str) -> bool {
        true
    }

    /// Whether the engine can prune individual glyphs for `font` reliably
    /// enough to redact it. A superset of [`Self::is_simple`]: a real
    /// implementation may also support a multi-byte encoding whose
    /// code→glyph→box mapping it can reconstruct deterministically (e.g.
    /// Identity-H, whose 2-byte codes equal their CIDs, ISO 32000-1
    /// §9.7.5.2). Anything this returns `false` for is **refused** (fail
    /// closed). Default delegates to `is_simple` so existing single-byte
    /// behaviour is unchanged.
    fn can_prune(&self, font: &str) -> bool {
        self.is_simple(font)
    }

    /// Whether one show string is well-formed for `font` under the
    /// encoding the engine claims to support. For a fixed-width multi-byte
    /// encoding (Identity-H: 2 bytes per code) a string whose length is not
    /// a whole number of codes is malformed; pruning it could misalign code
    /// boundaries and silently under-redact, so the engine **refuses**.
    /// Default `true` (single-byte fonts have no alignment constraint).
    fn redaction_safe_show(&self, _font: &str, _bytes: &[u8]) -> bool {
        true
    }
}

/// One font's removed glyph codes, for `font_scrub` (G2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RemovedGlyphs {
    /// `(font_resource_name_hash, code)` pairs removed, first-seen order.
    pub codes: Vec<(u32, u32)>,
}

/// Result of redacting a content stream's text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextEngineResult {
    /// The rewritten operator sequence (text in regions removed).
    pub operators: Vec<Operator>,
    /// Total glyphs physically removed.
    pub glyphs_removed: usize,
    /// Show-string payload bytes physically removed (sum over redacted
    /// glyphs of their encoded source-byte length) — the meaningful
    /// "data removed" metric (re-serialization float-formatting makes a
    /// raw stream-length diff useless).
    pub bytes_removed: u64,
    /// Distinct `(font_hash, code)` removed, for font scrubbing.
    pub removed_codes: Vec<(u32, u32)>,
    /// Set when a text show used a font whose per-glyph boxes cannot be
    /// reconstructed reliably (composite/Type0/unknown) *and* regions
    /// exist. The caller must treat this as a hard refusal — emitting the
    /// original stream would risk a silent under-redaction
    /// (feature plan §9 risk 6, fail closed).
    pub unsupported_font: bool,
    /// `/MCID`s of the marked-content sequences that lost glyphs; their
    /// structure elements carry replacement text to scrub too (§14.7.4).
    pub touched_mcids: Vec<i64>,
    /// Set when the stream nests graphics-state saves past the bound
    /// ([`crate::content::graphics_state::MAX_SAVE_DEPTH`]) and regions
    /// exist: the glyph positions computed after it may differ from a
    /// reader's, so the caller refuses rather than risk missing text.
    pub state_overflowed: bool,
    /// Names of `/Properties` resources opening a sequence that lost glyphs;
    /// the caller scrubs the named property lists (§14.6.2).
    pub touched_property_names: Vec<String>,
}

/// Stable non-cryptographic hash of a font resource name → the `u32`
/// "resource id" the pruner records (font names are short; FNV-1a is
/// ample and deterministic across runs/platforms).
fn font_id(name: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in name.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Build the ISO 32000-1 §9.4.4 text-rendering matrix
/// `[[Tfs·Th,0],[0,Tfs],[0,Trise]] × Tm × CTM` (row-vector convention,
/// matching `Matrix::multiply`).
fn text_rendering_matrix(tfs: f32, th: f32, trise: f32, tm: &Matrix, ctm: &Matrix) -> Matrix {
    let params = Matrix {
        a: tfs * th,
        b: 0.0,
        c: 0.0,
        d: tfs,
        e: 0.0,
        f: trise,
    };
    params.multiply(tm).multiply(ctm)
}

/// Page-space box of a glyph occupying text-space `x ∈ [0, w0]`,
/// `y ∈ [descent, ascent]` under `trm` (envelope of the 4 transformed
/// corners — a conservative superset under rotation/shear).
///
/// A corner that is not a finite number (a matrix or size that overflows)
/// makes the whole box not finite, which the pruning takes as touching every
/// region: a glyph whose place cannot be computed is removed.
fn glyph_box(x0: f32, x1: f32, ascent: f32, descent: f32, trm: &Matrix) -> Rect {
    let corners = [
        trm.transform_point(x0, descent),
        trm.transform_point(x1, descent),
        trm.transform_point(x1, ascent),
        trm.transform_point(x0, ascent),
    ];
    if corners
        .iter()
        .any(|p| !(p.x.is_finite() && p.y.is_finite()))
    {
        return Rect::new(f32::NAN, f32::NAN, f32::NAN, f32::NAN);
    }
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for p in corners {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }
    Rect::from_points(x0, y0, x1, y1)
}

/// Whether text render mode `mode` paints a glyph by filling its outline
/// alone (§9.3.6, Table 106: modes 0 and 4), so that the outline bounds
/// what it paints. A stroked mode (1, 2, 5, 6) inks past the outline by half
/// the line width, and the invisible and clip-only modes (3, 7) paint
/// nothing though the text is there to extract.
fn ink_is_the_outline(mode: u8) -> bool {
    matches!(mode, 0 | 4)
}

/// Whether text render mode `mode` strokes a glyph's outline (Table 106).
fn is_stroked(mode: u8) -> bool {
    matches!(mode, 1 | 2 | 5 | 6)
}

/// The longest font name whose glyphs are measured: each look at a font reads its
/// whole name, and no name is to be longer than 127 bytes (Annex C).
const MAX_FONT_NAME_BYTES: usize = 4096;

/// How many bytes of a show string are decoded at a time: a whole number of codes
/// of one or two bytes.
const SHOW_BYTES_AT_A_TIME: usize = 4096;

/// What the engine needs to know of a glyph.
#[derive(Clone, Copy)]
struct Measure {
    /// In text space units of the font size.
    width: f32,
    ink: Option<(f32, f32)>,
    drawn: Option<[f32; 4]>,
    is_word_space: bool,
    is_blank: bool,
}

/// A font the content selects, and what was read of it: each glyph is measured
/// once, however often it is shown.
struct SelectedFont {
    name: String,
    id: u32,
    ascent_descent: (f32, f32),
    measures: std::cell::RefCell<HashMap<(u32, usize), Measure>>,
}

impl SelectedFont {
    fn named(name: String, fonts: &dyn FontMetrics) -> Rc<Self> {
        Rc::new(Self {
            id: font_id(&name),
            ascent_descent: fonts.ascent_descent(&name),
            name,
            measures: std::cell::RefCell::default(),
        })
    }

    fn measure(&self, code: u32, byte_width: usize, fonts: &dyn FontMetrics) -> Measure {
        let mut measures = self.measures.borrow_mut();
        *measures
            .entry((code, byte_width))
            .or_insert_with(|| Measure {
                width: fonts.width(&self.name, code) / 1000.0,
                ink: fonts
                    .ink_extent(&self.name, code)
                    .filter(|&(low, high)| low.is_finite() && high.is_finite() && low <= high),
                drawn: fonts.drawn_box(&self.name, code),
                is_word_space: fonts.is_word_space(&self.name, code, byte_width),
                is_blank: fonts.is_blank(&self.name, code, byte_width),
            })
    }
}

/// Minimal text state tracked between text-showing operators.
#[derive(Clone)]
struct TextState {
    tm: Matrix,
    tlm: Matrix,
    /// `tm` and `tlm` as the content gives them.
    known_tm: KnownMatrix,
    known_tlm: KnownMatrix,
    wholes: Wholes,
    tc: f32,
    tw: f32,
    th: f32,
    tfs: f32,
    trise: f32,
    leading: f32,
    font: Rc<SelectedFont>,
    /// `Tr` (§9.3.6).
    render_mode: u8,
    /// What strokes the outlines in render modes 1, 2, 5 and 6.
    pen: Pen,
    /// Whether `tm` is known. It is not after hidden text of a font whose
    /// widths are not known, until an operator sets it anew.
    is_placed: bool,
}

impl TextState {
    /// The state a page begins with, in which no font is selected.
    fn initial(fonts: &dyn FontMetrics, wholes: Wholes) -> Self {
        Self {
            tm: Matrix::identity(),
            tlm: Matrix::identity(),
            known_tm: KnownMatrix::identity(),
            known_tlm: KnownMatrix::identity(),
            wholes,
            tc: 0.0,
            tw: 0.0,
            th: 1.0,
            tfs: 0.0,
            trise: 0.0,
            leading: 0.0,
            font: SelectedFont::named(String::new(), fonts),
            render_mode: 0,
            pen: Pen::default(),
            is_placed: true,
        }
    }

    /// Text and its line stand at `at` (`Tm`, `BT`).
    fn place(&mut self, at: Matrix) {
        (self.tm, self.tlm) = (at, at);
        let known = KnownMatrix::given(&at, self.wholes);
        (self.known_tm, self.known_tlm) = (known, known);
        self.is_placed = true;
    }

    /// The next line begins `x` and `y` from the start of this one (`Td`).
    fn move_line(&mut self, x: f32, y: f32) {
        self.tlm = Matrix::translation(x, y).multiply(&self.tlm);
        self.tm = self.tlm;
        self.known_tlm =
            KnownMatrix::of_move(Known::given(x, self.wholes), Known::given(y, self.wholes))
                .multiply(&self.known_tlm);
        self.known_tm = self.known_tlm;
        self.is_placed = true;
    }

    /// Past a glyph of the width `width`, by which the spacing `word` is added:
    /// tx = ((w0 - 0) Tfs + Tc + Tw?) Th.
    fn advance(&mut self, width: f32, word: f32) {
        self.tm = along((width * self.tfs + self.tc + word) * self.th, &self.tm);
        let [width, size, space, word, scale] =
            [width, self.tfs, self.tc, word, self.th].map(Known::read);
        self.go_along(width.times(size).plus(space).plus(word).times(scale));
    }

    /// Per §9.4.4 a positive number in a `TJ` moves left by n/1000·Tfs·Th.
    fn adjust(&mut self, by: f32) {
        self.tm = along((-by / 1000.0) * self.tfs * self.th, &self.tm);
        let [by, part, size, scale] = [-by, 0.001, self.tfs, self.th].map(Known::read);
        self.go_along(by.times(part).times(size).times(scale));
    }

    fn go_along(&mut self, by: Known) {
        self.known_tm = KnownMatrix::of_move(by, Known::default()).multiply(&self.known_tm);
    }

    /// How far a glyph shown here may be from where it is looked for.
    fn stray(&self, measure: &Measure, ctm: &Matrix, known_ctm: &KnownMatrix) -> f64 {
        let found = text_rendering_matrix(self.tfs, self.th, self.trise, &self.tm, ctm);
        // One that says no more is a few ems large at most.
        const GLYPH_REACH_EM: f32 = 4.0;
        let reach = measure
            .drawn
            .iter()
            .flatten()
            .fold(measure.width.abs().max(GLYPH_REACH_EM), |most, side| most.max(side.abs()));
        KnownMatrix::of_text(self.tfs, self.th, self.trise)
            .multiply(&self.known_tm)
            .multiply(known_ctm)
            .strays_from(&found, reach)
    }
}

/// What one show operator shows, against the regions.
struct Shown<'a> {
    pruned: Pruning<'a>,
    /// How far back the glyphs kept were moved, in text space: one distance as
    /// long as `is_moved_together`.
    shift: Option<f32>,
    is_moved_together: bool,
}

/// The move by `tx` along a line of text, before `tm`.
fn along(tx: f32, tm: &Matrix) -> Matrix {
    Matrix::translation(tx, 0.0).multiply(tm)
}

/// [`along`], with the place given to a thousandth of a point and no closer: the
/// digits beyond would differ with what the text was moved by.
fn moved_along(tx: f32, tm: &Matrix, ctm: &Matrix) -> Matrix {
    let at = along(tx, tm);
    if tx == 0.0 {
        at
    } else {
        settled(at, ctm)
    }
}

/// The matrix `at`, placed to a thousandth of a unit of what `ctm` maps it to.
pub(super) fn settled(mut at: Matrix, ctm: &Matrix) -> Matrix {
    let scale = f64::from(ctm.writing_axis_scale());
    let places = 10f64.powf((1000.0 * scale).log10().ceil());
    if places.is_finite() && places > 0.0 {
        let settle = |n: f32| ((f64::from(n) * places).round() / places) as f32;
        (at.e, at.f) = (settle(at.e), settle(at.f));
    }
    at
}

/// The most runs that the text left of a stream may fall into. Each takes two operators, a
/// stream has a million at most for a reader of it, and a file can have a byte for a run.
const MAX_RUNS_LEFT: usize = 500_000;

/// The page and its regions, as the text of a stream is held against them.
struct TextWalk<'a> {
    fonts: &'a dyn FontMetrics,
    regions: &'a RegionSet,
    /// Whether one of them is a line of text.
    has_lines: bool,
    min_padding: f32,
    /// The line the last glyph stood on.
    line: LineShift,
    /// Whether the content has placed the text anew since.
    is_placed_anew: bool,
    /// The current transformation matrix as the content gives it.
    known_ctm: KnownMatrix,
    /// Whether text that is left may stand in a region all the same.
    is_far_off: bool,
}

impl TextWalk<'_> {
    /// Reconstruct glyph boxes for one show string and prune it against the page
    /// regions, advancing `ts.tm` per glyph (ISO 32000-1 §9.4.4). Hidden text is
    /// only passed over: all of it goes, whatever the regions.
    fn show_string(
        &mut self,
        bytes: &[u8],
        ts: &mut TextState,
        ctm: &Matrix,
        is_hidden: bool,
        shown: &mut Shown,
    ) {
        let font = Rc::clone(&ts.font);
        let (ascent, descent) = font.ascent_descent;
        shown.pruned.begin_string();
        for part in bytes.chunks(SHOW_BYTES_AT_A_TIME) {
            for (code, src) in self.fonts.decode(&font.name, part) {
                let measure = font.measure(code, src.len(), self.fonts);
                if !is_hidden {
                    // Vertically the box is where the glyph is inked when the font
                    // program, or a standard 14 font's metrics, say so, and the
                    // whole envelope otherwise. Text that is stroked, invisible or
                    // only clips is not bounded by its outline's ink, so it keeps
                    // the envelope.
                    let ink = measure.ink.filter(|_| ink_is_the_outline(ts.render_mode));
                    let (top, bottom) = ink.map_or((ascent, descent), |(low, high)| (high, low));
                    let bbox = place_of(&measure, (bottom, top), ts, ctm);
                    let is_blank = measure.is_blank && measure.ink.is_none();
                    let on_its_line = self
                        .has_lines
                        .then(|| lower_part_of(&measure, (bottom, top), ts, ctm));
                    let is_removed = shown.pruned.reaches(&bbox, on_its_line.as_ref());
                    if !is_removed {
                        let stray = ts.stray(&measure, ctm, &self.known_ctm);
                        self.is_far_off |= !is_close(stray)
                            && surroundings(&bbox, stray).is_none_or(|around| {
                                self.regions.any_intersects(&around, self.min_padding)
                            });
                    }
                    self.judge(&src, code, (bbox, is_blank, is_removed), ts, ctm, shown);
                    if shown.pruned.is_cut() {
                        return;
                    }
                }
                ts.advance(measure.width, if measure.is_word_space { ts.tw } else { 0.0 });
                if !is_hidden {
                    self.line.went_to(ts.tm.multiply(ctm));
                }
            }
        }
    }

    /// Keeps the glyph of `code`, at the place it goes to, or removes it: a glyph that
    /// takes up a box, is a space without ink or not, and goes or not.
    fn judge(
        &mut self,
        src: &[u8],
        code: u32,
        (bbox, is_blank, is_removed): (Rect, bool, bool),
        ts: &TextState,
        ctm: &Matrix,
        shown: &mut Shown,
    ) {
        let standing = Standing {
            at: ts.tm.multiply(ctm),
            size: ts.tfs * ts.th,
            bbox,
            is_blank,
        };
        let back = self.line.place(
            &standing,
            is_removed,
            std::mem::take(&mut self.is_placed_anew),
            self.regions,
            self.min_padding,
        );
        if is_removed {
            shown.pruned.remove((ts.font.id, code));
            return;
        }
        let scale = standing.at.writing_axis_scale();
        let shift = if back == 0.0 {
            0.0
        } else {
            -back * standing.size.signum() / scale
        };
        if shown.shift.is_some_and(|before| before != shift) {
            shown.is_moved_together = false;
            shown.pruned.begin_string();
        }
        shown.shift = Some(shift);
        shown.pruned.keep(src, &moved_along(shift, &ts.tm, ctm));
    }
}

/// [`place_of`], up to half the size of the font above the baseline: what is higher may
/// stand in the line above, where lines are set close.
fn lower_part_of(
    measure: &Measure,
    (bottom, top): (f32, f32),
    ts: &TextState,
    ctm: &Matrix,
) -> Rect {
    const ON_ITS_LINE: f32 = 0.5;
    let drawn = measure
        .drawn
        .map(|[x0, y0, x1, y1]| [x0, y0.min(ON_ITS_LINE), x1, y1.min(ON_ITS_LINE)]);
    place_of(&Measure { drawn, ..*measure }, (bottom, top.min(ON_ITS_LINE)), ts, ctm)
}

/// The page-space box of a glyph shown at `ts`, whose ink is `(lowest, highest)` above the
/// baseline. The box holds the baseline too: a glyph with its ink all below it, as an
/// underscore, or high above it goes with the text it is a letter of.
fn place_of(measure: &Measure, (bottom, top): (f32, f32), ts: &TextState, ctm: &Matrix) -> Rect {
    /// What of the line above its baseline is the glyph's in any case, in ems.
    const ON_THE_LINE: f32 = 0.05;
    let (bottom, top) = (bottom.min(0.0), top.max(ON_THE_LINE));
    let trm = text_rendering_matrix(ts.tfs, ts.th, ts.trise, &ts.tm, ctm);
    let mut bbox = glyph_box(0.0, measure.width, top, bottom, &trm);
    if let Some([x0, y0, x1, y1]) = measure.drawn {
        // Beyond what a number holds, its place is not known, which the
        // union of the two would not say.
        let drawn = glyph_box(x0, x1, y1, y0, &trm);
        bbox = if drawn.x.is_nan() {
            drawn
        } else {
            bbox.union(&drawn)
        };
    }
    let stroke = if is_stroked(ts.render_mode) {
        ts.pen.reach_around_text(ctm)
    } else {
        0.0
    };
    // A glyph without an advance, as a mark over the letter before or after it, stands
    // where two letters meet: it goes with either.
    let mark = if measure.width == 0.0 { 0.05 } else { 0.0 };
    let reach = stroke + mark;
    if reach != 0.0 {
        bbox = Rect::new(
            bbox.x - reach,
            bbox.y - reach,
            bbox.width + 2.0 * reach,
            bbox.height + 2.0 * reach,
        );
    }
    bbox
}

/// Emit the pruned survivors of one show as `BT`-context operators: each
/// run gets an absolute `Tm` then a single `Tj` of its surviving bytes
/// (no `TJ` deltas — kills the width/shift side channel, G2).
fn emit_runs(out: &mut Vec<Operator>, res: &TextPruneResult) {
    for run in &res.runs {
        let [a, b, c, d, e, f] = run.anchor;
        out.push(Operator::Tm { a, b, c, d, e, f });
        out.push(Operator::Tj {
            text: run.bytes.clone(),
        });
    }
}

/// The `Tm` that sets `m`.
fn text_matrix(m: &Matrix) -> Operator {
    Operator::Tm {
        a: m.a,
        b: m.b,
        c: m.c,
        d: m.d,
        e: m.e,
        f: m.f,
    }
}

/// Emit `op`, a move to the next text line, which `ts` has made: as it is
/// while a reader of `out` is on the same line, and otherwise by the place it
/// comes to.
fn next_line(
    out: &mut Vec<Operator>,
    op: &Operator,
    ts: &TextState,
    line_moved: &mut bool,
    text_moved: &mut bool,
) {
    if *line_moved {
        // `TD` sets the leading as well (Table 108).
        if matches!(op, Operator::TD { .. }) {
            out.push(Operator::TL {
                leading: ts.leading,
            });
        }
        out.push(text_matrix(&ts.tlm));
    } else {
        out.push(op.clone());
    }
    (*line_moved, *text_moved) = (false, false);
}

/// Redact text in `ops` that intersects `regions` (page space).
///
/// Non-text operators pass through unchanged; the graphics-state CTM and
/// the text state are tracked so every glyph's box is computed in page
/// space exactly per ISO 32000-1 §9.4.4. Each text show is replaced by
/// the absolute-re-anchored survivors (or nothing when fully redacted —
/// no compensating offset). `q`/`Q`/`cm` are never dropped.
pub fn redact_text_stream(
    ops: &[Operator],
    regions: &RegionSet,
    min_padding: f32,
    fonts: &dyn FontMetrics,
) -> TextEngineResult {
    redact_visible_text(ops, (&[], Wholes::Written), regions, min_padding, fonts).text
}

/// The text of a stream without that of its hidden layers.
pub(crate) struct VisibleTextResult {
    pub text: TextEngineResult,
    /// Text is shown where hidden text of a font whose widths are not known
    /// ends. The caller refuses, as it cannot be told whether to remove it.
    pub lost_the_place: bool,
    /// Text that is left was moved so far that it may stand in a region all the same. The
    /// caller refuses.
    pub is_far_off: bool,
    /// The text left falls into more than [`MAX_RUNS_LEFT`] runs, and is not
    /// whole. The caller refuses.
    pub falls_apart: bool,
    /// Some text stands elsewhere than in the source ([`LineShift`]).
    pub is_moved: bool,
    /// The names of the fonts that removed text was in.
    pub fonts_cut: BTreeSet<String>,
}

/// As [`redact_text_stream`], with the shows at `hidden` (indices in `ops`, in
/// order) removed wherever they are. They are text of a hidden layer, which
/// moves the text position all the same (§8.11.3.2), and are not counted. `wholes` tells of
/// the numbers in `ops`.
pub(crate) fn redact_visible_text(
    ops: &[Operator],
    (hidden, wholes): (&[usize], Wholes),
    regions: &RegionSet,
    min_padding: f32,
    fonts: &dyn FontMetrics,
) -> VisibleTextResult {
    let mut lost_the_place = false;
    let mut falls_apart = false;
    let mut runs_left = MAX_RUNS_LEFT;
    let mut is_moved = false;
    let mut fonts_cut = BTreeSet::new();
    let mut removed_codes: HashSet<(u32, u32)> = HashSet::new();
    let mut stack = GraphicsStateStack::new();
    let mut ts = TextState::initial(fonts, wholes);
    let mut selected: HashMap<String, Rc<SelectedFont>> = HashMap::new();
    let mut walk = TextWalk {
        fonts,
        regions,
        has_lines: regions.has_lines(),
        min_padding,
        line: LineShift::default(),
        is_placed_anew: true,
        known_ctm: KnownMatrix::identity(),
        is_far_off: false,
    };
    let mut out: Vec<Operator> = Vec::with_capacity(ops.len());
    let mut result = TextEngineResult::default();
    // Indices in `out` of the marked-content sequences open at each point,
    // and the ones a removed glyph was drawn inside.
    let mut open_marks: Vec<usize> = Vec::new();
    let mut touched_marks: BTreeSet<usize> = BTreeSet::new();
    // The text state is part of the graphics state (§8.4.1, Table 52), saved
    // by `q` and restored by `Q`: the font and its size, the spacings, the
    // scale, the leading, the rise and the render mode. The text matrices are
    // no part of it (§9.4.1), and `q` and `Q` shall not stand in a text object;
    // where text is shown outside one all the same, `Q` brings its place back
    // too, as it does where the text is extracted and drawn. With each state
    // stands where a reader of `out` is then (`line_moved`, `text_moved`).
    let mut saved_text_states: Vec<(TextState, bool, bool)> = Vec::new();
    let mut saved_known_ctms: Vec<KnownMatrix> = Vec::new();

    // Where a reader of `out` is: `emit_runs` places each run with a `Tm`, which
    // moves the text line too (§9.4.2). After it, what is placed by the line
    // (`Td`, `T*`) or by the end of the text before (a show) is placed anew.
    let mut line_moved = false;
    let mut text_moved = false;

    for (index, op) in ops.iter().enumerate() {
        let removed_before = result.glyphs_removed;
        walk.is_placed_anew |= places_text(op);
        if matches!(op, Operator::ClipNonZero | Operator::ClipEvenOdd) {
            // What stands in a clip of its own stays in it: moved back, it could lose
            // its first letters, and the clip would tell its place all the same.
            walk.line = LineShift::default();
        }
        match op {
            Operator::SaveState | Operator::RestoreState | Operator::Cm { .. } => {
                match op {
                    Operator::SaveState => {
                        saved_text_states.push((ts.clone(), line_moved, text_moved));
                        saved_known_ctms.push(walk.known_ctm);
                    },
                    Operator::RestoreState => {
                        if let Some(saved) = saved_known_ctms.pop() {
                            walk.known_ctm = saved;
                        }
                        if let Some((saved, line, text)) = saved_text_states.pop() {
                            // A reader that keeps the place across `Q` would
                            // show the text elsewhere: it is placed anew.
                            let place_changed = !ts.is_placed
                                || ts.tm != saved.tm
                                || ts.tlm != saved.tlm
                                || (line_moved, text_moved) != (line, text);
                            ts = saved;
                            (line_moved, text_moved) =
                                (line || place_changed, text || place_changed);
                        }
                    },
                    Operator::Cm { a, b, c, d, e, f } => {
                        let [a, b, c, d, e, f] = [*a, *b, *c, *d, *e, *f];
                        walk.known_ctm = KnownMatrix::given(&Matrix { a, b, c, d, e, f }, wholes)
                            .multiply(&walk.known_ctm);
                    },
                    _ => {},
                }
                super::classify::apply_ctm(&mut stack, op);
                out.push(op.clone());
            },
            // A graphics state dictionary's `/Font` (Table 58) selects a font
            // by object, not by a name of the page's `/Font` resources, so its
            // glyphs cannot be measured: text shown in it is refused while a
            // region is to be redacted, never kept unseen.
            Operator::SetExtGState { dict_name } => {
                if fonts.ext_gstate_sets_font(dict_name) {
                    let name = format!("\0gs {dict_name}");
                    ts.font = Rc::clone(
                        selected
                            .entry(name.clone())
                            .or_insert_with(|| SelectedFont::named(name, fonts)),
                    );
                }
                ts.pen.change(fonts.ext_gstate_pen(dict_name));
                out.push(op.clone());
            },
            Operator::SetLineWidth { width } => {
                ts.pen.width = *width;
                out.push(op.clone());
            },
            Operator::Tr { render } => {
                ts.render_mode = *render;
                out.push(op.clone());
            },
            Operator::BeginText => {
                ts.place(Matrix::identity());
                (line_moved, text_moved) = (false, false);
                out.push(op.clone());
            },
            Operator::EndText => out.push(op.clone()),
            Operator::Tf { font, size } => {
                if ts.font.name != *font {
                    ts.font = Rc::clone(
                        selected
                            .entry(font.clone())
                            .or_insert_with(|| SelectedFont::named(font.clone(), fonts)),
                    );
                }
                ts.tfs = *size;
                out.push(op.clone());
            },
            Operator::Tc { char_space } => {
                ts.tc = *char_space;
                out.push(op.clone());
            },
            Operator::Tw { word_space } => {
                ts.tw = *word_space;
                out.push(op.clone());
            },
            Operator::Tz { scale } => {
                ts.th = *scale / 100.0;
                out.push(op.clone());
            },
            Operator::TL { leading } => {
                ts.leading = *leading;
                out.push(op.clone());
            },
            Operator::Ts { rise } => {
                ts.trise = *rise;
                out.push(op.clone());
            },
            Operator::Td { tx, ty } => {
                ts.move_line(*tx, *ty);
                next_line(&mut out, op, &ts, &mut line_moved, &mut text_moved);
            },
            Operator::TD { tx, ty } => {
                ts.leading = -*ty;
                ts.move_line(*tx, *ty);
                next_line(&mut out, op, &ts, &mut line_moved, &mut text_moved);
            },
            Operator::Tm { a, b, c, d, e, f } => {
                ts.place(Matrix {
                    a: *a,
                    b: *b,
                    c: *c,
                    d: *d,
                    e: *e,
                    f: *f,
                });
                (line_moved, text_moved) = (false, false);
                out.push(op.clone());
            },
            Operator::TStar => {
                ts.move_line(0.0, -ts.leading);
                next_line(&mut out, op, &ts, &mut line_moved, &mut text_moved);
            },
            Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. } => {
                let is_hidden = hidden.binary_search(&index).is_ok();
                if !is_hidden
                    && refuse_unsupported(fonts, &ts.font.name, regions, &mut result, &mut out, op)
                {
                    continue;
                }
                if let Operator::DoubleQuote {
                    word_space,
                    char_space,
                    ..
                } = op
                {
                    ts.tw = *word_space;
                    ts.tc = *char_space;
                }
                let new_line = matches!(op, Operator::Quote { .. } | Operator::DoubleQuote { .. });
                if new_line {
                    // `'` and `"` = T* then show.
                    ts.move_line(0.0, -ts.leading);
                }
                if !is_hidden && !ts.is_placed {
                    lost_the_place = true;
                    out.push(op.clone());
                    continue;
                }
                let start = ts.tm;
                let ctm = stack.current().ctm;
                let mut shown = Shown {
                    pruned: Pruning::new(regions, min_padding).at_most(runs_left),
                    shift: None,
                    is_moved_together: true,
                };
                let mut length = 0usize;
                let mut show = |s: &[u8], ts: &mut TextState| {
                    length += s.len();
                    walk.show_string(s, ts, &ctm, is_hidden, &mut shown);
                };
                match op {
                    Operator::TJ { array } => {
                        for el in array {
                            match el {
                                TextElement::String(s) => show(s, &mut ts),
                                // On rewrite it is discarded: the runs are placed (G2).
                                TextElement::Offset(off) => ts.adjust(*off),
                            }
                        }
                    },
                    Operator::Tj { text }
                    | Operator::Quote { text }
                    | Operator::DoubleQuote { text, .. } => show(text, &mut ts),
                    _ => {},
                }
                let Shown {
                    mut pruned,
                    shift,
                    is_moved_together,
                } = shown;
                pruned.end();
                if pruned.is_cut() {
                    falls_apart = true;
                    break;
                }
                let shown = pruned.finish();
                let shift = shift.unwrap_or(0.0);
                is_moved |= shift != 0.0 || !is_moved_together;
                if is_hidden || shown.glyphs_removed > 0 {
                    fonts_cut.insert(ts.font.name.clone());
                }
                if !is_hidden {
                    account(&mut result, &mut removed_codes, length, &shown);
                } else if !can_measure(fonts, &ts.font.name, op) {
                    ts.is_placed = false;
                }
                let placed = if new_line { line_moved } else { text_moved };
                let is_whole = shown.glyphs_removed == 0 && is_moved_together;
                if is_whole && shift == 0.0 && !placed && !is_hidden {
                    // Nothing redacted in this show, or before it on its line —
                    // emit it byte-identical (perf + minimal diff; no side
                    // channel since nothing was removed).
                    out.push(op.clone());
                    text_moved = false;
                } else {
                    // `"` sets the spacings for what follows it as well.
                    if let Operator::DoubleQuote {
                        word_space,
                        char_space,
                        ..
                    } = op
                    {
                        out.push(Operator::Tw {
                            word_space: *word_space,
                        });
                        out.push(Operator::Tc {
                            char_space: *char_space,
                        });
                    }
                    if is_hidden {
                        (line_moved, text_moved) = (line_moved || new_line, true);
                    } else if is_whole {
                        out.push(text_matrix(&moved_along(shift, &start, &ctm)));
                        out.push(match op {
                            Operator::TJ { array } => Operator::TJ {
                                array: array.clone(),
                            },
                            Operator::Tj { text }
                            | Operator::Quote { text }
                            | Operator::DoubleQuote { text, .. } => {
                                Operator::Tj { text: text.clone() }
                            },
                            other => other.clone(),
                        });
                        text_moved = shift != 0.0;
                        line_moved = !new_line || shift != 0.0;
                    } else {
                        emit_runs(&mut out, &shown);
                        runs_left = runs_left.saturating_sub(shown.runs.len());
                        (line_moved, text_moved) = (true, true);
                    }
                }
            },
            other => out.push(other.clone()),
        }
        match op {
            Operator::BeginMarkedContent { .. } | Operator::BeginMarkedContentDict { .. } => {
                open_marks.push(out.len() - 1);
            },
            Operator::EndMarkedContent => {
                open_marks.pop();
            },
            _ => {},
        }
        if result.glyphs_removed > removed_before {
            touched_marks.extend(open_marks.iter().copied());
        }
    }

    // A sequence that lost glyphs loses the text that stands in for them:
    // `/ActualText` (§14.9.4), `/Alt` (§14.9.3) and `/E` (§14.9.5) would
    // otherwise carry the redacted words through a property list re-emitted
    // byte for byte.
    for idx in touched_marks {
        forget_replacement_text(
            &mut out[idx],
            &mut result.touched_mcids,
            &mut result.touched_property_names,
        );
    }

    result.operators = out;
    result.state_overflowed = !regions.is_empty() && stack.overflowed();
    VisibleTextResult {
        text: result,
        lost_the_place,
        is_far_off: walk.is_far_off,
        falls_apart,
        is_moved,
        fonts_cut,
    }
}

/// Take the text that stands in for the content of a marked-content sequence
/// out of `begin`, the operator that opens it. Of a sequence that names its
/// structure element or its property list, the `/MCID` or the name is noted.
pub(crate) fn forget_replacement_text(
    begin: &mut Operator,
    mcids: &mut impl Extend<i64>,
    property_names: &mut impl Extend<String>,
) {
    let Operator::BeginMarkedContentDict { properties, .. } = begin else {
        return;
    };
    match properties.as_mut() {
        Object::Dictionary(d) => {
            for key in ["ActualText", "Alt", "E"] {
                d.remove(key);
            }
            mcids.extend(d.get("MCID").and_then(|m| m.as_integer()));
        },
        Object::Name(name) => property_names.extend([name.clone()]),
        _ => {},
    }
}

/// Fail-closed guard: a show with a non-simple (composite/Type0/unknown)
/// font while regions exist cannot be pruned reliably. Flag the result
/// as unsupported and emit the show **unchanged** (the caller treats
/// `unsupported_font` as a hard refusal and discards the output, so the
/// unredacted bytes are never persisted — feature plan §9 risk 6).
/// Returns `true` when refused (caller should skip normal handling).
fn refuse_unsupported(
    fonts: &dyn FontMetrics,
    font: &str,
    regions: &RegionSet,
    result: &mut TextEngineResult,
    out: &mut Vec<Operator>,
    op: &Operator,
) -> bool {
    if regions.is_empty() {
        return false;
    }
    if !can_measure(fonts, font, op) {
        result.unsupported_font = true;
        out.push(op.clone());
        return true;
    }
    false
}

/// Whether the places of the glyphs `op` shows in `font` are known: not where
/// the font's glyphs cannot be pruned reliably, nor where the bytes do not
/// align to its code length (a malformed multi-byte string we must not risk
/// mis-decoding).
fn can_measure(fonts: &dyn FontMetrics, font: &str, op: &Operator) -> bool {
    font.len() <= MAX_FONT_NAME_BYTES
        && fonts.can_prune(font)
        && show_strings(op)
            .iter()
            .all(|s| fonts.redaction_safe_show(font, s))
}

/// The raw show-string payload(s) carried by a text-showing operator, in
/// order. Non-show operators yield an empty list.
fn show_strings(op: &Operator) -> Vec<&[u8]> {
    match op {
        Operator::Tj { text } | Operator::Quote { text } => vec![text.as_slice()],
        Operator::DoubleQuote { text, .. } => vec![text.as_slice()],
        Operator::TJ { array } => array
            .iter()
            .filter_map(|el| match el {
                TextElement::String(s) => Some(s.as_slice()),
                TextElement::Offset(_) => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Whether the content gives the text after `op` a place of its own.
fn places_text(op: &Operator) -> bool {
    matches!(
        op,
        Operator::BeginText
            | Operator::Td { .. }
            | Operator::TD { .. }
            | Operator::Tm { .. }
            | Operator::TStar
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. }
            | Operator::Cm { .. }
            | Operator::RestoreState
    )
}

/// Accumulate one show's prune result. `orig_len` is the original
/// show-string payload byte count; removed bytes = `orig_len` minus the
/// surviving runs' bytes (re-serialization float bloat makes a raw
/// stream-length diff meaningless, so the byte metric is computed here).
fn account(
    result: &mut TextEngineResult,
    seen: &mut HashSet<(u32, u32)>,
    orig_len: usize,
    res: &TextPruneResult,
) {
    result.glyphs_removed += res.glyphs_removed;
    let kept: usize = res.runs.iter().map(|r| r.bytes.len()).sum();
    result.bytes_removed += orig_len.saturating_sub(kept) as u64;
    for c in &res.removed_codes {
        if seen.insert(*c) {
            result.removed_codes.push(*c);
        }
    }
}

#[cfg(test)]
#[path = "_tests/text_engine__tests.rs"]
mod tests;
