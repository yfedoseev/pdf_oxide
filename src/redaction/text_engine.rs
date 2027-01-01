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
//! `Tm` and no inter-glyph offsets (kills the Bland-2023 side channel).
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

use super::painted_path::Pen;
use super::region::RegionSet;
use super::text_prune::{prune_run, Glyph, TextPruneResult};
use crate::content::graphics_state::{GraphicsStateStack, Matrix};
use crate::content::operators::{Operator, TextElement};
use crate::geometry::Rect;
use crate::object::Object;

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

/// Minimal text state tracked between text-showing operators.
#[derive(Clone)]
struct TextState {
    tm: Matrix,
    tlm: Matrix,
    tc: f32,
    tw: f32,
    th: f32,
    tfs: f32,
    trise: f32,
    leading: f32,
    font: String,
    /// `Tr` (§9.3.6).
    render_mode: u8,
    /// What strokes the outlines in render modes 1, 2, 5 and 6.
    pen: Pen,
    /// Whether `tm` is known. It is not after hidden text of a font whose
    /// widths are not known, until an operator sets it anew.
    is_placed: bool,
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            tm: Matrix::identity(),
            tlm: Matrix::identity(),
            tc: 0.0,
            tw: 0.0,
            th: 1.0,
            tfs: 0.0,
            trise: 0.0,
            leading: 0.0,
            font: String::new(),
            render_mode: 0,
            pen: Pen::default(),
            is_placed: true,
        }
    }
}

/// Reconstruct glyph boxes for one show string and prune it against the
/// page regions, advancing `ts.tm` per glyph (ISO 32000-1 §9.4.4). The
/// `tj_adjust` is the pending `TJ` numeric (already /1000-scaled) applied
/// before the *next* glyph; here per-string elements pass `0.0`.
fn show_string(
    bytes: &[u8],
    ts: &mut TextState,
    ctm: &Matrix,
    fonts: &dyn FontMetrics,
    regions: &RegionSet,
    min_padding: f32,
) -> TextPruneResult {
    let fid = font_id(&ts.font);
    let (ascent, descent) = fonts.ascent_descent(&ts.font);
    let decoded = fonts.decode(&ts.font, bytes);
    let mut glyphs: Vec<Glyph> = Vec::with_capacity(decoded.len());

    for (code, src) in decoded {
        // Captured before `src` moves into the glyph: §9.3.3's rule needs the
        // code's byte width as well as its value.
        let code_bytes = src.len();
        let trm = text_rendering_matrix(ts.tfs, ts.th, ts.trise, &ts.tm, ctm);
        let w0 = fonts.width(&ts.font, code) / 1000.0;
        // Vertically the box is where the glyph is inked when the font
        // program, or a standard 14 font's metrics, say so, and the whole
        // envelope otherwise. Text that is stroked, invisible or only clips
        // is not bounded by its outline's ink, so it keeps the envelope.
        let ink = if !ink_is_the_outline(ts.render_mode) {
            None
        } else {
            fonts
                .ink_extent(&ts.font, code)
                .filter(|&(low, high)| low.is_finite() && high.is_finite() && low <= high)
        };
        let (top, bottom) = ink.map_or((ascent, descent), |(low, high)| (high, low));
        let mut bbox = glyph_box(0.0, w0, top, bottom, &trm);
        if let Some([x0, y0, x1, y1]) = fonts.drawn_box(&ts.font, code) {
            // Beyond what a number holds, its place is not known, which the
            // union of the two would not say.
            let drawn = glyph_box(x0, x1, y1, y0, &trm);
            bbox = if drawn.x.is_nan() {
                drawn
            } else {
                bbox.union(&drawn)
            };
        }
        if is_stroked(ts.render_mode) {
            let reach = ts.pen.reach_around_text(ctm);
            bbox = Rect::new(
                bbox.x - reach,
                bbox.y - reach,
                bbox.width + 2.0 * reach,
                bbox.height + 2.0 * reach,
            );
        }
        glyphs.push(Glyph {
            bytes: src,
            bbox,
            render_matrix: [ts.tm.a, ts.tm.b, ts.tm.c, ts.tm.d, ts.tm.e, ts.tm.f],
            code: (fid, code),
        });
        // Advance the text matrix: tx = ((w0 - 0) Tfs + Tc + Tw?) Th.
        let tw = if fonts.is_word_space(&ts.font, code, code_bytes) {
            ts.tw
        } else {
            0.0
        };
        let tx = (w0 * ts.tfs + ts.tc + tw) * ts.th;
        ts.tm = Matrix {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: tx,
            f: 0.0,
        }
        .multiply(&ts.tm);
    }
    prune_run(&glyphs, regions, min_padding)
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
    redact_visible_text(ops, &[], regions, min_padding, fonts).text
}

/// The text of a stream without that of its hidden layers.
pub(crate) struct VisibleTextResult {
    pub text: TextEngineResult,
    /// Text is shown where hidden text of a font whose widths are not known
    /// ends. The caller refuses, as it cannot be told whether to remove it.
    pub lost_the_place: bool,
}

/// As [`redact_text_stream`], with the shows at `hidden` (indices in `ops`, in
/// order) removed wherever they are. They are text of a hidden layer, which
/// moves the text position all the same (§8.11.3.2), and are not counted.
pub(crate) fn redact_visible_text(
    ops: &[Operator],
    hidden: &[usize],
    regions: &RegionSet,
    min_padding: f32,
    fonts: &dyn FontMetrics,
) -> VisibleTextResult {
    let mut lost_the_place = false;
    let mut stack = GraphicsStateStack::new();
    let mut ts = TextState::default();
    let mut out: Vec<Operator> = Vec::with_capacity(ops.len());
    let mut result = TextEngineResult::default();
    // Indices in `out` of the marked-content sequences open at each point,
    // and the ones a removed glyph was drawn inside.
    let mut open_marks: Vec<usize> = Vec::new();
    let mut touched_marks: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    // The text state is part of the graphics state (§8.4.1, Table 52), saved
    // by `q` and restored by `Q`: the font and its size, the spacings, the
    // scale, the leading, the rise and the render mode. The text matrices are
    // no part of it (§9.4.1), and `q` and `Q` shall not stand in a text object;
    // where text is shown outside one all the same, `Q` brings its place back
    // too, as it does where the text is extracted and drawn. With each state
    // stands where a reader of `out` is then (`line_moved`, `text_moved`).
    let mut saved_text_states: Vec<(TextState, bool, bool)> = Vec::new();

    // Where a reader of `out` is: `emit_runs` places each run with a `Tm`, which
    // moves the text line too (§9.4.2). After it, what is placed by the line
    // (`Td`, `T*`) or by the end of the text before (a show) is placed anew.
    let mut line_moved = false;
    let mut text_moved = false;

    for (index, op) in ops.iter().enumerate() {
        let removed_before = result.glyphs_removed;
        match op {
            Operator::SaveState | Operator::RestoreState | Operator::Cm { .. } => {
                match op {
                    Operator::SaveState => {
                        saved_text_states.push((ts.clone(), line_moved, text_moved));
                    },
                    Operator::RestoreState => {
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
                    ts.font = format!("\0gs {dict_name}");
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
                ts.is_placed = true;
                ts.tm = Matrix::identity();
                ts.tlm = Matrix::identity();
                (line_moved, text_moved) = (false, false);
                out.push(op.clone());
            },
            Operator::EndText => out.push(op.clone()),
            Operator::Tf { font, size } => {
                ts.font = font.clone();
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
                ts.is_placed = true;
                ts.tlm = Matrix {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: *tx,
                    f: *ty,
                }
                .multiply(&ts.tlm);
                ts.tm = ts.tlm;
                next_line(&mut out, op, &ts, &mut line_moved, &mut text_moved);
            },
            Operator::TD { tx, ty } => {
                ts.is_placed = true;
                ts.leading = -*ty;
                ts.tlm = Matrix {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: *tx,
                    f: *ty,
                }
                .multiply(&ts.tlm);
                ts.tm = ts.tlm;
                next_line(&mut out, op, &ts, &mut line_moved, &mut text_moved);
            },
            Operator::Tm { a, b, c, d, e, f } => {
                let m = Matrix {
                    a: *a,
                    b: *b,
                    c: *c,
                    d: *d,
                    e: *e,
                    f: *f,
                };
                ts.tm = m;
                ts.tlm = m;
                ts.is_placed = true;
                (line_moved, text_moved) = (false, false);
                out.push(op.clone());
            },
            Operator::TStar => {
                ts.is_placed = true;
                ts.tlm = Matrix {
                    a: 1.0,
                    b: 0.0,
                    c: 0.0,
                    d: 1.0,
                    e: 0.0,
                    f: -ts.leading,
                }
                .multiply(&ts.tlm);
                ts.tm = ts.tlm;
                next_line(&mut out, op, &ts, &mut line_moved, &mut text_moved);
            },
            Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. } => {
                let is_hidden = hidden.binary_search(&index).is_ok();
                if !is_hidden
                    && refuse_unsupported(fonts, &ts.font, regions, &mut result, &mut out, op)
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
                    ts.tlm = Matrix {
                        a: 1.0,
                        b: 0.0,
                        c: 0.0,
                        d: 1.0,
                        e: 0.0,
                        f: -ts.leading,
                    }
                    .multiply(&ts.tlm);
                    ts.tm = ts.tlm;
                }
                ts.is_placed |= new_line;
                if !is_hidden && !ts.is_placed {
                    lost_the_place = true;
                    out.push(op.clone());
                    continue;
                }
                let start = ts.tm;
                let ctm = stack.current().ctm;
                let mut shown = TextPruneResult::default();
                let mut length = 0usize;
                let mut show = |s: &[u8], ts: &mut TextState| {
                    length += s.len();
                    let r = show_string(s, ts, &ctm, fonts, regions, min_padding);
                    for c in &r.removed_codes {
                        if !shown.removed_codes.contains(c) {
                            shown.removed_codes.push(*c);
                        }
                    }
                    shown.glyphs_removed += r.glyphs_removed;
                    shown.runs.extend(r.runs);
                };
                match op {
                    Operator::TJ { array } => {
                        for el in array {
                            match el {
                                TextElement::String(s) => show(s, &mut ts),
                                // Per §9.4.4 a positive TJ number moves left
                                // by n/1000·Tfs·Th. On rewrite it is discarded:
                                // the runs are placed (G2).
                                TextElement::Offset(off) => {
                                    let dx = (-*off / 1000.0) * ts.tfs * ts.th;
                                    ts.tm = Matrix {
                                        a: 1.0,
                                        b: 0.0,
                                        c: 0.0,
                                        d: 1.0,
                                        e: dx,
                                        f: 0.0,
                                    }
                                    .multiply(&ts.tm);
                                },
                            }
                        }
                    },
                    Operator::Tj { text }
                    | Operator::Quote { text }
                    | Operator::DoubleQuote { text, .. } => show(text, &mut ts),
                    _ => {},
                }
                if !is_hidden {
                    account(&mut result, length, &shown);
                } else if !can_measure(fonts, &ts.font, op) {
                    ts.is_placed = false;
                }
                let placed = if new_line { line_moved } else { text_moved };
                if shown.glyphs_removed == 0 && !placed && !is_hidden {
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
                    } else if shown.glyphs_removed == 0 {
                        out.push(text_matrix(&start));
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
                        text_moved = false;
                        line_moved = !new_line;
                    } else {
                        emit_runs(&mut out, &shown);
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
    fonts.can_prune(font)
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

/// Accumulate one show's prune result. `orig_len` is the original
/// show-string payload byte count; removed bytes = `orig_len` minus the
/// surviving runs' bytes (re-serialization float bloat makes a raw
/// stream-length diff meaningless, so the byte metric is computed here).
fn account(result: &mut TextEngineResult, orig_len: usize, res: &TextPruneResult) {
    result.glyphs_removed += res.glyphs_removed;
    let kept: usize = res.runs.iter().map(|r| r.bytes.len()).sum();
    result.bytes_removed += orig_len.saturating_sub(kept) as u64;
    for c in &res.removed_codes {
        if !result.removed_codes.contains(c) {
            result.removed_codes.push(*c);
        }
    }
}

#[cfg(test)]
#[path = "_tests/text_engine__tests.rs"]
mod tests;
