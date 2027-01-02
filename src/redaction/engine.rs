//! Destructive-redaction orchestration for a single content stream
//! (T11 — the parse → prune → re-serialize → overlay pipeline that
//! turns the pure primitives into a working redaction of real bytes).
//!
//! Pipeline (ISO 32000-1:2008 §7.8.2 content-stream model):
//!
//! 1. `parse_content_stream` → operators.
//! 2. `text_engine::redact_text_stream` removes every glyph touching a
//!    region and re-emits survivors with absolute `Tm`, no `TJ` deltas
//!    (G1/G2). A composite/Type0/unknown font ⇒ **hard refusal**
//!    (`Err`), never a silent pass-through (feature plan §9 risk 6).
//! 3. `serialize` re-serializes survivors (binary-safe strings, G6).
//! 4. `overlay` appends one opaque block per region *after* the pruned
//!    content so the redacted area is visibly marked (G7) and the
//!    underlying bytes are already gone — not merely covered.
//!
//! This module owns no document I/O: it is `bytes + regions → bytes`,
//! so the security guarantee (secret absent from the *output bytes*) is
//! directly fixture-testable here without the writer/save path. Wiring a
//! page's real content + fonts and forcing full-rewrite GC is the
//! `DocumentEditor` step (T12); residual-object destruction (G6) is
//! enforced there by the existing garbage-collected full rewrite.

use std::collections::BTreeSet;

use super::known_place::{farther, is_close, Known, KnownMatrix, Wholes};
use super::options::{RedactionOptions, RedactionReport};
use super::overlay::region_overlay_ops;
use super::painted_path::{Area, DevicePath, Pen};
use super::region::{RegionLooks, RegionSet, DEFAULT_EDGE_PADDING};
use super::serialize::serialize_operator;
use super::text_engine::{
    forget_replacement_text, redact_visible_text, FontMetrics, PenChange, VisibleTextResult,
    GLYPH_ENVELOPE, MAX_DECLARED_EXTENT,
};
use super::unused_state::{place_by_text_matrix, without_unused_state};
use crate::content::parser::{
    effective_max_operators, parse_content_stream, validate_content_stream,
};
use crate::content::{Matrix, Operator};
use crate::error::{Error, Result};
use crate::fonts::{Encoding, FontInfo};
use crate::object::Object;
use std::collections::HashMap;
use std::sync::Arc;

/// [`FontMetrics`] over the real per-page `FontInfo` map (resource name
/// → font). The single source of glyph widths is `FontInfo`
/// (`get_glyph_width`) — the *same* metric the text extractor uses, so
/// the redactor's geometry cannot diverge from extraction (DRY; feature
/// plan §9 risk 1). An unknown font, or any composite/Type0 font, is
/// reported non-simple so the engine refuses rather than under-redacts.
pub struct FontInfoMetrics {
    fonts: HashMap<String, Arc<FontInfo>>,
    /// The page's `/XObject` resources, when the caller resolved them.
    xobjects: Option<HashMap<String, crate::redaction::XObjectPlacement>>,
    /// `/Properties` names and XObject names hidden in the default
    /// optional-content configuration.
    hidden_properties: std::collections::HashSet<String>,
    hidden_xobjects: std::collections::HashSet<String>,
    /// The page's paint resources the engine judges covers by.
    paints: PaintResources,
    /// Ink extents already read, by font resource name and code.
    ink_extents: std::sync::Mutex<HashMap<(String, u32), Option<(f32, f32)>>>,
}

/// What the engine needs to know of a page's `/Shading`, `/Pattern` and
/// `/ExtGState` resources (see the [`FontMetrics`] methods that read it).
#[derive(Debug, Default, Clone)]
pub struct PaintResources {
    /// `/Shading` names of smooth axial or radial shadings.
    pub smooth_shadings: std::collections::HashSet<String>,
    /// `/Pattern` names of shading patterns over a smooth shading.
    pub smooth_patterns: std::collections::HashSet<String>,
    /// `/ExtGState` names and whether each sets (`true`) or clears
    /// (`false`) the soft mask; names that leave it are absent.
    pub soft_masks: HashMap<String, bool>,
    /// `/ExtGState` names that set the pen of a stroke, and how.
    pub(crate) pens: HashMap<String, PenChange>,
    /// `/ExtGState` names that select a font (`/Font`, Table 58).
    pub font_states: std::collections::HashSet<String>,
    /// `/Font` names of Type 3 fonts and where their glyphs draw.
    pub(crate) type3_boxes: HashMap<String, Type3Boxes>,
}

impl PaintResources {
    /// Read the paint resources of a page's resource dictionary,
    /// `resources`, resolving indirect objects with `load`.
    pub fn from_resources(resources: &Object, load: &dyn Fn(&Object) -> Option<Object>) -> Self {
        let resolve = |o: &Object| match o {
            Object::Reference(_) => load(o),
            other => Some(other.clone()),
        };
        let entries = |key: &str| -> Vec<(String, Object)> {
            resources
                .as_dict()
                .and_then(|d| d.get(key))
                .and_then(resolve)
                .and_then(|o| o.as_dict().cloned())
                .map(|d| {
                    let mut v: Vec<(String, Object)> = d.into_iter().collect();
                    v.sort_by(|a, b| a.0.cmp(&b.0));
                    v
                })
                .unwrap_or_default()
        };
        let dict_of = |o: &Object| -> Option<HashMap<String, Object>> {
            match resolve(o)? {
                Object::Dictionary(d) => Some(d),
                Object::Stream { dict, .. } => Some(dict),
                _ => None,
            }
        };
        let smooth = |shading: &Object| -> bool {
            dict_of(shading).is_some_and(|d| smooth_shading(&d, &|o| dict_of(o)))
        };
        let mut out = PaintResources::default();
        for (name, sh) in entries("Shading") {
            if smooth(&sh) {
                out.smooth_shadings.insert(name);
            }
        }
        for (name, p) in entries("Pattern") {
            let Some(d) = dict_of(&p) else { continue };
            if d.get("PatternType").and_then(|t| t.as_integer()) == Some(2)
                && d.get("Shading").is_some_and(smooth)
            {
                out.smooth_patterns.insert(name);
            }
        }
        for (name, font) in entries("Font") {
            let Some(d) = dict_of(&font) else { continue };
            let subtype = d.get("Subtype").and_then(resolve);
            if subtype.as_ref().and_then(Object::as_name) == Some("Type3") {
                out.type3_boxes.insert(name, Type3Boxes::read(&d, &resolve));
            }
        }
        for (name, gs) in entries("ExtGState") {
            let Some(d) = dict_of(&gs) else { continue };
            if d.get("Font")
                .and_then(resolve)
                .is_some_and(|f| !matches!(f, Object::Null))
            {
                out.font_states.insert(name.clone());
            }
            let as_number = |value: &Object| match resolve(value)? {
                Object::Integer(n) => Some(n as f32),
                Object::Real(n) => Some(n as f32),
                _ => None,
            };
            let number = |key: &str| d.get(key).and_then(as_number);
            // `[array phase]` (Table 58).
            let dashes = d
                .get("D")
                .and_then(resolve)
                .and_then(|dash| resolve(dash.as_array()?.first()?));
            let pen = PenChange {
                width: number("LW"),
                is_mitered: number("LJ").map(Pen::joins_with_a_miter),
                miter_limit: number("ML"),
                is_dashed: dashes.as_ref().and_then(Object::as_array).map(|array| {
                    Pen::leaves_gaps(array.iter().map(|v| as_number(v).unwrap_or(f32::NAN)))
                }),
            };
            if pen != PenChange::default() {
                out.pens.insert(name.clone(), pen);
            }
            match d.get("SMask") {
                Some(Object::Name(n)) if n == "None" => {
                    out.soft_masks.insert(name, false);
                },
                Some(_) => {
                    out.soft_masks.insert(name, true);
                },
                None => {},
            }
        }
        out
    }
}

/// Where the glyphs of a Type 3 font draw, as boxes in text space
/// (§9.6.5): each one's own, from the `d1` its description opens with
/// (Table 113), and the font's `/FontBBox` for the others.
#[derive(Debug, Default, Clone)]
pub(crate) struct Type3Boxes {
    by_code: HashMap<u32, [f32; 4]>,
    font: Option<[f32; 4]>,
    /// A glyph has no box of its own and the font states none.
    unbounded: bool,
}

impl Type3Boxes {
    fn read(font: &HashMap<String, Object>, resolve: &dyn Fn(&Object) -> Option<Object>) -> Self {
        let unknown = Type3Boxes {
            unbounded: true,
            ..Default::default()
        };
        let number = |n: &Object| match resolve(n)? {
            Object::Integer(i) => Some(i as f32),
            Object::Real(r) => Some(r as f32),
            _ => None,
        };
        let numbers = |key: &str| -> Option<Vec<f32>> {
            let array = font.get(key).and_then(resolve)?;
            array.as_array()?.iter().map(number).collect()
        };
        let Some(matrix) = numbers("FontMatrix").and_then(|m| <[f32; 6]>::try_from(m).ok()) else {
            return unknown;
        };
        let to_text = |b: &[f32]| -> Option<[f32; 4]> {
            let &[x0, y0, x1, y1] = b else { return None };
            if x0 == x1 || y0 == y1 {
                return None; // an empty box states nothing
            }
            let m = Matrix {
                a: matrix[0],
                b: matrix[1],
                c: matrix[2],
                d: matrix[3],
                e: matrix[4],
                f: matrix[5],
            };
            let mut out = [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ];
            for (x, y) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
                let p = m.transform_point(x, y);
                out = [
                    out[0].min(p.x),
                    out[1].min(p.y),
                    out[2].max(p.x),
                    out[3].max(p.y),
                ];
            }
            out.iter().all(|v| v.is_finite()).then_some(out)
        };
        let mut out = Type3Boxes {
            font: numbers("FontBBox").and_then(|b| to_text(&b)),
            ..Default::default()
        };
        let Some(Object::Dictionary(procs)) = font.get("CharProcs").and_then(resolve) else {
            return unknown;
        };
        let differences = font
            .get("Encoding")
            .and_then(resolve)
            .and_then(|e| e.as_dict()?.get("Differences").and_then(resolve));
        // A code can also be named by the encoding the differences are from
        // (Table 114), whose glyphs are not looked for here.
        let named_elsewhere = match font.get("Encoding").and_then(resolve) {
            Some(Object::Name(_)) => true,
            Some(Object::Dictionary(d)) => d.contains_key("BaseEncoding"),
            _ => false,
        };
        out.unbounded |= named_elsewhere && out.font.is_none();
        // Nor is it known what a code draws whose name cannot be read.
        let mut is_unread = differences.as_ref().and_then(Object::as_array).is_none();
        let mut names: std::collections::BTreeMap<u32, String> = Default::default();
        let mut code = 0u32;
        for item in differences
            .as_ref()
            .and_then(|d| d.as_array())
            .into_iter()
            .flatten()
        {
            match resolve(item) {
                Some(Object::Integer(n)) => code = u32::try_from(n).unwrap_or(u32::MAX),
                Some(Object::Name(name)) => {
                    if code < 256 {
                        names.insert(code, name);
                    }
                    code = code.saturating_add(1);
                },
                _ => is_unread = true,
            }
        }
        if is_unread {
            out.unbounded |= out.font.is_none();
            return out;
        }
        for (code, name) in names {
            let Some(description) = procs.get(&name) else {
                continue; // no such glyph: nothing is drawn
            };
            let data = resolve(description).and_then(|o| o.decode_stream_data().ok());
            match data.as_deref().map(described_box) {
                Some(Described::Box(b)) => match to_text(&b) {
                    Some(b) => {
                        out.by_code.insert(code, b);
                    },
                    None => out.unbounded |= out.font.is_none(),
                },
                Some(Described::Nothing) => {
                    out.by_code.insert(code, [0.0; 4]);
                },
                Some(Described::Unstated) | None => out.unbounded |= out.font.is_none(),
            }
        }
        out
    }
}

/// What a glyph description says of the area it draws in.
enum Described {
    /// `wx wy llx lly urx ury d1`.
    Box([f32; 4]),
    /// `wx wy d0`, or no operator, with nothing after it.
    Nothing,
    Unstated,
}

fn described_box(description: &[u8]) -> Described {
    let start = description
        .iter()
        .position(|&b| !crate::lexer::is_pdf_whitespace(b))
        .unwrap_or(description.len());
    let description = &description[start..];
    let opening = String::from_utf8_lossy(&description[..description.len().min(512)]);
    let words: Vec<&str> = opening.split_ascii_whitespace().collect();
    let operands: Vec<f32> = words.iter().map_while(|w| w.parse().ok()).collect();
    match (words.get(operands.len()).copied(), operands.as_slice()) {
        (Some("d1"), &[_, _, x0, y0, x1, y1]) => Described::Box([x0, y0, x1, y1]),
        (Some("d0"), _) if words.len() == operands.len() + 1 => Described::Nothing,
        (None, _) if description.len() <= 512 => Described::Nothing,
        _ => Described::Unstated,
    }
}

/// Whether a shading dictionary is a smooth blend between colours: an axial
/// or radial shading (types 2 and 3, §8.7.4.5.3-4) whose colour functions are
/// exponential interpolations (type 2, §7.10.3), alone or stitched a few at a
/// time (type 3, §7.10.4). A sampled or calculator function, a long stitching
/// and the other shading types can encode a picture or a code along the
/// shading, which is content of its own.
fn smooth_shading(
    shading: &HashMap<String, Object>,
    dict_of: &dyn Fn(&Object) -> Option<HashMap<String, Object>>,
) -> bool {
    const MAX_STITCHED: usize = 8;
    fn smooth_function(
        f: &Object,
        dict_of: &dyn Fn(&Object) -> Option<HashMap<String, Object>>,
        depth: usize,
    ) -> bool {
        if let Object::Array(fs) = f {
            return !fs.is_empty() && fs.iter().all(|f| smooth_function(f, dict_of, depth));
        }
        let Some(d) = dict_of(f) else {
            return false;
        };
        match d.get("FunctionType").and_then(|t| t.as_integer()) {
            Some(2) => true,
            Some(3) if depth == 0 => match d.get("Functions") {
                Some(Object::Array(fs)) => {
                    fs.len() <= MAX_STITCHED
                        && fs.iter().all(|f| smooth_function(f, dict_of, depth + 1))
                },
                _ => false,
            },
            _ => false,
        }
    }
    matches!(shading.get("ShadingType").and_then(|t| t.as_integer()), Some(2 | 3))
        && shading
            .get("Function")
            .is_some_and(|f| smooth_function(f, dict_of, 0))
}

impl FontInfoMetrics {
    /// Build from a page's resolved `/Font` resources (resource name →
    /// parsed [`FontInfo`]).
    pub fn new(fonts: HashMap<String, Arc<FontInfo>>) -> Self {
        Self {
            fonts,
            xobjects: None,
            hidden_properties: Default::default(),
            hidden_xobjects: Default::default(),
            paints: PaintResources::default(),
            ink_extents: Default::default(),
        }
    }

    /// The page's fonts by resource name.
    pub(crate) fn fonts(&self) -> &HashMap<String, Arc<FontInfo>> {
        &self.fonts
    }

    /// Attach the page's resolved paint resources.
    pub fn with_paint_resources(mut self, paints: PaintResources) -> Self {
        self.paints = paints;
        self
    }

    /// Attach the property-list and XObject names whose optional content is
    /// hidden in the document's default configuration.
    pub fn with_hidden_content(
        mut self,
        properties: std::collections::HashSet<String>,
        xobjects: std::collections::HashSet<String>,
    ) -> Self {
        self.hidden_properties = properties;
        self.hidden_xobjects = xobjects;
        self
    }

    /// Attach the page's resolved `/XObject` resources. Without them, or for
    /// a name missing from them, every XObject is `Unknown`, which the engine
    /// refuses while regions exist.
    pub fn with_xobjects(
        mut self,
        xobjects: HashMap<String, crate::redaction::XObjectPlacement>,
    ) -> Self {
        self.xobjects = Some(xobjects);
        self
    }

    /// `true` only for a Type0 font whose encoding is the **horizontal**
    /// identity CMap (Identity-H). Per ISO 32000-1 §9.7.5.2 Identity-H maps
    /// each 2-byte code, high-order byte first, to the CID of the same
    /// value, so the engine can decode the show string into CIDs and look
    /// up each CID's width via `/W`+`/DW` exactly as the text extractor
    /// does. Identity-V (vertical, `wmode == 1`) is deliberately excluded —
    /// its glyphs advance down the page, which the horizontal advance/box
    /// model here does not handle — as are all non-identity predefined and
    /// custom CMaps (their code lengths and code→CID mapping are not
    /// reconstructable here), so those stay fail-closed.
    fn is_identity_h(&self, font: &str) -> bool {
        self.fonts.get(font).is_some_and(|fi| {
            // The widths are the descendant font's, which has no type where it was not read.
            fi.subtype == "Type0"
                && fi.cid_font_type.is_some()
                && matches!(fi.encoding, Encoding::Identity)
                && fi.wmode == 0
        })
    }
}

impl FontMetrics for FontInfoMetrics {
    fn property_is_hidden(&self, name: &str) -> bool {
        self.hidden_properties.contains(name)
    }

    fn xobject_is_hidden(&self, name: &str) -> bool {
        self.hidden_xobjects.contains(name)
    }

    fn shading_is_smooth(&self, name: &str) -> bool {
        self.paints.smooth_shadings.contains(name)
    }

    fn pattern_is_smooth(&self, name: &str) -> bool {
        self.paints.smooth_patterns.contains(name)
    }

    fn ext_gstate_sets_font(&self, name: &str) -> bool {
        self.paints.font_states.contains(name)
    }

    fn ext_gstate_soft_mask(&self, name: &str) -> Option<bool> {
        self.paints.soft_masks.get(name).copied()
    }

    fn ext_gstate_pen(&self, name: &str) -> PenChange {
        self.paints.pens.get(name).copied().unwrap_or_default()
    }

    fn xobject(&self, name: &str) -> crate::redaction::XObjectPlacement {
        self.xobjects
            .as_ref()
            .and_then(|map| map.get(name))
            .cloned()
            .unwrap_or(crate::redaction::XObjectPlacement::Unknown)
    }

    fn width(&self, font: &str, code: u32) -> f32 {
        match self.fonts.get(font) {
            // `get_glyph_width` is in glyph space (§9.2.4); `/FontMatrix` maps
            // it to text space (§9.6.5). That map is 1/1000 for every font
            // but Type 3, which declares its own, and the trait's unit is
            // thousandths of text space.
            Some(fi) => {
                fi.get_glyph_width(code.min(u32::from(u16::MAX)) as u16) * fi.font_matrix_a * 1000.0
            },
            // Unknown font: full-em over-estimate (the show is refused
            // anyway via `is_simple`, but never under-size a box).
            None => 1000.0,
        }
    }

    fn ascent_descent(&self, font: &str) -> (f32, f32) {
        // ISO 32000-1:2008 §9.8.1 Table 122: `/Ascent` is "the maximum
        // height above the baseline reached by glyphs in this font" and
        // `/Descent` "the maximum depth below the baseline". The values come
        // from the font, so they may only widen the envelope, never narrow
        // it: a font that declares a taller or deeper extent than the
        // envelope gets that extent, up to `MAX_DECLARED_EXTENT`, and every
        // other value, a Type 3 font's (stated in its own glyph space,
        // §9.6.5) among them, keeps the envelope.
        let Some(fi) = self.fonts.get(font).filter(|fi| fi.subtype != "Type3") else {
            return GLYPH_ENVELOPE;
        };
        let (max_ascent, max_depth) = MAX_DECLARED_EXTENT;
        let ascent = fi
            .declared_ascent
            .filter(|a| a.is_finite() && *a > GLYPH_ENVELOPE.0 && *a <= max_ascent)
            .unwrap_or(GLYPH_ENVELOPE.0);
        // A producer may write `/Descent` as a positive depth (Table 122
        // asks for a negative value); it is a depth either way.
        let descent = fi
            .declared_descent
            .filter(|d| d.is_finite())
            .map(|d| -d.abs())
            .filter(|d| *d < GLYPH_ENVELOPE.1 && *d >= -max_depth)
            .unwrap_or(GLYPH_ENVELOPE.1);
        (ascent, descent)
    }

    fn drawn_box(&self, font: &str, code: u32) -> Option<[f32; 4]> {
        let boxes = self.paints.type3_boxes.get(font)?;
        boxes.by_code.get(&code).copied().or(boxes.font)
    }

    fn ink_extent(&self, font: &str, code: u32) -> Option<(f32, f32)> {
        let fi = self.fonts.get(font)?;
        let key = (font.to_string(), code);
        if let Some(known) = self
            .ink_extents
            .lock()
            .ok()
            .and_then(|cache| cache.get(&key).copied())
        {
            return known;
        }
        let extent = fi.ink_extent(code);
        if let Ok(mut cache) = self.ink_extents.lock() {
            cache.insert(key, extent);
        }
        extent
    }

    fn is_simple(&self, font: &str) -> bool {
        // Only single-byte simple fonts have a reliable byte→code→width
        // path here. Type0/CID and unknown ⇒ refuse (fail closed).
        match self.fonts.get(font) {
            // A Type 3 font that does not say how far its glyphs reach could
            // draw one inside a region from a line outside it.
            Some(fi) if fi.subtype == "Type3" => !self
                .paints
                .type3_boxes
                .get(font)
                .is_some_and(|b| b.unbounded),
            Some(fi) => matches!(fi.subtype.as_str(), "Type1" | "MMType1" | "TrueType"),
            None => false,
        }
    }

    fn can_prune(&self, font: &str) -> bool {
        // Single-byte simple fonts, plus Identity-H Type0 (2-byte CID =
        // code). Everything else — Identity-V, legacy/custom CMaps, unknown
        // fonts — stays fail-closed.
        self.is_simple(font) || self.is_identity_h(font)
    }

    fn decode(&self, font: &str, s: &[u8]) -> Vec<(u32, Vec<u8>)> {
        if self.is_identity_h(font) {
            // Identity-H: every two bytes are one code, high-order byte
            // first, and that code IS the CID (§9.7.5.2). A trailing odd
            // byte is malformed; `redaction_safe_show` refuses such a show
            // before it reaches here, so emit only whole 2-byte codes.
            return s
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| (u32::from(u16::from_be_bytes([pair[0], pair[1]])), pair.to_vec()))
                .collect();
        }
        // Simple fonts: one byte, one code.
        s.iter().map(|&b| (b as u32, vec![b])).collect()
    }

    fn is_word_space(&self, _font: &str, code: u32, byte_width: usize) -> bool {
        // ISO 32000-1:2008 §9.3.3: word spacing applies only to a single-byte
        // code 32, never to a byte of value 32 that is part of a multi-byte
        // code. Both halves are read from the code itself.
        //
        // This asked `!is_identity_h(font)` instead — a proxy for the width,
        // and available only because the width was not a parameter. It is
        // wrong in both directions on any font whose codespace mixes one- and
        // two-byte ranges (`GBK-EUC-H`, `B5pc-H`, `KSCms-UHC-H`, `90ms-RKSJ-H`,
        // and bare `H`/`V` among them), where one font has eligible and
        // ineligible codes at once.
        byte_width == 1 && code == 32
    }

    fn is_blank(&self, font: &str, code: u32, byte_width: usize) -> bool {
        let Some(fi) = self.fonts.get(font) else {
            return false;
        };
        let text = fi.char_to_unicode_str(code);
        // A font made for one file may have its space at any code; that it marks nothing
        // is then for its program to say, whose outline is read for no other glyph.
        text.is_some_and(|text| text.chars().all(char::is_whitespace))
            && (self.is_word_space(font, code, byte_width) || fi.marks_nothing(code))
    }

    fn redaction_safe_show(&self, font: &str, bytes: &[u8]) -> bool {
        // Identity-H codes are exactly two bytes; an odd-length show string
        // cannot be split into whole codes without guessing a boundary, so
        // refuse rather than risk mis-aligning the prune (fail closed).
        !self.is_identity_h(font) || bytes.len().is_multiple_of(2)
    }
}

/// Destructively redact the text of one content stream.
///
/// Returns the rewritten stream bytes (pruned content + opaque overlays)
/// and a [`RedactionReport`]. The returned bytes are guaranteed to
/// contain no glyph whose box intersected an (edge-padded) region — the
/// secret is *removed*, then an opaque block is drawn over the area.
///
/// # Errors
/// - [`Error::Unsupported`] — a text show used a composite/Type0/unknown
///   font while regions exist; redaction is **refused** rather than risk
///   a silent under-redaction (feature plan §9 risk 6, fail closed).
/// - [`Error::Unsupported`] — a region covers an image or a painted path,
///   neither of which this engine removes. Same reasoning: reporting success
///   with the content still in the file is the worse outcome.
/// - [`Error::ParseError`] — the content stream did not parse.
pub fn redact_content_stream(
    content: &[u8],
    regions: &RegionSet,
    opts: &RedactionOptions,
    fonts: &dyn FontMetrics,
) -> Result<(Vec<u8>, RedactionReport)> {
    let redacted = redact_content(content, regions, opts, fonts)?;
    Ok((covered(&redacted.content, &redacted.covers), redacted.report))
}

/// The content stream that shows `content` with `covers` drawn over it, as on a page
/// where nothing was drawn before.
///
/// Warns when the content can hide or move the covers all the same. What they mark is
/// removed from it.
pub(crate) fn covered(content: &[u8], covers: &[u8]) -> Vec<u8> {
    let isolation = crate::content::isolation::Isolation::of(content);
    if isolation.is_unsure && !covers.is_empty() {
        crate::extractors::warnings::report_content_skipped(
            "a redacted content stream can leave a state behind that hides the blocks over the \
             redacted areas; what they mark is removed"
                .to_string(),
        );
    }
    isolation.between(content, covers)
}

/// A content stream with its redacted regions wiped.
pub(crate) struct RedactedContent {
    /// The operators that are left, each on lines of its own.
    pub content: Vec<u8>,
    /// The operators that fill the regions, to join by [`covered`].
    pub covers: Vec<u8>,
    pub report: RedactionReport,
    pub marks: TouchedMarks,
    /// The names of the fonts that removed text was in.
    pub fonts_cut: BTreeSet<String>,
}

/// The marked content a redaction reached, for the caller to scrub outside
/// the stream: the structure elements owning these `/MCID`s, and the named
/// `/Properties` resources.
#[derive(Debug, Clone, Default)]
pub(crate) struct TouchedMarks {
    pub mcids: BTreeSet<i64>,
    pub property_names: BTreeSet<String>,
    /// Object numbers of annotations the redaction leaves out: the
    /// structure elements that refer to them (`/OBJR`, §14.7.4.3) carry
    /// replacement text for what they showed.
    pub objects: Vec<u32>,
}

/// As [`redact_content_stream`], with what covers the regions apart, and the
/// marked content it reached.
pub(crate) fn redact_content(
    content: &[u8],
    regions: &RegionSet,
    opts: &RedactionOptions,
    fonts: &dyn FontMetrics,
) -> Result<RedactedContent> {
    let looks = RegionLooks::begin();
    refuse_unreadable(content)?;
    let ops = parse_content_stream(content)?;
    if ops.len() >= effective_max_operators() {
        return Err(Error::Unsupported(format!(
            "the content stream has more than {} operators; the rest is not read, so \
             redaction is refused",
            effective_max_operators()
        )));
    }
    refuse_inline_images_of_unknown_end(&ops)?;
    let wholes = Wholes::of(content);
    let visible = if opts.optional_content == crate::redaction::OcgPolicy::Keep {
        VisibleContent {
            operators: ops,
            ..VisibleContent::default()
        }
    } else {
        strip_hidden_optional_content(ops, fonts)
    };
    let VisibleTextResult {
        text: te,
        lost_the_place,
        is_far_off,
        falls_apart,
        is_moved,
        fonts_cut,
    } = redact_visible_text(
        &visible.operators,
        (&visible.hidden_shows, wholes),
        regions,
        opts.edge_padding,
        fonts,
    );

    looks.check()?;
    if lost_the_place {
        return Err(Error::Unsupported(
            "text follows text of a hidden layer whose widths are not known, so where it stands \
             cannot be told; redaction is refused rather than risk leaving text"
                .to_string(),
        ));
    }

    if is_far_off {
        return Err(far_off());
    }

    if falls_apart {
        return Err(Error::Unsupported(
            "the text left of a content stream falls into more pieces than a stream can have; \
             redaction is refused"
                .to_string(),
        ));
    }

    if te.unsupported_font {
        return Err(Error::Unsupported(
            "some text is in a font from which its place cannot be told: a composite font that is \
             not read by Identity-H or whose descendant font cannot be read, a font that is \
             missing, of an unknown type or has a name of more than 4,096 bytes, or a Type 3 font that does not say how far its \
             glyphs reach; redaction is refused rather than risk leaving text"
                .to_string(),
        ));
    }

    if te.state_overflowed {
        return Err(Error::Unsupported(format!(
            "the content stream nests graphics-state saves past {} levels; text positions \
             after that point cannot be located faithfully, so redaction is refused",
            crate::content::graphics_state::MAX_SAVE_DEPTH
        )));
    }

    // Same reasoning, applied to the content the text path never looked at.
    let unwiped = find_unwiped_content((&visible, wholes), regions, opts.edge_padding, fonts);
    looks.check()?;
    if unwiped.is_far_off {
        return Err(far_off());
    }
    if !unwiped.is_empty() {
        return Err(Error::Unsupported(unwiped.describe()));
    }

    let mut body = Vec::with_capacity(content.len());
    let mut operators = te.operators;
    if te.glyphs_removed > 0 {
        operators = without_unused_state(operators);
    }
    if is_moved {
        place_by_text_matrix(&mut operators);
    }
    for op in &operators {
        serialize_operator(&mut body, op);
    }

    let covers = regions
        .regions
        .iter()
        .flat_map(|region| region_overlay_ops(region, opts))
        .collect();

    let report = RedactionReport {
        regions: regions.len(),
        glyphs_removed: te.glyphs_removed,
        annotations_removed: 0,
        fonts_scrubbed: fonts_cut.len(),
        bytes_removed: te.bytes_removed,
        ..RedactionReport::default()
    };
    let mut marks = visible.marks;
    marks.mcids.extend(te.touched_mcids);
    marks.property_names.extend(te.touched_property_names);
    Ok(RedactedContent {
        content: body,
        covers,
        report,
        marks,
        fonts_cut,
    })
}

/// What is drawn after moves that single precision numbers do not hold.
fn far_off() -> Error {
    Error::Unsupported(
        "the content moves so far away and back that where it then draws cannot be told; \
         redaction is refused rather than risk leaving content"
            .to_string(),
    )
}

/// Refuse content that cannot be read without a guess (§7.8.2). The parser goes
/// on past an unknown operator, wrong operands and unreadable bytes, and other
/// readers go on differently: text would stand where the redaction does not
/// look for it, and be left in the file.
fn refuse_unreadable(content: &[u8]) -> Result<()> {
    validate_content_stream(content).map_err(|e| {
        Error::Unsupported(format!(
            "the page's content is damaged, so what it shows cannot be located with \
             certainty; redaction is refused rather than risk leaving text: {e}"
        ))
    })
}

/// Refuse content with an unfiltered inline image whose data is not the samples
/// its dictionary declares. Where such an image ends is for each reader to
/// guess (§8.9.7), and text taken here for a part of its data would be left.
fn refuse_inline_images_of_unknown_end(ops: &[Operator]) -> Result<()> {
    let has_one = ops.iter().any(|op| {
        matches!(op, Operator::InlineImage { dict, data }
            if !crate::content::parser::inline_image_data_is_its_samples(dict, data))
    });
    if has_one {
        return Err(Error::Unsupported(
            "the page has an inline image whose data is not of the size it declares, so \
             where the image ends and the content goes on is uncertain; redaction is refused \
             rather than risk leaving text"
                .to_string(),
        ));
    }
    Ok(())
}

/// Content without what the document hides by default.
#[derive(Default)]
struct VisibleContent {
    operators: Vec<Operator>,
    /// Where `operators` has a text show of a hidden layer, in order. Its text
    /// is to be removed and still moves the text position.
    hidden_shows: Vec<usize>,
    /// Where `operators` ends a path that a hidden layer clips to, in order.
    hidden_clips: Vec<usize>,
    /// The marked content that hidden content was taken out of.
    marks: TouchedMarks,
}

/// Remove the content a document hides by default: marked content tagged
/// `/OC` whose property list is off, and `Do` of an XObject whose `/OC` is
/// off (ISO 32000-1:2008 §8.11.3.2, §8.11.3.3). Hidden content is the classic
/// redaction leak — invisible, and one layer toggle from visible — so the
/// default policy removes it from every page a redaction rewrites.
///
/// What a hidden layer does to the graphics state stays: "graphics state
/// parameters that persist past the end of a marked-content section shall be
/// the same whether the optional content is visible or not" (§8.11.3.2). The
/// text after it would otherwise be looked for, and left, in another place.
fn strip_hidden_optional_content(
    ops: Vec<Operator>,
    resources: &dyn FontMetrics,
) -> VisibleContent {
    let count = ops.len();
    let mut strip = LayerStrip::default();
    for op in ops {
        if strip.layer.is_some() {
            strip.add_hidden(op);
            continue;
        }
        match &op {
            Operator::BeginMarkedContentDict { tag, properties }
                if tag == "OC"
                    && properties
                        .as_name()
                        .is_some_and(|n| resources.property_is_hidden(n)) =>
            {
                strip.layer = Some(HiddenLayer::default());
            },
            Operator::Do { name } if resources.xobject_is_hidden(name) => strip.touch_open_marks(),
            _ => strip.add_visible(op),
        }
    }
    let content = strip.finish();
    let left_out = count - content.operators.len();
    if left_out > 0 {
        log::debug!("redaction: {left_out} operator(s) of hidden optional content left out");
    }
    content
}

/// What an operator is to [`LayerStrip`].
#[derive(Clone, Copy, PartialEq)]
enum Role {
    Shown,
    HiddenShow,
    HiddenPath,
    HiddenClip,
    LeftOut,
}

/// A hidden marked-content sequence that is open.
#[derive(Default)]
struct HiddenLayer {
    /// How many sequences are open in it.
    depth: usize,
    /// Where each `q` of the layer stands in the operators.
    saves: Vec<usize>,
}

/// Takes the hidden layers out of a content stream.
#[derive(Default)]
struct LayerStrip {
    operators: Vec<Operator>,
    /// What each of `operators` is.
    roles: Vec<Role>,
    layer: Option<HiddenLayer>,
    /// Where the path under construction stands in `operators`.
    path: Vec<usize>,
    /// How much of `path`, from its start, is known to have no hidden part.
    shown_of_path: usize,
    /// Where the visible sequences that are open begin in `operators`.
    open_marks: Vec<usize>,
    /// Those that lost content.
    touched: BTreeSet<usize>,
    marks: TouchedMarks,
}

impl LayerStrip {
    fn keep(&mut self, op: Operator, role: Role) {
        self.operators.push(op);
        self.roles.push(role);
    }

    /// The text that stands in for the content of the open sequences stands
    /// in for hidden content too.
    fn touch_open_marks(&mut self) {
        for &mark in self.open_marks.iter().rev() {
            if !self.touched.insert(mark) {
                break;
            }
        }
    }

    fn add_visible(&mut self, op: Operator) {
        match op {
            Operator::BeginMarkedContent { .. } | Operator::BeginMarkedContentDict { .. } => {
                self.open_marks.push(self.operators.len());
            },
            Operator::EndMarkedContent => {
                self.open_marks.pop();
            },
            _ if builds_a_path(&op) => self.path.push(self.operators.len()),
            _ if ends_a_path(&op) => return self.end_path(op, false),
            _ => {},
        }
        self.keep(op, Role::Shown);
    }

    /// Keep of `op`, which a hidden layer holds, what it does to the graphics
    /// state.
    fn add_hidden(&mut self, mut op: Operator) {
        let Some(layer) = &mut self.layer else {
            return;
        };
        match op {
            Operator::BeginMarkedContent { .. } | Operator::BeginMarkedContentDict { .. } => {
                layer.depth += 1;
                forget_replacement_text(
                    &mut op,
                    &mut self.marks.mcids,
                    &mut self.marks.property_names,
                );
            },
            Operator::EndMarkedContent if layer.depth == 0 => self.layer = None,
            Operator::EndMarkedContent => layer.depth -= 1,
            Operator::SaveState => {
                layer.saves.push(self.operators.len());
                // `q` shall not stand in a path. What the layer built of one
                // is dropped, as the `Q` can cut off the operator that ends it.
                let added = self.path.split_off(self.shown_of_path);
                self.leave_out(&added, false);
                let shown = added
                    .into_iter()
                    .filter(|&at| self.roles[at] == Role::Shown);
                self.path.extend(shown);
                self.shown_of_path = self.path.len();
                self.keep(op, Role::Shown);
            },
            Operator::RestoreState => match layer.saves.pop() {
                // Nothing from `q` to its `Q` persists.
                Some(save) => {
                    self.operators.truncate(save);
                    self.roles.truncate(save);
                    let before = self.path.partition_point(|&at| at < save);
                    self.path.truncate(before);
                    self.shown_of_path = self.shown_of_path.min(before);
                },
                None => self.keep(op, Role::Shown),
            },
            Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. } => {
                self.touch_open_marks();
                self.keep(op, Role::HiddenShow);
            },
            Operator::Do { .. }
            | Operator::PaintShading { .. }
            | Operator::InlineImage { .. }
            | Operator::MarkedContentPoint { .. }
            | Operator::MarkedContentPointDict { .. }
            | Operator::Other { .. } => self.touch_open_marks(),
            _ if builds_a_path(&op) => {
                self.path.push(self.operators.len());
                self.keep(op, Role::HiddenPath);
            },
            _ if ends_a_path(&op) => self.end_path(op, true),
            _ => self.keep(op, Role::Shown),
        }
    }

    /// End the path with `op`. What a hidden layer adds to a path, or paints of
    /// one, stays only where the path clips or is painted after the layer.
    fn end_path(&mut self, op: Operator, is_hidden: bool) {
        let mut path = std::mem::take(&mut self.path);
        self.shown_of_path = 0;
        // The `Q` of a layer cuts off `op`, but not what stands before its `q`:
        // the next path would be drawn with it.
        let save = self.layer.as_ref().and_then(|layer| layer.saves.last());
        if let Some(&save) = save {
            let inside = path.split_off(path.partition_point(|&at| at < save));
            self.leave_out(&path, true);
            path = inside;
        }
        let clips = path
            .iter()
            .any(|&at| matches!(self.operators[at], Operator::ClipNonZero | Operator::ClipEvenOdd));
        let is_of_a_layer = |&at: &usize| self.roles[at] == Role::HiddenPath;
        let has_hidden = is_hidden || path.iter().any(is_of_a_layer);
        let paints = !matches!(op, Operator::EndPath);
        if (is_hidden && paints) || (has_hidden && clips) {
            self.touch_open_marks();
        }
        let is_painted = !is_hidden && paints;
        if !clips && !is_painted {
            self.leave_out(&path, is_hidden);
        }
        let role = if clips && has_hidden {
            Role::HiddenClip
        } else {
            Role::Shown
        };
        if !is_hidden {
            self.keep(op, role);
        } else if clips {
            self.keep(Operator::EndPath, role);
        }
    }

    /// Leave out what hidden layers added to `path`, or `all` of it.
    fn leave_out(&mut self, path: &[usize], all: bool) {
        for &at in path {
            if all || self.roles[at] == Role::HiddenPath {
                self.roles[at] = Role::LeftOut;
            }
        }
    }

    fn finish(mut self) -> VisibleContent {
        // A path that nothing ends is not painted.
        let path = std::mem::take(&mut self.path);
        self.leave_out(&path, false);
        let mut marks = self.marks;
        for &mark in &self.touched {
            forget_replacement_text(
                &mut self.operators[mark],
                &mut marks.mcids,
                &mut marks.property_names,
            );
        }
        let mut content = VisibleContent {
            operators: Vec::with_capacity(self.operators.len()),
            marks,
            ..VisibleContent::default()
        };
        for (op, role) in self.operators.into_iter().zip(self.roles) {
            let at = content.operators.len();
            match role {
                Role::LeftOut => continue,
                Role::HiddenShow => content.hidden_shows.push(at),
                Role::HiddenClip => content.hidden_clips.push(at),
                Role::Shown | Role::HiddenPath => {},
            }
            content.operators.push(op);
        }
        content
    }
}

fn builds_a_path(op: &Operator) -> bool {
    matches!(
        op,
        Operator::MoveTo { .. }
            | Operator::LineTo { .. }
            | Operator::CurveTo { .. }
            | Operator::CurveToV { .. }
            | Operator::CurveToY { .. }
            | Operator::ClosePath
            | Operator::Rectangle { .. }
            | Operator::ClipNonZero
            | Operator::ClipEvenOdd
    )
}

fn ends_a_path(op: &Operator) -> bool {
    matches!(
        op,
        Operator::Stroke
            | Operator::Fill
            | Operator::FillEvenOdd
            | Operator::CloseAndStroke
            | Operator::CloseFillStroke
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStrokeEvenOdd
            | Operator::EndPath
    )
}

/// What a redaction region covers that this engine cannot destructively remove.
///
/// The text path prunes glyphs, and `redact_text_stream` already refuses rather
/// than half-remove composite-font text. Images and painted paths had no such
/// treatment and no refusal: `apply_redactions_destructive` returned `Ok` while
/// a JPEG photo and letters drawn as filled outlines stayed in the file
/// verbatim. `image_prune::classify_image_placement` — which decides
/// Keep / DeleteFull / Overwrite for exactly this — had no caller at all.
///
/// `AGENTS.md` rule 6 is explicit that a silent plausible-but-wrong result is
/// the thing to avoid, and this is the library's most consequential surface.
/// The reporter put it best: success with the secret still in the file is the
/// bad case. Until the samples and the geometry can actually be destroyed, name
/// what could not be removed and refuse.
///
/// Scoped to what the region actually covers: a page carrying a photo somewhere
/// else stays redactable, which a blanket refusal would not allow.
#[derive(Debug, Default)]
struct UnwipedContent {
    /// Something other than text was moved so far that it may be in a region all the same.
    is_far_off: bool,
    /// Image XObjects drawn by `Do`, and inline images, whose placement meets
    /// a region.
    images: Vec<String>,
    /// Form XObjects whose `/BBox` under `/Matrix` and the CTM meets a
    /// region: their content stream is not rewritten, so whatever they draw
    /// there stays. An XObject the resources do not describe is counted here
    /// too, since where it paints cannot be shown to miss the region.
    forms: Vec<String>,
    /// Painted paths (fill or stroke) whose geometry meets a region.
    paths: usize,
    /// Shadings painted by `sh` over an area that meets a region.
    shadings: usize,
    /// Clips that a hidden layer leaves in force, each with an outline in a
    /// region that is not a box. It can be that of hidden letters.
    hidden_clips: usize,
}

impl UnwipedContent {
    fn is_empty(&self) -> bool {
        self.images.is_empty()
            && self.forms.is_empty()
            && self.paths == 0
            && self.shadings == 0
            && self.hidden_clips == 0
    }

    /// The message the caller sees, naming what survived.
    fn describe(&self) -> String {
        let mut parts = Vec::new();
        if !self.images.is_empty() {
            parts.push(format!(
                "{} image{} ({})",
                self.images.len(),
                if self.images.len() == 1 { "" } else { "s" },
                self.images.join(", ")
            ));
        }
        if !self.forms.is_empty() {
            parts.push(format!(
                "{} form XObject{} ({})",
                self.forms.len(),
                if self.forms.len() == 1 { "" } else { "s" },
                self.forms.join(", ")
            ));
        }
        if self.paths > 0 {
            parts.push(format!(
                "{} painted path{}",
                self.paths,
                if self.paths == 1 { "" } else { "s" }
            ));
        }
        if self.shadings > 0 {
            parts.push(format!(
                "{} shading{}",
                self.shadings,
                if self.shadings == 1 { "" } else { "s" }
            ));
        }
        if self.hidden_clips > 0 {
            parts.push(format!(
                "{} clipping path{} of a hidden layer",
                self.hidden_clips,
                if self.hidden_clips == 1 { "" } else { "s" }
            ));
        }
        format!(
            "destructive redaction cannot remove {} inside the redaction \
             region; refusing rather than reporting success with the content \
             still in the file",
            parts.join(" and ")
        )
    }
}

/// Walk the content stream tracking the CTM, and report anything a region
/// covers that the engine will not remove.
fn find_unwiped_content(
    (content, wholes): (&VisibleContent, Wholes),
    regions: &RegionSet,
    min_padding: f32,
    resources: &dyn FontMetrics,
) -> UnwipedContent {
    let mut found = UnwipedContent::default();
    let mut ctm = Matrix::identity();
    // Saved with the CTM: whether the fill can carry content of its own,
    // whether a soft mask is in force, the clipping area's device box
    // (None: the clip is the whole page), whether the clip has a shape
    // other than a box, and the pen.
    let mut stack: Vec<((Matrix, KnownMatrix), bool, bool, Option<Area>, bool, Pen)> = Vec::new();
    let mut known_ctm = KnownMatrix::identity();
    let mut stray = PathStray::default();
    let all_regions = regions
        .regions
        .iter()
        .map(|region| {
            let [x0, y0, x1, y1] = region.bbox;
            Area { x0, y0, x1, y1 }.grown(region.effective_padding(min_padding))
        })
        .reduce(|a, b| Area {
            x0: a.x0.min(b.x0),
            y0: a.y0.min(b.y0),
            x1: a.x1.max(b.x1),
            y1: a.y1.max(b.y1),
        })
        .unwrap_or(Area {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
        });
    let mut pen = Pen::default();
    // `scn` with a pattern name makes the fill a pattern (§8.7.3.1). A
    // tiling pattern's cell is content of its own, and so is a shading that
    // is not a smooth blend, so a rectangle filled with either is no uniform
    // cover. Any other fill colour operator sets a colour.
    let mut fill_carries_content = false;
    // A soft mask (§11.6.5.2) shapes what a paint leaves on the page by the
    // mask's own content: a rectangle painted through it is no uniform cover.
    let mut soft_mask = false;
    let mut clip: Option<Area> = None;
    // Whatever is painted through such a clip shows the clip's outline, which
    // can be that of letters.
    let mut clip_has_shape = false;
    // A `W`/`W*` takes effect after the painting operator that ends its path
    // (§8.5.4).
    let mut clip_pending = false;
    // Every construction operator's points are mapped through the CTM in force
    // when they are given, which is what the painting operator later covers.
    let mut path = DevicePath::default();
    let to_device = |ctm: &Matrix, x: f32, y: f32| {
        let p = ctm.transform_point(x, y);
        (p.x, p.y)
    };

    for (index, op) in content.operators.iter().enumerate() {
        if content.hidden_clips.binary_search(&index).is_ok()
            && !path.is_empty()
            && !path.is_upright_box()
            && paints_in_a_region(Area::around(path.points()), None, regions, min_padding)
        {
            found.hidden_clips += 1;
        }
        found.is_far_off |= match op {
            Operator::Do { name } => may_draw_in_a_region(
                &resources.xobject(name),
                &ctm,
                &known_ctm,
                regions,
                min_padding,
            ),
            Operator::InlineImage { .. } => may_draw_in_a_region(
                &crate::redaction::XObjectPlacement::Image,
                &ctm,
                &known_ctm,
                regions,
                min_padding,
            ),
            _ if ends_a_path(op) => {
                let ended = std::mem::take(&mut stray);
                // A path that neither paints nor clips leaves nothing.
                (clip_pending || !matches!(op, Operator::EndPath)) && {
                    if closes_its_path(op) {
                        path.close();
                    }
                    let is_stroked =
                        !matches!(op, Operator::Fill | Operator::FillEvenOdd | Operator::EndPath);
                    let (reach, astray) = if is_stroked {
                        let width = pen.width * pen.miter_limit.max(2.0);
                        let pen_strays = known_ctm.strays_from(&ctm, width);
                        (pen.reach(&ctm, &path), farther(ended.of_any_edge, pen_strays))
                    } else {
                        (0.0, ended.of_near_edges)
                    };
                    !is_close(astray) && {
                        let reach = reach + astray as f32;
                        let painted = Area::around(path.points())
                            .filter(|_| reach.is_finite())
                            .map(|area| area.grown(reach));
                        paints_in_a_region(painted, None, regions, min_padding)
                    }
                }
            },
            _ => {
                stray.add(op, (&ctm, &known_ctm), wholes, &all_regions);
                false
            },
        };
        match op {
            Operator::SaveState => stack.push((
                (ctm, known_ctm),
                fill_carries_content,
                soft_mask,
                clip,
                clip_has_shape,
                pen,
            )),
            Operator::RestoreState => {
                if let Some((m, carries, masked, saved_clip, saved_shape, saved_pen)) = stack.pop()
                {
                    (ctm, known_ctm) = m;
                    fill_carries_content = carries;
                    soft_mask = masked;
                    clip = saved_clip;
                    clip_has_shape = saved_shape;
                    pen = saved_pen;
                }
            },
            Operator::SetFillColorN { name, .. } => {
                fill_carries_content = name
                    .as_deref()
                    .is_some_and(|n| !resources.pattern_is_smooth(n));
            },
            Operator::SetFillColor { .. }
            | Operator::SetFillColorSpace { .. }
            | Operator::SetFillGray { .. }
            | Operator::SetFillRgb { .. }
            | Operator::SetFillCmyk { .. } => fill_carries_content = false,
            Operator::SetExtGState { dict_name } => {
                if let Some(masked) = resources.ext_gstate_soft_mask(dict_name) {
                    soft_mask = masked;
                }
                pen.change(resources.ext_gstate_pen(dict_name));
            },
            Operator::SetLineWidth { width } => pen.width = *width,
            Operator::SetLineJoin { join_style } => {
                pen.is_mitered = Pen::joins_with_a_miter(f32::from(*join_style));
            },
            Operator::SetDash { array, .. } => {
                pen.is_dashed = Pen::leaves_gaps(array.iter().copied());
            },
            Operator::SetStrokeColorN { name, .. } => {
                pen.carries_content = name
                    .as_deref()
                    .is_some_and(|n| !resources.pattern_is_smooth(n));
            },
            Operator::SetStrokeColor { .. }
            | Operator::SetStrokeColorSpace { .. }
            | Operator::SetStrokeGray { .. }
            | Operator::SetStrokeRgb { .. }
            | Operator::SetStrokeCmyk { .. } => pen.carries_content = false,
            Operator::SetMiterLimit { limit } => pen.miter_limit = *limit,
            Operator::Cm { a, b, c, d, e, f } => {
                let by = Matrix {
                    a: *a,
                    b: *b,
                    c: *c,
                    d: *d,
                    e: *e,
                    f: *f,
                };
                ctm = by.multiply(&ctm);
                known_ctm = KnownMatrix::given(&by, wholes).multiply(&known_ctm);
            },
            Operator::MoveTo { x, y } => path.begin(to_device(&ctm, *x, *y)),
            Operator::LineTo { x, y } => path.go_to(to_device(&ctm, *x, *y)),
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => path
                .curve_to([(*x1, *y1), (*x2, *y2), (*x3, *y3)].map(|(x, y)| to_device(&ctm, x, y))),
            // `v` takes the current point for its first control point and `y`
            // its end for the second: both are points of the path already.
            Operator::CurveToV { x2, y2, x3, y3 } => {
                path.curve_to([(*x2, *y2), (*x3, *y3)].map(|(x, y)| to_device(&ctm, x, y)));
            },
            Operator::CurveToY { x1, y1, x3, y3 } => {
                path.curve_to([(*x1, *y1), (*x3, *y3)].map(|(x, y)| to_device(&ctm, x, y)));
            },
            Operator::ClosePath => path.close(),
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            } => {
                path.begin(to_device(&ctm, *x, *y));
                path.go_to(to_device(&ctm, *x + *width, *y));
                path.go_to(to_device(&ctm, *x + *width, *y + *height));
                path.go_to(to_device(&ctm, *x, *y + *height));
                path.close();
            },
            Operator::Stroke
            | Operator::CloseAndStroke
            | Operator::Fill
            | Operator::FillEvenOdd
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStroke
            | Operator::CloseFillStrokeEvenOdd => {
                if closes_its_path(op) {
                    path.close();
                }
                // Only a *fill* can be an opaque cover; a stroked rectangle
                // marks its outline and leaves the interior showing.
                let is_filled = !matches!(op, Operator::Stroke | Operator::CloseAndStroke);
                let is_stroked = !matches!(op, Operator::Fill | Operator::FillEvenOdd);
                let reach = if is_stroked {
                    pen.reach(&ctm, &path)
                } else {
                    0.0
                };
                let is_box = path.is_upright_box();
                let outline = Area::around(path.points()).filter(|_| reach.is_finite());
                let painted = outline.map(|b| b.grown(reach));
                let cover = outline
                    .filter(|_| is_filled && is_box && !fill_carries_content && !soft_mask)
                    .map(|b| cover_within_the_stroke(b, &pen, reach, min_padding));
                // Through a clip only what the clip lets show is painted: a
                // small box clip makes a bar of a rectangle over the page, and
                // one with a shape shows an edge anywhere.
                let is_clipped_away = painted
                    .zip(clip)
                    .is_some_and(|(painted, clip)| painted.overlap(clip).is_none());
                let within_the_clip = |area: Area| clip.map_or(Some(area), |c| area.overlap(c));
                let painted = painted.and_then(within_the_clip);
                let cover = cover.filter(|_| !clip_has_shape).and_then(within_the_clip);
                if !path.is_empty()
                    && !is_clipped_away
                    && paints_in_a_region(painted, cover, regions, min_padding)
                {
                    found.paths += 1;
                }
                if std::mem::take(&mut clip_pending) && !path.is_empty() {
                    clip = clip_to_path(clip, &path);
                    clip_has_shape |= !is_box;
                }
                path.clear();
            },
            Operator::ClipNonZero | Operator::ClipEvenOdd => clip_pending = true,
            Operator::EndPath => {
                // `n` paints nothing; it ends the path a `W` clips to.
                if std::mem::take(&mut clip_pending) && !path.is_empty() {
                    clip = clip_to_path(clip, &path);
                    clip_has_shape |= !path.is_upright_box();
                }
                path.clear();
            },
            Operator::PaintShading { name } => {
                // `sh` paints the shading over the whole clipping area
                // (§8.7.4.2). A smooth blend between colours shows nothing
                // of what it covers, where the clip is a box over the whole
                // region; any other shading can be sampled data or a picture.
                let is_cover = resources.shading_is_smooth(name) && !soft_mask && !clip_has_shape;
                // Without a clip it paints the whole page.
                let is_met = match clip {
                    None => !is_cover && !regions.regions.is_empty(),
                    Some(area) => {
                        let cover = is_cover.then_some(area);
                        paints_in_a_region(Some(area), cover, regions, min_padding)
                    },
                };
                if is_met {
                    found.shadings += 1;
                }
            },
            Operator::Do { name } => match resources.xobject(name) {
                crate::redaction::XObjectPlacement::Image => {
                    // The image occupies the unit square under the current CTM.
                    // Anything other than Keep means a region covers some of it.
                    if !matches!(
                        crate::redaction::image_prune::classify_image_placement(
                            &ctm,
                            regions,
                            min_padding
                        ),
                        crate::redaction::image_prune::ImageRedaction::Keep
                    ) {
                        found.images.push(name.clone());
                    }
                },
                crate::redaction::XObjectPlacement::Form { bbox, matrix } => {
                    let [a, b, c, d, e, f] = matrix;
                    let to_user = Matrix { a, b, c, d, e, f }.multiply(&ctm);
                    let corners: Vec<(f32, f32)> = [
                        (bbox[0], bbox[1]),
                        (bbox[2], bbox[1]),
                        (bbox[2], bbox[3]),
                        (bbox[0], bbox[3]),
                    ]
                    .iter()
                    .map(|&(x, y)| {
                        let p = to_user.transform_point(x, y);
                        (p.x, p.y)
                    })
                    .collect();
                    if paints_in_a_region(Area::around(&corners), None, regions, min_padding) {
                        found.forms.push(name.clone());
                    }
                },
                crate::redaction::XObjectPlacement::Unknown => {
                    if !regions.regions.is_empty() {
                        found.forms.push(name.clone());
                    }
                },
            },
            Operator::InlineImage { .. } => {
                // An inline image fills the unit square under the CTM, as an
                // image XObject does (§8.9.7).
                if !matches!(
                    crate::redaction::image_prune::classify_image_placement(
                        &ctm,
                        regions,
                        min_padding
                    ),
                    crate::redaction::image_prune::ImageRedaction::Keep
                ) {
                    found.images.push("inline image".to_string());
                }
            },
            _ => {},
        }
    }
    found
}

/// Whether `op` closes the path that it paints.
fn closes_its_path(op: &Operator) -> bool {
    matches!(
        op,
        Operator::CloseAndStroke | Operator::CloseFillStroke | Operator::CloseFillStrokeEvenOdd
    )
}

/// Whether what an operator draws in the matrix `ctm` may be elsewhere than that says, and in
/// a region.
fn may_draw_in_a_region(
    drawn: &crate::redaction::XObjectPlacement,
    ctm: &Matrix,
    known_ctm: &KnownMatrix,
    regions: &RegionSet,
    min_padding: f32,
) -> bool {
    let (sides, found, known) = match *drawn {
        crate::redaction::XObjectPlacement::Form { bbox, matrix } => {
            let [a, b, c, d, e, f] = matrix;
            let form = Matrix { a, b, c, d, e, f };
            let known = KnownMatrix::given(&form, Wholes::Rounded).multiply(known_ctm);
            (bbox, form.multiply(ctm), known)
        },
        _ => ([0.0, 0.0, 1.0, 1.0], *ctm, *known_ctm),
    };
    let reach = sides
        .iter()
        .fold(0.0, |most: f32, side| most.max(side.abs()));
    let stray = known.strays_from(&found, reach);
    if is_close(stray) {
        return false;
    }
    let [x0, y0, x1, y1] = sides;
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)].map(|(x, y)| {
        let corner = found.transform_point(x, y);
        (corner.x, corner.y)
    });
    let stray = stray as f32;
    let around = Area::around(&corners)
        .filter(|_| stray.is_finite())
        .map(|area| area.grown(stray));
    paints_in_a_region(around, None, regions, min_padding)
}

/// How far the points of a path may be from where it is looked for.
#[derive(Default)]
struct PathStray {
    of_any_edge: f64,
    /// Without the edges of upright rectangles that are beyond all regions, and stay there.
    of_near_edges: f64,
}

impl PathStray {
    /// Takes in what `op` adds to the path, in the matrix as it is used and as it is known.
    fn add(
        &mut self,
        op: &Operator,
        (ctm, known_ctm): (&Matrix, &KnownMatrix),
        wholes: Wholes,
        regions: &Area,
    ) {
        let mut add = |points: &[(f32, f32)]| {
            for &(x, y) in points {
                let found = ctm.transform_point(x, y);
                let point = (Known::given(x, wholes), Known::given(y, wholes));
                let (across, up) = known_ctm.point_strays_from(point, (found.x, found.y));
                let stray = farther(across, up);
                self.of_any_edge = farther(self.of_any_edge, stray);
                self.of_near_edges = farther(self.of_near_edges, stray);
            }
        };
        match *op {
            Operator::MoveTo { x, y } | Operator::LineTo { x, y } => add(&[(x, y)]),
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => add(&[(x1, y1), (x2, y2), (x3, y3)]),
            Operator::CurveToV { x2, y2, x3, y3 } => add(&[(x2, y2), (x3, y3)]),
            Operator::CurveToY { x1, y1, x3, y3 } => add(&[(x1, y1), (x3, y3)]),
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            } => {
                let is_upright = (ctm.b == 0.0 && ctm.c == 0.0) || (ctm.a == 0.0 && ctm.d == 0.0);
                let stays_beyond = |found: f32, stray: f64, from: f32, to: f32| {
                    let found = f64::from(found);
                    is_upright && (found - stray > f64::from(to) || found + stray < f64::from(from))
                };
                let given = |value| Known::given(value, wholes);
                for (wide, high) in [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)] {
                    let found = ctm.transform_point(x + wide, y + high);
                    let point = (given(x).plus(given(wide)), given(y).plus(given(high)));
                    let (across, up) = known_ctm.point_strays_from(point, (found.x, found.y));
                    self.of_any_edge = farther(self.of_any_edge, farther(across, up));
                    if !stays_beyond(found.x, across, regions.x0, regions.x1) {
                        self.of_near_edges = farther(self.of_near_edges, across);
                    }
                    if !stays_beyond(found.y, up, regions.y0, regions.y1) {
                        self.of_near_edges = farther(self.of_near_edges, up);
                    }
                }
            },
            _ => {},
        }
    }
}

/// The clipping area after intersecting `clip` with the box of `path`, both
/// in device space. A path with no finite box leaves the clip as it was, and
/// one apart from the clip leaves a single point, which over-reports what is
/// painted rather than under-reports.
fn clip_to_path(clip: Option<Area>, path: &DevicePath) -> Option<Area> {
    let Some(area) = Area::around(path.points()) else {
        return clip;
    };
    let Some(clip) = clip else {
        return Some(area);
    };
    let (x, y) = (clip.x0.max(area.x0), clip.y0.max(area.y0));
    let point = Area {
        x0: x,
        y0: y,
        x1: x,
        y1: y,
    };
    Some(clip.overlap(area).unwrap_or(point))
}

/// Whether what is painted in `painted` marks any point inside a padded
/// region's box. A region that `cover` holds whole does not count: a uniform
/// fill hides everything inside it and encodes nothing about it, and all that
/// can be read off it is where its own edges are, which are outside. This is
/// what makes redacting an already-redacted page work: the overlay drawn by
/// the previous pass is exactly that.
///
/// The box is the conservative test: a shape whose box meets the region may or
/// may not mark pixels inside it, and over-reporting costs a refusal while
/// under-reporting costs a leak. For the same reason `None`, a box that is not
/// known, meets every region.
fn paints_in_a_region(
    painted: Option<Area>,
    cover: Option<Area>,
    regions: &RegionSet,
    min_padding: f32,
) -> bool {
    let Some(regions) = regions.looked_at() else {
        return true;
    };
    regions.iter().any(|region| {
        let [x0, y0, x1, y1] = region.bbox;
        let bare = Area { x0, y0, x1, y1 };
        let padded = bare.grown(region.effective_padding(min_padding));
        painted.is_none_or(|painted| painted.meets(padded))
            && !cover.is_some_and(|cover| cover.covers(bare))
    })
}

/// The part of the box `fill`, painted with one colour, that no stroke of
/// `pen` on its edge shows in. `reach` is how far that stroke paints. One in a
/// single colour without gaps frames the box, and may be as wide as a region's
/// edge is uncertain; dashes and patterns are content.
fn cover_within_the_stroke(fill: Area, pen: &Pen, reach: f32, min_padding: f32) -> Area {
    /// What a product of matrices adds to a width as large as the padding.
    const PADDING_ROUNDING: f32 = 1e-4;
    let is_plain = !pen.is_dashed && !pen.carries_content;
    if !is_plain {
        // The thinnest line still marks a pixel at the edge (§8.4.3.2).
        fill.grown(-reach.max(DEFAULT_EDGE_PADDING))
    } else if reach <= min_padding + PADDING_ROUNDING {
        fill
    } else {
        fill.grown(-reach)
    }
}

#[cfg(test)]
#[path = "_tests/engine__tests.rs"]
mod tests;
