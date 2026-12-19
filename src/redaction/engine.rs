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

use super::options::{RedactionOptions, RedactionReport};
use super::overlay::region_overlay_ops;
use super::region::RegionSet;
use super::serialize::serialize_operator;
use super::text_engine::{redact_text_stream, FontMetrics, GLYPH_ENVELOPE, MAX_DECLARED_EXTENT};
use crate::content::parser::parse_content_stream;
use crate::content::{Matrix, Operator};
use crate::error::{Error, Result};
use crate::fonts::{Encoding, FontInfo};
use crate::geometry::Rect;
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
                && d.get("Shading").is_some_and(&smooth)
            {
                out.smooth_patterns.insert(name);
            }
        }
        for (name, gs) in entries("ExtGState") {
            let Some(d) = dict_of(&gs) else { continue };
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
            fi.subtype == "Type0" && matches!(fi.encoding, Encoding::Identity) && fi.wmode == 0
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

    fn ext_gstate_soft_mask(&self, name: &str) -> Option<bool> {
        self.paints.soft_masks.get(name).copied()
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
            Some(fi) => fi.subtype != "Type0",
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
    redact_content_stream_with_marks(content, regions, opts, fonts).map(|(b, r, _)| (b, r))
}

/// The marked content a redaction reached, for the caller to scrub outside
/// the stream: the structure elements owning these `/MCID`s, and the named
/// `/Properties` resources.
#[derive(Debug, Clone, Default)]
pub(crate) struct TouchedMarks {
    pub mcids: Vec<i64>,
    pub property_names: Vec<String>,
    /// Object numbers of annotations the redaction leaves out: the
    /// structure elements that refer to them (`/OBJR`, §14.7.4.3) carry
    /// replacement text for what they showed.
    pub objects: Vec<u32>,
}

/// As [`redact_content_stream`], also returning the marked content it reached.
pub(crate) fn redact_content_stream_with_marks(
    content: &[u8],
    regions: &RegionSet,
    opts: &RedactionOptions,
    fonts: &dyn FontMetrics,
) -> Result<(Vec<u8>, RedactionReport, TouchedMarks)> {
    let mut ops = parse_content_stream(content)?;
    let mut hidden_removed = 0usize;
    if opts.optional_content != crate::redaction::OcgPolicy::Keep {
        (ops, hidden_removed) = strip_hidden_optional_content(ops, fonts);
    }
    let te = redact_text_stream(&ops, regions, opts.edge_padding, fonts);

    if te.unsupported_font {
        return Err(Error::Unsupported(
            "destructive text redaction of composite/Type0 font content is not yet \
             supported; refusing rather than risk leaving recoverable text"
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
    let unwiped = find_unwiped_content(&ops, regions, opts.edge_padding, fonts);
    if !unwiped.is_empty() {
        return Err(Error::Unsupported(unwiped.describe()));
    }

    // Wrap the pruned body in its own outer q/Q. A content stream is under
    // no obligation to leave the CTM at identity at end-of-stream (a
    // trailing, unmatched `cm` — e.g. a Y-flip with no closing `Q` — is
    // legal and common). Without this wrapper the overlay ops below, which
    // draw in the region's absolute page-space coordinates, would inherit
    // whatever CTM the pruned content left active and land in the wrong
    // place. `q` at the very start of the stream saves the stream's
    // original (identity) CTM; the matching `Q` restores it before any
    // overlay is drawn, regardless of what the pruned operators did to the
    // CTM in between. Same fix shape qpdf uses for the identical hazard.
    let mut body = Vec::with_capacity(content.len());
    body.extend_from_slice(b"q\n");
    for op in &te.operators {
        serialize_operator(&mut body, op);
    }
    body.extend_from_slice(b"Q\n");

    for region in &regions.regions {
        body.extend_from_slice(&region_overlay_ops(region, opts));
    }

    let report = RedactionReport {
        regions: regions.len(),
        glyphs_removed: te.glyphs_removed,
        annotations_removed: 0,
        fonts_scrubbed: 0,
        bytes_removed: te.bytes_removed,
        ..RedactionReport::default()
    };
    if hidden_removed > 0 {
        log::debug!("redaction: {hidden_removed} hidden optional-content operator(s) removed");
    }
    let marks = TouchedMarks {
        mcids: te.touched_mcids,
        property_names: te.touched_property_names,
        objects: Vec::new(),
    };
    Ok((body, report, marks))
}

/// Remove the content a document hides by default: marked content tagged
/// `/OC` whose property list is off, and `Do` of an XObject whose `/OC` is
/// off (ISO 32000-1:2008 §8.11.3.2, §8.11.3.3). Hidden content is the classic
/// redaction leak — invisible, and one layer toggle from visible — so the
/// default policy removes it from every page a redaction rewrites. Returns
/// the kept operators and the number removed.
fn strip_hidden_optional_content(
    ops: Vec<Operator>,
    resources: &dyn FontMetrics,
) -> (Vec<Operator>, usize) {
    let mut kept = Vec::with_capacity(ops.len());
    let mut removed = 0usize;
    // Depth of marked-content nesting inside a hidden span; 0 = not hiding.
    let mut hiding = 0usize;
    for op in ops {
        if hiding > 0 {
            match &op {
                Operator::BeginMarkedContent { .. } | Operator::BeginMarkedContentDict { .. } => {
                    hiding += 1
                },
                Operator::EndMarkedContent => hiding -= 1,
                _ => {},
            }
            removed += 1;
            continue;
        }
        match &op {
            Operator::BeginMarkedContentDict { tag, properties }
                if tag == "OC"
                    && properties
                        .as_name()
                        .is_some_and(|n| resources.property_is_hidden(n)) =>
            {
                hiding = 1;
                removed += 1;
                continue;
            },
            Operator::Do { name } if resources.xobject_is_hidden(name) => {
                removed += 1;
                continue;
            },
            _ => {},
        }
        kept.push(op);
    }
    (kept, removed)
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
}

impl UnwipedContent {
    fn is_empty(&self) -> bool {
        self.images.is_empty() && self.forms.is_empty() && self.paths == 0 && self.shadings == 0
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
    ops: &[Operator],
    regions: &RegionSet,
    min_padding: f32,
    resources: &dyn FontMetrics,
) -> UnwipedContent {
    let mut found = UnwipedContent::default();
    let mut ctm = Matrix::identity();
    // Saved with the CTM: whether the fill can carry content of its own,
    // whether a soft mask is in force, and the clipping area's device box
    // (None: the clip is the whole page).
    let mut stack: Vec<(Matrix, bool, bool, Option<Rect>)> = Vec::new();
    // `scn` with a pattern name makes the fill a pattern (§8.7.3.1). A
    // tiling pattern's cell is content of its own, and so is a shading that
    // is not a smooth blend, so a rectangle filled with either is no uniform
    // cover. Any other fill colour operator sets a colour.
    let mut fill_carries_content = false;
    // A soft mask (§11.6.5.2) shapes what a paint leaves on the page by the
    // mask's own content: a rectangle painted through it is no uniform cover.
    let mut soft_mask = false;
    let mut clip: Option<Rect> = None;
    // A `W`/`W*` takes effect after the painting operator that ends its path
    // (§8.5.4).
    let mut clip_pending = false;
    // Current path, in device space: every construction operator's points are
    // mapped through the CTM in force when they are given, which is what the
    // painting operator later covers.
    let mut path: Vec<(f32, f32)> = Vec::new();
    let mut cur = (0.0f32, 0.0f32);
    // A path made of exactly one `re` and nothing else. Filled, that is a
    // uniform block: whatever it covers, it covers with a single colour, so it
    // carries no information from inside the region. The redaction overlay this
    // engine draws is exactly that shape, which is why a second redaction pass
    // over an already-redacted page must not treat it as content it failed to
    // remove.
    let mut path_is_single_rect = false;
    let mut path_segments = 0usize;

    let push = |path: &mut Vec<(f32, f32)>, ctm: &Matrix, x: f32, y: f32| {
        let p = ctm.transform_point(x, y);
        path.push((p.x, p.y));
    };

    for op in ops {
        match op {
            Operator::SaveState => stack.push((ctm, fill_carries_content, soft_mask, clip)),
            Operator::RestoreState => {
                if let Some((m, carries, masked, saved_clip)) = stack.pop() {
                    ctm = m;
                    fill_carries_content = carries;
                    soft_mask = masked;
                    clip = saved_clip;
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
            },
            Operator::Cm { a, b, c, d, e, f } => {
                ctm = Matrix {
                    a: *a,
                    b: *b,
                    c: *c,
                    d: *d,
                    e: *e,
                    f: *f,
                }
                .multiply(&ctm);
            },
            Operator::MoveTo { x, y } => {
                cur = (*x, *y);
                path_segments += 1;
                push(&mut path, &ctm, *x, *y);
            },
            Operator::LineTo { x, y } => {
                cur = (*x, *y);
                path_segments += 1;
                push(&mut path, &ctm, *x, *y);
            },
            Operator::CurveTo {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => {
                // The control points bound the curve, so the hull of all three
                // is a conservative cover — never smaller than the true curve.
                for (x, y) in [(*x1, *y1), (*x2, *y2), (*x3, *y3)] {
                    push(&mut path, &ctm, x, y);
                }
                cur = (*x3, *y3);
            },
            Operator::CurveToV { x2, y2, x3, y3 } => {
                for (x, y) in [(cur.0, cur.1), (*x2, *y2), (*x3, *y3)] {
                    push(&mut path, &ctm, x, y);
                }
                cur = (*x3, *y3);
            },
            Operator::CurveToY { x1, y1, x3, y3 } => {
                for (x, y) in [(*x1, *y1), (*x3, *y3)] {
                    push(&mut path, &ctm, x, y);
                }
                cur = (*x3, *y3);
            },
            Operator::Rectangle {
                x,
                y,
                width,
                height,
            } => {
                for (px, py) in [
                    (*x, *y),
                    (*x + *width, *y),
                    (*x + *width, *y + *height),
                    (*x, *y + *height),
                ] {
                    push(&mut path, &ctm, px, py);
                }
                cur = (*x, *y);
                path_is_single_rect = path_segments == 0;
                path_segments += 1;
            },
            Operator::Stroke
            | Operator::CloseAndStroke
            | Operator::Fill
            | Operator::FillEvenOdd
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStroke
            | Operator::CloseFillStrokeEvenOdd => {
                // Only a *fill* can be an opaque cover; a stroked rectangle
                // marks its outline and leaves the interior showing.
                let filled = matches!(
                    op,
                    Operator::Fill
                        | Operator::FillEvenOdd
                        | Operator::FillStroke
                        | Operator::FillStrokeEvenOdd
                        | Operator::CloseFillStroke
                        | Operator::CloseFillStrokeEvenOdd
                );
                let is_cover = filled && path_is_single_rect && !fill_carries_content && !soft_mask;
                if path_meets_a_region(&path, regions, min_padding, is_cover) {
                    found.paths += 1;
                }
                if std::mem::take(&mut clip_pending) {
                    clip = clip_to_path(clip, &path);
                }
                path.clear();
                path_is_single_rect = false;
                path_segments = 0;
            },
            Operator::ClipNonZero | Operator::ClipEvenOdd => clip_pending = true,
            Operator::EndPath => {
                // `n` paints nothing; it ends the path a `W` clips to.
                if std::mem::take(&mut clip_pending) {
                    clip = clip_to_path(clip, &path);
                }
                path.clear();
                path_is_single_rect = false;
                path_segments = 0;
            },
            Operator::PaintShading { name } => {
                // `sh` paints the shading over the whole clipping area
                // (§8.7.4.2). A smooth blend between colours shows nothing
                // of what it covers; any other shading can be sampled data
                // or a picture, and meets a region when the clip does.
                let meets = (soft_mask || !resources.shading_is_smooth(name))
                    && match clip {
                        None => !regions.regions.is_empty(),
                        Some(c) => path_meets_a_region(
                            &[(c.left(), c.top()), (c.right(), c.bottom())],
                            regions,
                            min_padding,
                            false,
                        ),
                    };
                if meets {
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
                    if path_meets_a_region(&corners, regions, min_padding, false) {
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

/// The clipping area after intersecting `clip` with the box of `path`, both
/// in device space. A path with no finite box leaves the clip as it was,
/// which over-reports what a shading may paint rather than under-reports.
fn clip_to_path(clip: Option<Rect>, path: &[(f32, f32)]) -> Option<Rect> {
    let x0 = path.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
    let x1 = path.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let y0 = path.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    let y1 = path.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
        return clip;
    }
    let b = Rect::from_points(x0, y0, x1, y1);
    Some(match clip {
        None => b,
        Some(c) => {
            let (l, t) = (c.left().max(b.left()), c.top().max(b.top()));
            let (r, btm) = (c.right().min(b.right()), c.bottom().min(b.bottom()));
            Rect::from_points(l, t, r.max(l), btm.max(t))
        },
    })
}

/// Does any point of `path` fall inside a padded region's box?
///
/// The bounding box of the path is the conservative test: a path whose box
/// meets the region may or may not mark pixels inside it, and over-reporting
/// costs a refusal while under-reporting costs a leak.
fn path_meets_a_region(
    path: &[(f32, f32)],
    regions: &RegionSet,
    min_padding: f32,
    is_opaque_cover: bool,
) -> bool {
    if path.is_empty() {
        return false;
    }
    let x0 = path.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
    let x1 = path.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let y0 = path.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    let y1 = path.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    if !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
        // A non-finite path cannot be shown not to overlap; treat it as
        // covered rather than assume it is safe.
        return true;
    }
    let bbox = Rect::from_points(x0, y0, x1, y1);
    regions.regions.iter().any(|r| {
        if !r.padded_rect(min_padding).intersects(&bbox) {
            return false;
        }
        // A uniform fill that covers the whole region hides everything inside
        // it and encodes nothing about it: the only thing recoverable from the
        // path is where the rectangle's own edges are, and those are outside.
        // This is what makes redacting an already-redacted page work — the
        // overlay drawn by the previous pass is exactly this shape.
        // `Rect::top()` is the smaller y here and `bottom()` the larger, since
        // `from_points` normalises to a min corner with positive extents.
        if is_opaque_cover
            && bbox.left() <= r.bbox[0]
            && bbox.top() <= r.bbox[1]
            && bbox.right() >= r.bbox[2]
            && bbox.bottom() >= r.bbox[3]
        {
            return false;
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::redaction::region::RedactionRegion;

    /// 10-unit-wide simple font (so a `BT 1 0 0 1 X Y Tm` places glyph i
    /// at page x = X + 10·i for size 10... here width 500/1000·10 = 5pt).
    struct Stub;
    impl FontMetrics for Stub {
        fn width(&self, _f: &str, _c: u32) -> f32 {
            500.0
        }
    }

    /// §7.1 oracle (simplest form): the secret bytes must not appear
    /// anywhere in the (uncompressed) output content stream.
    fn assert_absent(out: &[u8], secret: &[u8]) {
        assert!(
            out.windows(secret.len()).all(|w| w != secret),
            "secret {:?} still present in redacted output: {:?}",
            String::from_utf8_lossy(secret),
            String::from_utf8_lossy(out)
        );
    }

    fn one_region(x0: f32, y0: f32, x1: f32, y1: f32) -> RegionSet {
        let mut rs = RegionSet::new(0);
        rs.push(RedactionRegion::from_rect(x0, y0, x1, y1, Some([0.0, 0.0, 0.0])));
        rs
    }

    const SECRET_DOC: &[u8] = b"BT\n/F1 10 Tf\n1 0 0 1 100 700 Tm\n(TOPSECRET) Tj\nET\n";

    #[test]
    fn secret_fully_in_region_is_removed_and_overlaid() {
        // "TOPSECRET" 9 glyphs ×5pt from x=100 → 100..145 at y≈700.
        let regions = one_region(90.0, 695.0, 160.0, 715.0);
        let (out, report) =
            redact_content_stream(SECRET_DOC, &regions, &RedactionOptions::default(), &Stub)
                .unwrap();
        assert_absent(&out, b"TOPSECRET");
        assert_absent(&out, b"SECRET");
        assert_eq!(report.glyphs_removed, 9);
        assert_eq!(report.regions, 1);
        assert!(report.bytes_removed > 0);
        // An opaque overlay block is present (G7): the overlay emits
        // `q\n<r> <g> <b> rg\n<x> <y> <w> <h> re\nf\nQ\n`.
        let s = String::from_utf8_lossy(&out);
        assert!(
            s.contains("rg\n") && s.contains(" re\n") && s.contains("\nf\n"),
            "overlay missing in: {s}"
        );
    }

    #[test]
    fn public_text_outside_region_survives_verbatim() {
        let doc = b"BT\n/F1 10 Tf\n1 0 0 1 100 700 Tm\n(PUBLIC) Tj\nET\n";
        let regions = one_region(0.0, 0.0, 5.0, 5.0); // far away
        let (out, report) =
            redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).unwrap();
        assert_eq!(report.glyphs_removed, 0);
        assert!(
            out.windows(6).any(|w| w == b"PUBLIC"),
            "public text must survive: {}",
            String::from_utf8_lossy(&out)
        );
    }

    #[test]
    fn straddling_secret_partially_removed_public_kept() {
        // "PUBSECRET": region from x≈124.5 onward removes "SECRET",
        // keeps "PUB". Glyph i at x = 100 + 5i: P100 U105 B110 S115…
        let doc = b"BT\n/F1 10 Tf\n1 0 0 1 100 700 Tm\n(PUBSECRET) Tj\nET\n";
        let regions = one_region(120.0, 695.0, 400.0, 715.0);
        let (out, report) =
            redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).unwrap();
        assert_absent(&out, b"SECRET");
        assert!(report.glyphs_removed >= 6);
        assert!(
            out.windows(3).any(|w| w == b"PUB"),
            "public prefix must survive: {}",
            String::from_utf8_lossy(&out)
        );
    }

    #[test]
    fn composite_font_is_refused_not_under_redacted() {
        struct Composite;
        impl FontMetrics for Composite {
            fn width(&self, _f: &str, _c: u32) -> f32 {
                500.0
            }
            fn is_simple(&self, _f: &str) -> bool {
                false
            }
        }
        let regions = one_region(0.0, 0.0, 1000.0, 1000.0);
        let err =
            redact_content_stream(SECRET_DOC, &regions, &RedactionOptions::default(), &Composite)
                .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "expected refusal, got {err:?}");
    }

    #[test]
    fn no_regions_keeps_content_and_draws_nothing() {
        let (out, report) = redact_content_stream(
            SECRET_DOC,
            &RegionSet::new(0),
            &RedactionOptions::default(),
            &Stub,
        )
        .unwrap();
        assert_eq!(report.glyphs_removed, 0);
        assert_eq!(report.regions, 0);
        // Nothing redacted, no overlay; the text is intact.
        assert!(out.windows(9).any(|w| w == b"TOPSECRET"));
    }

    #[test]
    fn malformed_stream_is_a_clean_error_not_a_panic() {
        // parse_content_stream is tolerant; ensure no panic and that if
        // it does parse, an empty/garbage stream yields no secret.
        let regions = one_region(0.0, 0.0, 1000.0, 1000.0);
        let _ = redact_content_stream(
            b"q Q (unbalanced",
            &regions,
            &RedactionOptions::default(),
            &Stub,
        );
        let _ = redact_content_stream(b"", &regions, &RedactionOptions::default(), &Stub);
    }

    #[test]
    fn pruned_body_wrapped_in_own_q_before_overlay() {
        // A trailing, unmatched `cm` (e.g. a Y-flip a producer applies once
        // and never restores — legal per ISO 32000-1: the CTM is not
        // required to be identity at end-of-stream) must not leak into the
        // overlay, which draws in the region's absolute page-space
        // coordinates. The pruned body must be wrapped in its own `q`/`Q`
        // so the overlay always starts from the stream's original CTM.
        let doc = b"1 0 0 -1 0 792 cm\n";
        let regions = one_region(90.0, 695.0, 160.0, 715.0);
        let (out, _report) =
            redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).unwrap();

        let s = String::from_utf8_lossy(&out);
        assert!(s.starts_with("q\n"), "pruned body must open with q: {s}");
        let wrapper_q_close = s
            .find("Q\n")
            .expect("closing Q for the pruned-body wrapper");
        let overlay_rg = s.find("rg\n").expect("overlay rg op");
        assert!(
            wrapper_q_close < overlay_rg,
            "the wrapper Q must close (restoring the original CTM) before the \
             overlay starts drawing: {s}"
        );
    }

    fn redacts(doc: &[u8]) -> bool {
        let regions = one_region(100.0, 100.0, 150.0, 150.0);
        redact_content_stream(doc, &regions, &RedactionOptions::default(), &Stub).is_ok()
    }

    /// A rectangle filled with a colour covers a region with nothing of it;
    /// filled with a pattern, its cell is content the engine does not
    /// remove, so the redaction is refused.
    #[test]
    fn test_a_pattern_filled_cover_is_not_a_plain_cover() {
        assert!(redacts(b"0 g 0 0 300 300 re f\n"));
        assert!(!redacts(b"/Pattern cs /P0 scn 0 0 300 300 re f\n"));
        assert!(
            redacts(b"q /Pattern cs /P0 scn Q 0 0 300 300 re f\n"),
            "the pattern ends with Q"
        );
        assert!(redacts(b"/Pattern cs /P0 scn 0 g 0 0 300 300 re f\n"), "a colour replaces it");
    }

    /// `sh` paints the clipping area: refused when that area meets a region,
    /// kept when the clip keeps it away.
    #[test]
    fn test_a_shading_is_checked_against_its_clipping_area() {
        assert!(!redacts(b"/Sh0 sh\n"), "unclipped, it paints the page");
        assert!(!redacts(b"q 0 0 300 300 re W n /Sh0 sh Q\n"));
        assert!(redacts(b"q 400 400 50 50 re W n /Sh0 sh Q\n"));
        assert!(!redacts(b"q 400 400 50 50 re W n Q /Sh0 sh\n"), "the clip ends with Q");
    }

    /// A path that both clips and paints (`W f`) is still checked as paint.
    #[test]
    fn test_a_clipping_path_that_is_also_filled_is_checked() {
        assert!(!redacts(b"100 100 m 140 140 l 100 140 l h W f\n"));
        assert!(redacts(b"100 100 m 140 140 l 100 140 l h W n\n"), "a clip alone marks nothing");
    }

    /// Resources where `Smooth` is a smooth shading, `SP` a smooth shading
    /// pattern, `GSm` sets a soft mask and `GSoff` clears it.
    struct Painted;
    impl FontMetrics for Painted {
        fn width(&self, _f: &str, _c: u32) -> f32 {
            500.0
        }
        fn shading_is_smooth(&self, name: &str) -> bool {
            name == "Smooth"
        }
        fn pattern_is_smooth(&self, name: &str) -> bool {
            name == "SP"
        }
        fn ext_gstate_soft_mask(&self, name: &str) -> Option<bool> {
            match name {
                "GSm" => Some(true),
                "GSoff" => Some(false),
                _ => None,
            }
        }
    }

    fn redacts_with(doc: &[u8], resources: &dyn FontMetrics) -> bool {
        let regions = one_region(100.0, 100.0, 150.0, 150.0);
        redact_content_stream(doc, &regions, &RedactionOptions::default(), resources).is_ok()
    }

    /// A smooth blend between colours shows nothing of what it covers; a
    /// shading that can hold a picture does.
    #[test]
    fn test_a_smooth_shading_over_a_region_is_kept() {
        assert!(redacts_with(b"/Smooth sh\n", &Painted));
        assert!(!redacts_with(b"/Sharp sh\n", &Painted));
        assert!(redacts_with(b"/Pattern cs /SP scn 0 0 300 300 re f\n", &Painted));
        assert!(!redacts_with(b"/Pattern cs /P0 scn 0 0 300 300 re f\n", &Painted));
    }

    /// A cover painted through a soft mask is shaped by the mask's content,
    /// so it is no uniform cover until the mask is cleared or restored away.
    #[test]
    fn test_a_cover_under_a_soft_mask_is_not_a_plain_cover() {
        assert!(!redacts_with(b"/GSm gs 0 g 0 0 300 300 re f\n", &Painted));
        assert!(!redacts_with(b"/GSm gs /Smooth sh\n", &Painted));
        assert!(redacts_with(b"/GSm gs /GSoff gs 0 g 0 0 300 300 re f\n", &Painted));
        assert!(redacts_with(b"q /GSm gs Q 0 g 0 0 300 300 re f\n", &Painted));
        assert!(redacts_with(b"/Other gs 0 g 0 0 300 300 re f\n", &Painted));
    }

    /// Exponential functions, alone or stitched a few at a time, make a
    /// smooth axial shading; a sampled function or a mesh does not.
    #[test]
    fn test_a_shading_is_smooth_only_with_exponential_functions() {
        let d = |pairs: &[(&str, Object)]| -> HashMap<String, Object> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect()
        };
        let exp = Object::Dictionary(d(&[("FunctionType", Object::Integer(2))]));
        let sampled = Object::Dictionary(d(&[("FunctionType", Object::Integer(0))]));
        let dict_of = |o: &Object| o.as_dict().cloned();
        let axial = |f: Object| d(&[("ShadingType", Object::Integer(2)), ("Function", f)]);
        assert!(smooth_shading(&axial(exp.clone()), &dict_of));
        assert!(!smooth_shading(&axial(sampled.clone()), &dict_of));
        let stitched = |n: usize| {
            Object::Dictionary(d(&[
                ("FunctionType", Object::Integer(3)),
                ("Functions", Object::Array(vec![exp.clone(); n])),
            ]))
        };
        assert!(smooth_shading(&axial(stitched(3)), &dict_of));
        assert!(!smooth_shading(&axial(stitched(40)), &dict_of), "a long stitching is a code");
        let mesh = d(&[
            ("ShadingType", Object::Integer(4)),
            ("Function", exp.clone()),
        ]);
        assert!(!smooth_shading(&mesh, &dict_of));
        assert!(smooth_shading(&axial(Object::Array(vec![exp.clone(), exp])), &dict_of));
    }

    /// The parsed font object 5 of a small document whose font is `body`.
    fn font_info_of(body: &str) -> Arc<FontInfo> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>",
            "<< >>",
            body,
        ];
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let doc = crate::document::PdfDocument::from_bytes(pdf).expect("fixture opens");
        let font = doc
            .load_object(crate::object::ObjectRef::new(5, 0))
            .expect("font object");
        Arc::new(FontInfo::from_dict(&font, &doc).expect("font parses"))
    }

    fn extent_of(body: &str) -> (f32, f32) {
        let fonts = HashMap::from([("F1".to_string(), font_info_of(body))]);
        FontInfoMetrics::new(fonts).ascent_descent("F1")
    }

    /// A font's declared extent only widens the glyph box: a taller or
    /// deeper extent than the envelope is taken, a smaller one is not, and
    /// Helvetica's AFM metrics, inside the envelope, leave it as it is.
    #[test]
    fn test_declared_metrics_only_widen_the_glyph_envelope() {
        let envelope = (1.0, -0.30);
        let helvetica = extent_of("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
        assert_eq!(helvetica, envelope);
        let described = |ascent: i32, descent: i32| {
            extent_of(&format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 32 /LastChar 32 \
                 /Widths [250] /FontDescriptor << /Type /FontDescriptor /FontName /Sample \
                 /Flags 32 /FontBBox [0 -300 1000 900] /ItalicAngle 0 /Ascent {ascent} \
                 /Descent {descent} /CapHeight 700 /StemV 80 >> >>"
            ))
        };
        let (a, d) = described(1200, 400);
        // A positive `/Descent` is a depth below the baseline.
        assert!((a - 1.2).abs() < 1e-4 && (d + 0.4).abs() < 1e-4, "{a} {d}");
        assert_eq!(described(1, -1), envelope, "a tiny extent does not narrow the box");
        assert_eq!(described(800, -200), envelope);
        assert_eq!(described(5000, -3000), envelope, "an implausible extent is not taken");
    }

    /// A standard 14 glyph drawn without an embedded program is inked where
    /// its AFM bounding box says; a glyph that marks nothing, a font that is
    /// not one of the fourteen, or a re-encoded one gives no extent.
    #[test]
    fn test_a_standard_14_glyph_is_inked_within_its_afm_box() {
        let ink = |body: &str, code: u32| {
            let fonts = HashMap::from([("F1".to_string(), font_info_of(body))]);
            FontInfoMetrics::new(fonts).ink_extent("F1", code)
        };
        let helvetica = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                         /Encoding /WinAnsiEncoding >>";
        // `k`: B 67 0 501 718; `g`: B 40 -220 499 538; `Aring` (197): top 931.
        // Each widened by the 0.05 em a substitute face may ink past them.
        let near = |got: Option<(f32, f32)>, want: (f32, f32)| {
            got.is_some_and(|(lo, hi)| (lo - want.0).abs() < 1e-4 && (hi - want.1).abs() < 1e-4)
        };
        assert!(near(ink(helvetica, u32::from(b'k')), (-0.05, 0.768)));
        assert!(near(ink(helvetica, u32::from(b'g')), (-0.27, 0.588)));
        assert!(near(ink(helvetica, 197), (-0.05, 0.981)));
        assert_eq!(ink(helvetica, u32::from(b' ')), None, "a space marks nothing");
        let other = "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 32 \
                     /LastChar 126 /Widths [] /Encoding /WinAnsiEncoding >>";
        assert_eq!(ink(other, u32::from(b'k')), None);
        let re_encoded = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding \
                          << /Type /Encoding /Differences [107 /Aring] >> >>";
        assert_eq!(ink(re_encoded, u32::from(b'k')), None);
    }

    /// A standard 14 font whose descriptor names a program that does not
    /// load is drawn by that program, not by the AFM metrics, so its glyphs
    /// have no ink extent and keep the envelope.
    #[test]
    fn test_a_named_program_that_does_not_load_gives_no_ink_extent() {
        let font = |program: &str| {
            font_info_of(&format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
                 /Encoding /WinAnsiEncoding /FontDescriptor << /Type /FontDescriptor \
                 /FontName /Helvetica /Flags 32 /FontBBox [-166 -225 1000 931] \
                 /ItalicAngle 0 /Ascent 718 /Descent -207 /CapHeight 718 /StemV 88 \
                 {program} >> >>"
            ))
        };
        let ink = |info| {
            let fonts = HashMap::from([("F1".to_string(), info)]);
            FontInfoMetrics::new(fonts).ink_extent("F1", u32::from(b'k'))
        };
        // Without a program the AFM box applies (widened by the substitute
        // face's margin); with one named that does not load, nothing does.
        assert!(ink(font(""))
            .is_some_and(|(lo, hi)| (lo + 0.05).abs() < 1e-4 && (hi - 0.768).abs() < 1e-4));
        assert_eq!(ink(font("/FontFile 99 0 R")), None);
        assert_eq!(ink(font("/FontFile [1 2 3]")), None);
        // A descriptor that cannot be read cannot say there is no program.
        let unreadable = font_info_of(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding /WinAnsiEncoding /FontDescriptor 99 0 R >>",
        );
        assert_eq!(ink(unreadable), None);
    }

    /// A font that states no extent keeps the generous envelope, and so
    /// does an unknown font name.
    #[test]
    fn test_a_font_without_an_extent_keeps_the_envelope() {
        let (a, d) = extent_of(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Sample /FirstChar 32 /LastChar 32 \
             /Widths [250] >>",
        );
        assert_eq!((a, d), (1.0, -0.30));
        let fonts = HashMap::new();
        assert_eq!(FontInfoMetrics::new(fonts).ascent_descent("F9"), (1.0, -0.30));
    }
}
