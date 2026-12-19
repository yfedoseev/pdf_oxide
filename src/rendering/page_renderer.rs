//! Page renderer using tiny-skia.
//!
//! This module implements the core PDF rendering logic, converting
//! PDF operators into tiny-skia drawing commands.
#![allow(
    clippy::manual_div_ceil,
    clippy::field_reassign_with_default,
    clippy::collapsible_if,
    clippy::needless_borrow,
    clippy::get_first,
    clippy::if_same_then_else,
    clippy::needless_return_with_question_mark,
    clippy::ptr_arg
)]

use crate::content::graphics_state::{GraphicsState, GraphicsStateStack, Matrix};
use crate::content::operators::Operator;
use crate::content::parser::parse_content_stream;
use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};
use crate::rendering::ext_gstate::{parse_ext_g_state_inner, ParsedExtGState};
use crate::rendering::path_rasterizer::PathRasterizer;
use crate::rendering::resolution::{
    DeviceColor, IccTransformCache, LogicalColor, PaintIntent, PaintKind, PaintSide,
    ResolutionContext, ResolutionPipeline, ResolvedColor, TintProgramCache,
};
use crate::rendering::sidecar::{
    self as sidecar_mod, page_declares_transparency_or_overprint, CmykSidecar,
};
use crate::rendering::text_rasterizer::TextRasterizer;
use crate::rendering::{
    device_bounds_rasterizable, guarded_fill_path, guarded_mask_fill_path, guarded_stroke_path,
};

use crate::fonts::FontInfo;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tiny_skia::{Color, PathBuilder, Pixmap, PixmapPaint, Transform};

/// Which path-paint side(s) [`PageRenderer::pipeline_resolve_paint_gs`]
/// should resolve for the current operator.
///
/// Text operators (`Tj` / `TJ` / `'` / `"`) use the sibling
/// [`PageRenderer::pipeline_resolve_text_colors`] instead — it returns
/// `Option<ResolvedColors>` rather than `Option<GraphicsState>` so the
/// text rasteriser's internal `current_gs` clone (the one that advances
/// `text_matrix` per glyph or per `TJ` element) is the only
/// `GraphicsState` allocation on the text path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PipelinePaintKind {
    /// `f`, `F`, `f*` — path-fill only.
    PathFill,
    /// `S` — path-stroke only.
    PathStroke,
    /// `B`, `b`, `B*`, `b*` — fill then stroke (one spliced clone covers
    /// both passes; the fill pass reads `fill_*` fields, the stroke pass
    /// reads `stroke_*` fields).
    PathFillStroke,
    /// `Do` with `/Subtype /Image` and `/ImageMask true` — stencil mask
    /// painted with the current fill colour. Behaviourally identical to
    /// [`PipelinePaintKind::PathFill`] inside the helper (one fill-side
    /// resolve, splice into `fill_color_rgb` / `fill_alpha`), but kept as
    /// a distinct variant so the call site reads as "image-mask intent"
    /// rather than "secretly a path fill" — and so a future wave that
    /// needs image-mask-specific routing (e.g. per-pixel overprint
    /// against an image mask painted with a spot colour) can branch on
    /// this without changing the path-fill arms.
    ImageMask,
}

/// Resolved RGBA colours destined for the text rasteriser, side by side.
///
/// The operator arm picks the colours from
/// [`PageRenderer::pipeline_resolve_text_colors`] and hands them to
/// `render_text` / `render_tj_array`. The rasteriser already clones the
/// `GraphicsState` to advance `text_matrix` per glyph or per `TJ`
/// element, so it splices the overrides into that clone — no
/// operator-arm-side allocation happens on the text path.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ResolvedColors {
    /// Fill RGBA, populated when `gs.render_mode` selects the fill side
    /// (Tr ∈ {0, 2, 4, 6}) and the pipeline produced an RGBA result.
    pub(crate) fill: Option<(f32, f32, f32, f32)>,
    /// Stroke RGBA, populated when `gs.render_mode` selects the stroke
    /// side (Tr ∈ {1, 2, 5, 6}) and the pipeline produced an RGBA
    /// result.
    pub(crate) stroke: Option<(f32, f32, f32, f32)>,
}

impl ResolvedColors {
    /// `true` when neither side carries an override.
    pub(crate) fn is_empty(&self) -> bool {
        self.fill.is_none() && self.stroke.is_none()
    }
}

/// Image output formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    /// Portable Network Graphics
    Png,
    /// Joint Photographic Experts Group
    Jpeg,
    /// Raw premultiplied RGBA8888 pixels, row-major, top-left origin.
    /// `data.len() == width * height * 4`. No encoding overhead; callers
    /// that need straight (un-premultiplied) alpha must convert themselves.
    RawRgba8,
}

/// What a render is for, which decides what it shows (Table 165 annotation
/// flags, Table 102 /Usage /Print).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RenderIntent {
    /// On-screen display (the default): Hidden and NoView annotations are
    /// not drawn.
    #[default]
    Display,
    /// Printing: only annotations with the Print flag are drawn, NoView or
    /// not, and an optional content group's /Usage /Print /PrintState
    /// decides whether it is on.
    Print,
}

/// Options for page rendering.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// Resolution in dots per inch (default: 150)
    pub dpi: u32,
    /// Output image format (default: PNG)
    pub format: ImageFormat,
    /// Background color (RGBA, default: white)
    pub background: Option<[f32; 4]>,
    /// Whether to render annotations (default: true)
    pub render_annotations: bool,
    /// JPEG quality (1-100, default: 85)
    pub jpeg_quality: u8,
    /// Optional Content Group (layer) names to exclude from rendering.
    ///
    /// When a BDC operator with tag "OC" references an OCG whose /Name matches
    /// one of these entries, all graphical content within that marked content
    /// scope is suppressed (not painted). Empty means render everything.
    pub excluded_layers: HashSet<String>,
    /// The optional content configuration to show (ISO 32000-1 §8.11.4.3):
    /// the `/Name` of an `/OCProperties /Configs` entry, applied in place of
    /// the default `/D`. `None` (the default) applies `/D`. A name no
    /// configuration carries makes the render an error.
    pub oc_configuration: Option<String>,
    /// Explicit float scale factor set by `render_page_fit`.
    /// When `Some`, bypasses integer-DPI quantization so fit dimensions are
    /// exact. Not part of the public API; set via
    /// `render_page_fit` only.
    pub(crate) scale_override: Option<f32>,
    /// Largest output raster this render may allocate, in pixels.
    ///
    /// A page box times the requested scale is not bounded by anything in the
    /// file, and some real documents are enormous: one 6 MB PDF in the wild
    /// declares a 12608 x 16806 pt page carrying a 211.9 megapixel image,
    /// which at 72 dpi is an 847 MB pixmap before a single copy is taken. With
    /// the working buffers a render of it reached 11.6 GB and the process was
    /// killed — and an OOM kill is a signal, so the caller gets no `Result` to
    /// handle and the host simply dies.
    ///
    /// That is unacceptable where this library is meant to run. A browser tab
    /// is commonly capped well under 4 GB and a mobile app is terminated long
    /// before it, so an unbounded raster is the difference between the library
    /// working on those targets and not.
    ///
    /// Over budget, the scale is reduced to fit rather than failing: a caller
    /// asking for a thumbnail of a huge page wants the thumbnail, and a viewer
    /// would do the same. Set it higher for a print pipeline, lower for a
    /// constrained target.
    pub max_output_pixels: u64,
    /// Display or print (default display). See [`RenderIntent`].
    pub intent: RenderIntent,
    /// Apply a luminosity soft mask whose group paints nothing literally
    /// (default false). ISO 32000-1 §11.6.5.2 composites such a group over
    /// its /BC backdrop, black by default, which hides the masked content
    /// entirely; MuPDF, pdfium, poppler and Ghostscript discard the mask
    /// instead, reading it as a producer's mistake, and so does this renderer
    /// unless this is set. A discarded mask is reported either way.
    pub strict_soft_masks: bool,
    /// Draw a stroked path thinner than one device pixel, in its widest
    /// direction, as a one-pixel antialiased line (default true). ISO 32000-1
    /// §10.6.4 paints every pixel a shape touches, "no matter how small the
    /// intersection is", for fills and for strokes of nonzero width. Unset, a
    /// positive width is drawn at its width, its antialiased coverage lighter
    /// (a line of a third of a pixel a third as dark). A transform that
    /// squeezes one axis far more than the other can leave a stroke thin
    /// along the squeezed axis yet a pixel or more along the other; such a
    /// stroke is drawn at its width. Stroked text and the CMYK separation
    /// plates are drawn at the stroke's width either way.
    pub thin_lines_at_least_one_pixel: bool,
}

/// Default output-raster budget: 16 megapixels, i.e. a 64 MB RGBA pixmap.
///
/// Sized to clear any realistic page while still bounding the pathological
/// ones. A 4K display is 8.3 Mpx and A4 at 300 dpi is 8.7 Mpx, both well
/// inside it, and real pages rasterise well under it at 72 dpi, so nothing
/// real is touched by this cap.
///
/// It is also the knob for constrained hosts, because it bounds the decode as
/// well as the raster: on a 12608 x 16806 page carrying a JPEG 2000 image of
/// the same size, peak RSS falls from 11.0 GB unbounded to 2.8 GB here, and to
/// 799 MB at 4 Mpx. Lower it on mobile and WASM; raise it for print.
pub const DEFAULT_MAX_OUTPUT_PIXELS: u64 = 16_000_000;

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            dpi: 150,
            format: ImageFormat::Png,
            background: Some([1.0, 1.0, 1.0, 1.0]), // White background
            render_annotations: true,
            jpeg_quality: 85,
            excluded_layers: HashSet::new(),
            oc_configuration: None,
            scale_override: None,
            max_output_pixels: DEFAULT_MAX_OUTPUT_PIXELS,
            intent: RenderIntent::Display,
            strict_soft_masks: false,
            thin_lines_at_least_one_pixel: true,
        }
    }
}

impl RenderOptions {
    /// Apply the render options a JSON object names, the keys Python's
    /// `render_page` takes: `format` (`"png"` or `"jpeg"`), `background`
    /// (`[r, g, b, a]`, each 0..=1), `transparent` (no background fill;
    /// wins over `background`), `render_annotations`, `jpeg_quality`
    /// (1..=100) and `excluded_layers` (optional-content group names). A key
    /// left out keeps its value; a top-level `null` changes nothing, and
    /// `"background": null` removes the background fill.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidOperation`] for a value that is not an object, an
    /// unknown key, or a value of the wrong type or out of range; `self` is
    /// then unchanged.
    pub fn apply_json(&mut self, value: &serde_json::Value) -> Result<()> {
        use serde_json::Value;
        let bad = |key: &str, expected: &str, v: &Value| {
            Error::InvalidOperation(format!("render option `{key}` must be {expected}, not {v}"))
        };
        let map = match value {
            Value::Null => return Ok(()),
            Value::Object(map) => map,
            other => {
                return Err(Error::InvalidOperation(format!(
                    "render options must be a JSON object, not {other}"
                )))
            },
        };
        let mut next = self.clone();
        let mut transparent = false;
        for (key, v) in map {
            match key.as_str() {
                "format" => {
                    next.format = match v.as_str() {
                        Some("png") => ImageFormat::Png,
                        Some("jpeg") | Some("jpg") => ImageFormat::Jpeg,
                        _ => return Err(bad(key, "\"png\" or \"jpeg\"", v)),
                    }
                },
                "background" => {
                    next.background = match v {
                        Value::Null => None,
                        Value::Array(items) if items.len() == 4 => {
                            let mut rgba = [0.0f32; 4];
                            for (slot, item) in rgba.iter_mut().zip(items) {
                                let c = item
                                    .as_f64()
                                    .filter(|c| (0.0..=1.0).contains(c))
                                    .ok_or_else(|| bad(key, "four numbers in 0..=1", v))?;
                                *slot = c as f32;
                            }
                            Some(rgba)
                        },
                        _ => return Err(bad(key, "four numbers in 0..=1", v)),
                    }
                },
                "transparent" => {
                    transparent = v.as_bool().ok_or_else(|| bad(key, "a boolean", v))?
                },
                "render_annotations" => {
                    next.render_annotations = v.as_bool().ok_or_else(|| bad(key, "a boolean", v))?
                },
                "jpeg_quality" => {
                    next.jpeg_quality = v
                        .as_u64()
                        .filter(|q| (1..=100).contains(q))
                        .and_then(|q| u8::try_from(q).ok())
                        .ok_or_else(|| bad(key, "an integer in 1..=100", v))?
                },
                "excluded_layers" => {
                    let items = v.as_array().ok_or_else(|| bad(key, "a list of names", v))?;
                    next.excluded_layers = items
                        .iter()
                        .map(|i| i.as_str().map(str::to_string))
                        .collect::<Option<_>>()
                        .ok_or_else(|| bad(key, "a list of names", v))?;
                },
                other => {
                    return Err(Error::InvalidOperation(format!(
                        "unknown render option `{other}`; the options are format, background, \
                         transparent, render_annotations, jpeg_quality, excluded_layers"
                    )))
                },
            }
        }
        if transparent {
            next.background = None;
        }
        *self = next;
        Ok(())
    }
}

impl RenderOptions {
    /// Show the optional content configuration named `name` (an
    /// `/OCProperties /Configs` entry) in place of the default `/D`.
    pub fn with_oc_configuration(mut self, name: impl Into<String>) -> Self {
        self.oc_configuration = Some(name.into());
        self
    }

    /// Set a transparent background (no background fill).
    pub fn with_transparent_background(mut self) -> Self {
        self.background = None;
        self
    }
}

impl RenderOptions {
    /// Create options with specified DPI.
    pub fn with_dpi(dpi: u32) -> Self {
        Self {
            dpi,
            ..Default::default()
        }
    }

    /// Set format to JPEG with quality (clamped to 1-100).
    pub fn as_jpeg(mut self, quality: u8) -> Self {
        self.format = ImageFormat::Jpeg;
        self.jpeg_quality = quality.clamp(1, 100);
        self
    }

    /// Set format to raw premultiplied RGBA8888 (no encoding overhead).
    pub fn as_raw(mut self) -> Self {
        self.format = ImageFormat::RawRgba8;
        self
    }
}

/// A rendered page image.
pub struct RenderedImage {
    /// Raw image data
    pub data: Vec<u8>,
    /// Width in pixels
    pub width: u32,
    /// Height in pixels
    pub height: u32,
    /// Format of the image data
    pub format: ImageFormat,
}

impl RenderedImage {
    /// Save the image to a file.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(path, &self.data)
            .map_err(|e| Error::InvalidPdf(format!("Failed to write image: {}", e)))
    }

    /// Get the image data as bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }
}

/// Largest device box, in pixels, of one Type 3 glyph that is knocked out: two
/// scratch rasters of its size are made for each glyph, so a glyph box the size of
/// a page would make a text of many glyphs allocate and copy the page that many
/// times. Larger glyphs are painted directly. Ours; not set by the specification.
const TYPE3_KNOCKOUT_GLYPH_MAX_PIXELS: u64 = 4_000_000;

/// All the scratch, in pixels, the Type 3 knockout may use in one render; past it
/// glyphs are painted directly. Ours.
const TYPE3_KNOCKOUT_PIXEL_BUDGET: u64 = 400_000_000;

/// Whether the page's own `/Group` has `/K true`: the page group is then a
/// knockout group (ISO 32000-1:2008 §11.6.6, Table 147).
fn page_group_is_knockout(doc: &PdfDocument, page_num: usize) -> bool {
    let Ok(page) = doc.page_object(page_num) else {
        return false;
    };
    let resolve = |o: &Object| doc.resolve_object(o).ok();
    page.as_dict()
        .and_then(|d| d.get("Group"))
        .and_then(resolve)
        .and_then(|g| g.as_dict().and_then(|g| g.get("K").and_then(resolve)))
        .and_then(|k| k.as_bool())
        .unwrap_or(false)
}

/// The text's colours a Type 3 `d1` glyph is painted in (§9.6.5).
#[derive(Clone, Copy, Debug)]
struct Type3Colours {
    fill: (f32, f32, f32),
    stroke: (f32, f32, f32),
    /// The text's constant alphas (`/ca`, `/CA`): the glyph is a mask for the
    /// text's paint, alpha included.
    fill_alpha: f32,
    stroke_alpha: f32,
}

/// A form XObject's content as one page has read it.
struct FormContent {
    /// The decoded content stream.
    data: Arc<Vec<u8>>,
    /// Its operators, by the sorted inline-image colour spaces they were
    /// parsed under.
    parsed: Vec<(Vec<(String, u64)>, Arc<Vec<Operator>>)>,
}

/// A Type 3 glyph description one page has parsed: its bytes, the inline
/// image colour spaces it was parsed under (`None`: parsed without them),
/// and the operators, `None` where the description did not parse.
struct ParsedGlyph {
    data: Vec<u8>,
    under: Option<Vec<(String, u64)>>,
    operators: Option<Arc<Vec<Operator>>>,
}

/// The Type 3 description bytes one page keeps parsed. Past it a glyph is
/// parsed again each time it is shown, as before the cache.
const MAX_CACHED_TYPE3_BYTES: usize = 16 * 1024 * 1024;

/// An image XObject decoded for drawing: as the extractor gave it, and its
/// samples converted for compositing.
struct DecodedImage {
    pdf: crate::extractors::images::PdfImage,
    dynamic: image::DynamicImage,
}

/// An image one page has decoded, with what its decode read besides the
/// image and the size it is drawn at.
struct KeptImage {
    intent: crate::color::RenderingIntent,
    color_spaces: HashMap<String, Object>,
    image: Arc<DecodedImage>,
}

/// The decoded image bytes one page keeps. Past it an image is decoded
/// again each time it is drawn, as before the cache.
const MAX_CACHED_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// A soft mask one page has rendered, with everything its render read.
struct KeptSoftMask {
    form_ref: ObjectRef,
    subtype: crate::content::graphics_state::SoftMaskSubtype,
    backdrop: Option<Vec<f32>>,
    transfer: Option<Object>,
    ctm_at_gs: crate::content::graphics_state::Matrix,
    base_transform: Transform,
    size: (u32, u32),
    color_spaces: HashMap<String, Object>,
    /// The fonts the group read, by name, as the renderer held them.
    fonts: HashMap<String, Arc<FontInfo>>,
    /// The resources of the paint the mask was rendered for, when its group
    /// has none of its own and reads those instead.
    fallback_resources: Option<Object>,
    /// The soft-mask nesting depth it was rendered at (it decides whether an
    /// empty group is probed).
    smask_depth: u32,
    /// The pixels a Luminosity backdrop was pre-filled over (`None`: all).
    filled: Option<[usize; 4]>,
    painted_nothing: bool,
    /// The rendered mask raster, RGBA.
    mask: Arc<Vec<u8>>,
}

/// Soft masks one page keeps, each a page-sized raster: at most this many,
/// and at most [`MAX_KEPT_SOFT_MASK_BYTES`] of raster in all.
const MAX_KEPT_SOFT_MASKS: usize = 4;

/// The soft-mask raster bytes one page keeps. Past it a mask is rendered for
/// each paint, as before the memo.
const MAX_KEPT_SOFT_MASK_BYTES: usize = 128 * 1024 * 1024;

/// The form operators one page keeps parsed. Past it a form is parsed
/// again each time it is drawn, as before the cache.
const MAX_CACHED_FORM_OPERATORS: usize = 1_000_000;

/// The decoded form stream bytes one page keeps. Past it a form is decoded
/// again each time it is drawn, as before the cache.
const MAX_CACHED_FORM_BYTES: usize = 64 * 1024 * 1024;

/// Page renderer that converts PDF pages to raster images.
pub struct PageRenderer {
    options: RenderOptions,
    /// A region of the page in user space, `(x, y, width, height)`, mapped to
    /// device pixels with the page's own transform when it is drawn.
    crop_user: Option<(f32, f32, f32, f32)>,
    path_rasterizer: PathRasterizer,
    text_rasterizer: TextRasterizer,
    /// Font cache (name -> FontInfo) for current context
    fonts: HashMap<String, Arc<FontInfo>>,
    /// Color space cache (name -> Object) for current context
    color_spaces: HashMap<String, Object>,
    /// Snapshot of `options.excluded_layers` wrapped in an `Arc` so that every
    /// recursive `execute_operators` call holds a cheap reference instead of
    /// deep-cloning the set per nested Form XObject. Recomputed on the first
    /// access per `render_page` invocation. Stays `None` (no allocation) when
    /// the set is empty — the common case.
    excluded_layers_snapshot: Option<Arc<HashSet<String>>>,
    /// Per-page compiled qcms transform cache. The resolution
    /// pipeline borrows this through `ResolutionContext` so every
    /// CMYK paint operator within a page reuses the same compiled
    /// `Transform` for a given `(profile, intent)` pair. Cleared per
    /// page in `render_page_with_options`; lives across paint
    /// operators within the page.
    pub(crate) icc_transform_cache: IccTransformCache,
    /// Compiled type 4 tint transforms, cleared with the transform cache.
    pub(crate) tint_program_cache: TintProgramCache,
    /// Depth counter for the SMask materialisation path. Incremented
    /// on entry to [`Self::apply_smask_after_paint`] and decremented
    /// on exit. When the counter reaches [`MAX_SMASK_DEPTH`] further
    /// SMask materialisation is skipped (the paint is left
    /// unmodulated) so adversarial cyclic `/G` references do not
    /// drive unbounded recursion. ISO 32000-1:2008 does not mandate a
    /// numeric cap; 32 levels is well above any realistic nesting and
    /// keeps the stack usage bounded.
    smask_depth: u32,

    /// Current Form XObject nesting depth; see [`MAX_FORM_DEPTH`].
    form_depth: u32,

    /// Current tiling-pattern nesting depth; see [`MAX_PATTERN_DEPTH`].
    pattern_depth: u32,
    /// The surface an image's device footprint is measured against while a
    /// transparency group is drawn into a pixmap smaller than its parent
    ///the parent's size, which is what the group pixmap used to
    /// be. `None` outside such a group, where the current pixmap is the
    /// surface. See [`Self::device_footprint`].
    footprint_cap: Option<(u32, u32)>,
    /// Whether a discarded empty soft mask has been reported for this page.
    empty_smask_reported: bool,
    /// How many non-isolated groups are in their second, "alone" pass — the
    /// one rendered against transparency only for the group's own
    /// accumulated alpha (see `remove_group_backdrop`). A group met inside
    /// such a pass is rendered once, against transparency: only its alpha
    /// reaches the result, and the union of alphas does not depend on
    /// colours or blend modes. Everywhere else a non-isolated group under an
    /// alpha or blend mode takes both passes, at any depth, so the work grows
    /// with the nesting depth rather than doubling at each level.
    alone_pass_depth: u32,
    /// How many non-isolated groups are in their first, against-the-parent
    /// pass. Two-pass rendering is bounded by [`MAX_TWO_PASS_GROUP_DEPTH`].
    two_pass_depth: u32,
    /// Whether this page has reported a group nested past that bound.
    deep_group_reported: bool,
    /// Per-page CMYK + spot-ink compositing sidecar. When present,
    /// every opaque CMYK paint mirrors its plate values into the
    /// CMYK lanes so the compose-first and overprint-correction
    /// paths read the backdrop CMYK quadruple directly instead of
    /// inverting the post-ICC RGB (lossy under non-linear OutputIntent
    /// profiles). The CMYK lane layout matches the RGBA pixmap:
    /// 4 bytes per pixel (C, M, Y, K), row-major, width × height —
    /// preserved byte-for-byte from the round-4 shape.
    ///
    /// The sidecar additionally carries one tint plane per discovered
    /// spot ink, sized at page setup from the page's resource tree
    /// (ISO 32000-1:2008 §8.6.6.4 / §8.6.6.5 declarations on
    /// `/Resources/ColorSpace` and nested Form XObjects). The spot
    /// lanes sit ALONGSIDE the CMYK blend space per §11.7.3 — they
    /// are NOT a blend space themselves, since §11.3.4 and §11.6.6
    /// (Table 147) forbid `Separation` and `DeviceN` as blend spaces.
    ///
    /// Lazy allocation: stays `None` for pages without an OutputIntent
    /// CMYK profile and pages whose resources declare no transparency
    /// or overprint trigger. The detection-OFF path is byte-identical
    /// to the pre-sidecar behaviour because the consuming helpers
    /// fall back to additive-clamp inversion when the sidecar is
    /// `None`.
    cmyk_sidecar: Option<CmykSidecar>,
    /// When `true`, allocate the CMYK + spot sidecar on every
    /// transparency-detected page regardless of whether the document
    /// declares a CMYK `OutputIntent`. The separation-renderer's
    /// composite-then-decompose entry point flips this so the spot
    /// lanes and the process plane survive the render even for press
    /// jobs whose `OutputIntent` is missing or non-CMYK. The detection
    /// gate ([`page_declares_transparency_or_overprint`]) is still
    /// honoured; detection-OFF pages never allocate a sidecar.
    pub(crate) force_cmyk_sidecar: bool,
    /// Latch on the H3b silent-K=0 warning: when the document declares
    /// `/OutputIntents` but no usable CMYK profile parses out, the
    /// RGB→CMYK fallback emits K=0 (losing the K plane). The first
    /// fallback hit logs once; subsequent paints stay silent so the
    /// log doesn't spam on a degenerate document. Reset on each
    /// `render_page_with_options` entry.
    k_zero_warning_emitted: bool,
    /// Whether this page has reported compositing a transparency group in
    /// RGB rather than its non-RGB /CS (reported once per page).
    group_space_warning_emitted: bool,
    /// How many isolated CMYK blending groups are being rendered: inside
    /// one, CMYK paints composite in CMYK (§11.6.6) whether or not the
    /// document has a CMYK output intent.
    cmyk_group_depth: u32,
    /// Recursion depth for Type 3 glyph rendering. A Type 3 glyph's
    /// CharProcs stream is executed re-entrantly through
    /// [`Self::execute_operators`]; a glyph that (directly or via a Form
    /// XObject) shows text in the same Type 3 font would otherwise recurse
    /// without bound. Incremented on entry to [`Self::render_type3_glyph`]
    /// and decremented on exit; glyphs at or beyond [`MAX_TYPE3_DEPTH`] are
    /// skipped (their advance width is still applied by the caller).
    type3_depth: u32,
    /// Device pixels of scratch the Type 3 knockout may still use in this render
    /// ([`TYPE3_KNOCKOUT_PIXEL_BUDGET`]).
    type3_knockout_pixels: u64,
    /// Whether a Type 3 glyph painted without knockout has been reported: once per
    /// render.
    type3_knockout_reported: bool,
    /// The clip in force where the Type 3 text being drawn is shown, in the
    /// frame of the raster its glyphs are painted into: a glyph description is
    /// painted under it (§8.5.4).
    type3_clip: Option<Arc<tiny_skia::Mask>>,
    /// Type 3 glyph descriptions this render may still run
    /// ([`MAX_TYPE3_GLYPHS_DRAWN`]).
    type3_glyphs_left: u32,
    /// Whether the spent Type 3 budget has been reported: once per render.
    type3_budget_reported: bool,
    /// Whether a Type 3 glyph nested past [`MAX_TYPE3_DEPTH`] has been
    /// reported: once per render.
    type3_depth_reported: bool,
    /// The text's constant alphas while a Type 3 glyph description runs: the glyph
    /// is painted in the text's graphics state, `d0` and `d1` alike (§9.6.5).
    type3_alpha: Option<(f32, f32)>,
    /// The text's blend mode while a Type 3 glyph description runs: like its alpha, the
    /// glyph is painted in the text's graphics state (§9.6.5, §11.3.5).
    type3_blend: Option<String>,
    /// Active Type 3 `d1` colour lock. When `Some`, a `d1` glyph description
    /// is being executed: the glyph is a shape painted with the text's fill
    /// and stroke colours, and every colour-setting operator inside it is
    /// ignored (ISO 32000-1:2008 §9.6.5, Table 113). `None` for `d0` glyphs
    /// and all ordinary content, which paint with their own colour operators.
    type3_fill_lock: Option<Type3Colours>,
    /// Form XObjects this page has drawn, by object: the stream decoded once,
    /// and its operators parsed once for each set of inline-image colour
    /// spaces it was parsed under (the parse reads them, §8.9.7).
    forms_seen: HashMap<ObjectRef, FormContent>,
    /// Operators held in [`Self::forms_seen`], bounded by
    /// [`MAX_CACHED_FORM_OPERATORS`].
    form_operators_held: usize,
    /// Decoded form stream bytes held in [`Self::forms_seen`], bounded by
    /// [`MAX_CACHED_FORM_BYTES`].
    form_bytes_held: usize,
    /// Images this page has decoded, by object and the device size they are
    /// drawn at.
    images_seen: HashMap<(ObjectRef, Option<(u32, u32)>), Vec<KeptImage>>,
    /// Image bytes held in [`Self::images_seen`], bounded by
    /// [`MAX_CACHED_IMAGE_BYTES`].
    image_bytes_held: usize,
    /// Soft masks this page has rendered, at most [`MAX_KEPT_SOFT_MASKS`].
    soft_masks_seen: Vec<KeptSoftMask>,
    /// Raster bytes held in [`Self::soft_masks_seen`].
    soft_mask_bytes_held: usize,
    /// Type 3 glyph descriptions this page has decoded, by their stream.
    type3_charprocs: HashMap<ObjectRef, Option<Arc<Vec<u8>>>>,
    /// Type 3 glyph descriptions this page has parsed, by a hash of their
    /// bytes; a hit is checked against the bytes, so it is exact.
    type3_parsed: HashMap<u64, Vec<ParsedGlyph>>,
    /// Description bytes held in [`Self::type3_parsed`] and
    /// [`Self::type3_charprocs`], bounded by [`MAX_CACHED_TYPE3_BYTES`].
    type3_bytes_held: usize,
}

/// Maximum SMask materialisation recursion depth. A cyclic
/// `/SMask /G` chain (form XObject whose own ExtGState declares the
/// same `/SMask`) would otherwise drive unbounded recursion. The cap
/// is chosen above any realistic nesting depth so legitimate PDFs are
/// unaffected; adversarial inputs fall through to the no-soft-mask
/// branch once the cap engages.
pub(crate) const MAX_SMASK_DEPTH: u32 = 32;

/// Maximum Type 3 glyph rendering recursion depth. A Type 3 CharProcs
/// stream is executed re-entrantly, so a glyph that shows text in the same
/// Type 3 font (directly or through a nested Form XObject) would recurse
/// without bound. The cap sits well above any realistic nesting; glyphs at
/// or beyond it are skipped while their advance width is still applied.
pub(crate) const MAX_TYPE3_DEPTH: u32 = 8;

/// How many Type 3 glyph descriptions one render runs in all (ours; ISO 32000-1
/// sets no bound). The depth bound does not bound the work: a glyph that shows
/// ten glyphs of its own font, nested [`MAX_TYPE3_DEPTH`] deep, is 10^8
/// descriptions. A dense page of Type 3 text (a bitmap-font typeset page) shows
/// a few thousand glyphs. Each glyph shown is charged once (a knocked-out glyph
/// runs its description twice for one charge); past the budget the remaining
/// glyphs are not drawn, and the render says so once.
pub(crate) const MAX_TYPE3_GLYPHS_DRAWN: u32 = 50_000;

/// Maximum Form XObject nesting depth. A form's own `/Resources /XObject`
/// may name the form itself (directly, or through a cycle of several), and
/// nothing in the file format forbids it — §8.10 describes forms as
/// re-entrant content streams and says nothing about acyclicity. Without a
/// cap that recursion overflows the stack, which under the release profile's
/// `panic = "abort"` is a host-process abort rather than a catchable panic.
/// Type 3 glyph and soft-mask chains were already guarded this way; forms
/// and tiling patterns were the two that were not.
pub(crate) const MAX_FORM_DEPTH: u32 = 16;

/// Maximum tiling-pattern nesting depth. Same hazard as
/// [`MAX_FORM_DEPTH`]: a `/PatternType 1` content stream may set the very
/// pattern it is painting.
pub(crate) const MAX_PATTERN_DEPTH: u32 = 8;

impl PageRenderer {
    /// Create a new page renderer with the specified options.
    pub fn new(options: RenderOptions) -> Self {
        let thin_line_floor = options.thin_lines_at_least_one_pixel;
        Self {
            options,
            crop_user: None,
            path_rasterizer: PathRasterizer::with_thin_line_floor(thin_line_floor),
            text_rasterizer: TextRasterizer::new(),
            fonts: HashMap::new(),
            color_spaces: HashMap::new(),
            excluded_layers_snapshot: None,
            icc_transform_cache: IccTransformCache::new(),
            tint_program_cache: TintProgramCache::new(),
            smask_depth: 0,
            form_depth: 0,
            pattern_depth: 0,
            footprint_cap: None,
            empty_smask_reported: false,
            alone_pass_depth: 0,
            two_pass_depth: 0,
            deep_group_reported: false,
            cmyk_sidecar: None,
            force_cmyk_sidecar: false,
            k_zero_warning_emitted: false,
            group_space_warning_emitted: false,
            cmyk_group_depth: 0,
            type3_depth: 0,
            type3_knockout_pixels: TYPE3_KNOCKOUT_PIXEL_BUDGET,
            type3_knockout_reported: false,
            type3_clip: None,
            type3_glyphs_left: MAX_TYPE3_GLYPHS_DRAWN,
            type3_budget_reported: false,
            type3_depth_reported: false,
            type3_alpha: None,
            type3_blend: None,
            type3_fill_lock: None,
            forms_seen: HashMap::new(),
            form_operators_held: 0,
            form_bytes_held: 0,
            images_seen: HashMap::new(),
            image_bytes_held: 0,
            soft_masks_seen: Vec::new(),
            soft_mask_bytes_held: 0,
            type3_charprocs: HashMap::new(),
            type3_parsed: HashMap::new(),
            type3_bytes_held: 0,
        }
    }

    /// Draw only the region `(x, y, width, height)` of the page, given in
    /// user space: it is mapped to device pixels with the transform the page
    /// is drawn with (its crop box, `/Rotate` and scale included, §8.3.2.3,
    /// Table 30), so the region shows that part of the page however the page
    /// is placed.
    pub(crate) fn with_crop_user(mut self, region: (f32, f32, f32, f32)) -> Self {
        self.crop_user = Some(region);
        self
    }

    /// Take ownership of the per-page CMYK + spot-ink sidecar produced
    /// by the most recent [`Self::render_page_with_options`] call.
    /// Leaves the renderer's slot empty so a subsequent render starts
    /// fresh.
    ///
    /// Used by the separation entry point
    /// ([`super::separation_renderer::render_separations`]) to harvest
    /// the populated process + spot lanes after a composite render and
    /// decompose them into per-plate output (ISO 32000-1 §10.5 plates,
    /// §11.7.3 spot lanes, §11.7.4.2 BM split).
    pub(crate) fn take_cmyk_sidecar(&mut self) -> Option<CmykSidecar> {
        self.cmyk_sidecar.take()
    }

    /// Number of qcms transform constructions the per-page cache has
    /// observed since the last `render_page_with_options` call. Test-
    /// support only: never enabled in production builds. Lets the
    /// integration suite assert "1000 same-colour CMYK paints built 1
    /// transform" without racing concurrent tests that might also
    /// trigger `Transform::new_srgb_target` via the global counter.
    #[cfg(feature = "test-support")]
    pub fn icc_transform_cache_build_count(&self) -> usize {
        self.icc_transform_cache.build_count()
    }

    /// Total `IccTransformCache::get_or_build` calls (hits + misses)
    /// observed since the last `render_page_with_options` call. Test-
    /// support only. Distinguishes a properly-hoisted per-paint
    /// lookup from a per-pixel regression: the cache returns a cached
    /// `Arc<Transform>` on every hit so `build_count` stays at 1
    /// either way, but the `content_hash` SipHash over the whole
    /// profile blob runs on every call, hit or miss. A correctly
    /// hoisted hot loop therefore yields lookup_count ≈ paint count;
    /// a per-pixel regression yields lookup_count proportional to
    /// painted pixels.
    #[cfg(feature = "test-support")]
    pub fn icc_transform_cache_lookup_count(&self) -> usize {
        self.icc_transform_cache.lookup_count()
    }

    /// Number of CMYK→CMYK retarget cache misses observed since the
    /// last `render_page_with_options` call. Test-support only. Pins
    /// the M2 retarget cache: a page with many DeviceN /Process
    /// /ICCBased N=4 paints under one OutputIntent must build the
    /// retarget transform exactly once per unique `(src_profile,
    /// dst_profile, intent)` tuple, not once per paint.
    #[cfg(feature = "test-support")]
    pub fn icc_transform_cache_cmyk_retarget_build_count(&self) -> usize {
        self.icc_transform_cache.cmyk_retarget_build_count()
    }

    /// Pixmap dimensions of the per-page compositing sidecar, or
    /// `None` when the sidecar was not allocated for the most recent
    /// `render_page_with_options` call (detection-OFF).
    ///
    /// Test-support only — gates round-1 spot-ink discovery probes
    /// and round-4 CMYK plane shape probes.
    #[cfg(feature = "test-support")]
    pub fn cmyk_sidecar_dims(&self) -> Option<(u32, u32)> {
        self.cmyk_sidecar.as_ref().map(CmykSidecar::dims)
    }

    /// Read-only view over the sidecar's packed `(C, M, Y, K)` plane.
    /// `None` when the sidecar is not allocated.
    #[cfg(feature = "test-support")]
    pub fn cmyk_sidecar_cmyk_bytes(&self) -> Option<&[u8]> {
        self.cmyk_sidecar.as_ref().map(CmykSidecar::cmyk)
    }

    /// Ordered list of spot ink names the discovery pre-pass surfaced
    /// for the most recent render (sorted ASCII, deduped, `/All` and
    /// `/None` filtered out per ISO 32000-1 §8.6.6.4). `None` when
    /// the sidecar is not allocated.
    #[cfg(feature = "test-support")]
    pub fn cmyk_sidecar_spot_names(&self) -> Option<&[String]> {
        self.cmyk_sidecar.as_ref().map(CmykSidecar::spot_names)
    }

    /// Read-only view over the tint plane for spot ink `index`,
    /// or `None` when the sidecar is not allocated or `index` is
    /// beyond the discovered spot set.
    #[cfg(feature = "test-support")]
    pub fn cmyk_sidecar_spot_plane(&self, index: usize) -> Option<&[u8]> {
        self.cmyk_sidecar.as_ref().and_then(|s| s.spot_plane(index))
    }

    /// Render a page to a raster image.
    pub fn render_page(&mut self, doc: &PdfDocument, page_num: usize) -> Result<RenderedImage> {
        self.render_page_with_options(page_num, doc)
    }

    /// Render a page with specific options.
    pub fn render_page_with_options(
        &mut self,
        page_num: usize,
        doc: &PdfDocument,
    ) -> Result<RenderedImage> {
        let _glyph_scratch = super::text_rasterizer::GlyphScratchScope::begin();
        let rendered = self.render_page_from_source(page_num, doc);
        self.drop_page_caches();
        // A page drawn from a file that changed since it was opened is an
        // error, not a page drawn without what could not be read.
        doc.check_source_not_found_changed()?;
        rendered
    }

    /// [`Self::render_page_with_options`], before the check that the file
    /// read has not changed.
    /// Drop what this page kept of its forms, images, Type 3 glyphs and soft
    /// masks: at the start of a page, and at its end, so a renderer kept
    /// between pages holds none of it.
    fn drop_page_caches(&mut self) {
        self.forms_seen.clear();
        self.form_operators_held = 0;
        self.form_bytes_held = 0;
        self.images_seen.clear();
        self.image_bytes_held = 0;
        self.soft_masks_seen.clear();
        self.soft_mask_bytes_held = 0;
        self.type3_charprocs.clear();
        self.type3_parsed.clear();
        self.type3_bytes_held = 0;
    }

    fn render_page_from_source(
        &mut self,
        page_num: usize,
        doc: &PdfDocument,
    ) -> Result<RenderedImage> {
        // The Type 3 budgets and their reports are per render.
        self.type3_glyphs_left = MAX_TYPE3_GLYPHS_DRAWN;
        self.type3_budget_reported = false;
        self.type3_knockout_pixels = TYPE3_KNOCKOUT_PIXEL_BUDGET;
        self.type3_knockout_reported = false;
        self.type3_depth_reported = false;
        // Diagnostics raised while rendering belong to this document. The
        // operator-cap notice comes from `parse_content_stream`, a free
        // function with no document to attribute to, so it lands in the
        // thread-local sink; the drain is first-caller-wins, and without this
        // the next document rendered on the same thread reports the previous
        // one's truncation as its own. An earlier report was reported from exactly here —
        // a truncated render dropped a CAD drawing's profile elevation, hull
        // outlines and title block — and the five scopes taken before this one
        // are all text surfaces.
        let _sink = doc.sink_scope();
        let _page = doc.page_warning_scope(page_num);
        // Clear caches for new page
        self.fonts.clear();
        self.color_spaces.clear();
        // The qcms transform cache is per-page: dropping every entry
        // keeps memory bounded when the renderer is reused across many
        // pages with distinct /OutputIntents profiles, while still
        // amortising transform construction across paints within a
        // single page.
        self.icc_transform_cache.clear();
        self.tint_program_cache.clear();
        // Forms, images and glyphs are cached by object number: per page, so
        // a renderer reused for another document never reads one document's
        // object for another's.
        self.drop_page_caches();
        // Reset the H3b silent-K=0 warning latch so a new page's first
        // RGB-to-CMYK fallback under a declared-but-unparseable
        // /OutputIntents profile logs once on the new page (instead
        // of staying suppressed across all subsequent renders on this
        // long-lived PageRenderer).
        self.k_zero_warning_emitted = false;
        self.group_space_warning_emitted = false;
        self.deep_group_reported = false;
        // Same page scope for the glyph-drop warning latch: a new page warns
        // again per broken font, so bulk ingestion never goes silent.
        self.text_rasterizer.reset_page_warnings();

        // Refresh the excluded-layers snapshot once per page. The effective
        // set combines (a) the PDF's default-off OCGs per /OCProperties/D
        // (BaseState, /ON, /OFF) — ISO 32000-1 §8.11.4 — with (b) the caller's
        // explicit excluded_layers. This makes the renderer respect the PDF's
        // default visibility configuration, matching a viewer's initial state.
        let mut default_off = match self.options.oc_configuration.as_deref() {
            None => crate::optional_content::default_off_groups(doc),
            Some(name) => crate::optional_content::config_off_groups(doc, Some(name))?,
        };
        if self.options.intent == RenderIntent::Print {
            crate::optional_content::apply_print_usage(doc, &mut default_off);
        } else {
            crate::optional_content::apply_view_usage(doc, &mut default_off);
        }
        let effective: HashSet<String> = default_off
            .into_iter()
            .chain(self.options.excluded_layers.iter().cloned())
            .collect();
        self.excluded_layers_snapshot = if effective.is_empty() {
            None
        } else {
            Some(Arc::new(effective))
        };

        // Get page info
        let page_info = doc.get_page_info(page_num)?;
        // §14.11.2 / Table 30: the page is clipped to its /CropBox, taken as
        // the intersection with the /MediaBox. The crop box was parsed and
        // never used, so a cropped scan rendered at full media size showing
        // the margins the file asked to crop away.
        let media_box = super::page_render_box(&page_info.media_box, page_info.crop_box.as_ref());

        // Output dimensions, accounting for page rotation. `/Rotate` may be
        // negative — -90 is legal and means 270 — and the normalisation lives
        // in the shared helper rather than at each call site.
        let rotation = page_info.rotation;
        let (page_w, page_h) = super::rotated_page_extent(&media_box, rotation);
        // A dpi is physical, and a user space unit is /UserUnit x 1/72 inch
        // (§8.3.2.3); an explicit scale is already pixels per unit.
        let scale = match self.options.scale_override {
            Some(scale) => scale,
            None => self.options.dpi as f32 / 72.0 * doc.page_user_unit(page_num)?,
        };

        // Hold the raster to the caller's budget. Nothing in the file bounds
        // `page_box x scale`, so without this a single document can demand
        // more memory than the machine has and take the process down by OOM
        // rather than returning an error — and an OOM kill is a signal, so the
        // caller gets no `Result` to handle. Reduce the scale instead of
        // failing: the caller asked for an image of this page, and a smaller
        // one is far more useful than a dead process.
        //
        // A CMYK sidecar adds a byte per pixel for each process and spot ink,
        // against the raster's four: a page naming thousands of inks
        // multiplied the raster's memory by a thousand. Every four spot inks
        // count as one more raster against the budget, so a page of a few
        // (and every page without a sidecar) renders as before.
        let resources = doc.get_page_resources(page_num)?;
        let needs_cmyk_sidecar = (self.force_cmyk_sidecar
            || doc.output_intent_cmyk_profile().is_some())
            && page_declares_transparency_or_overprint(doc, &resources);
        let spot_names = if needs_cmyk_sidecar {
            sidecar_mod::discover_page_spot_inks(doc, page_num)
        } else {
            Vec::new()
        };
        let lanes = 1 + spot_names.len() as u64 / 4;
        let scale =
            fit_scale_to_budget(page_w, page_h, scale, self.options.max_output_pixels / lanes);

        let (width, height) = if self.options.scale_override.is_some() {
            // Float scale path: round to avoid off-by-one from exact fractional pixels.
            // Clamp to 1 so extreme aspect ratios never produce a 0-sized pixmap.
            (
                ((page_w * scale).round() as u32).max(1),
                ((page_h * scale).round() as u32).max(1),
            )
        } else {
            ((page_w * scale).ceil() as u32, (page_h * scale).ceil() as u32)
        };

        // Create base transform: PDF coordinates to pixel coordinates
        // PDF origin is bottom-left; we flip Y and apply page rotation.
        // Per PDF spec §8.3.2.3, /Rotate specifies clockwise rotation.
        // Shared with the separation renderer so the composite and the ink
        // plates of one page cannot disagree about which way it faces — see
        // `page_base_transform`, which also records the determinant invariant
        // that catches a mirror.
        let transform = super::page_base_transform(&media_box, rotation, scale);

        // A region render allocates only the region and shifts the page into
        // it. The rasterisation is unchanged: `page_base_transform` still maps
        // user space to the full page's device frame, and the post-translate
        // moves that frame's origin to the region's corner, so a path lands on
        // the same device coordinates and is simply outside a smaller buffer
        // when it is not in the region. The clamp keeps a region that
        // runs off the page to the part of it that exists, which is what the
        // full-render-then-crop path did by construction.
        let crop = self.crop_user.map(|(x, y, w, h)| {
            let t = transform;
            let corners = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)];
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for (ux, uy) in corners {
                let (dx, dy) = (t.sx * ux + t.kx * uy + t.tx, t.ky * ux + t.sy * uy + t.ty);
                (x0, y0, x1, y1) = (x0.min(dx), y0.min(dy), x1.max(dx), y1.max(dy));
            }
            let (cx, cy) = (x0.round().max(0.0), y0.round().max(0.0));
            (
                cx as u32,
                cy as u32,
                ((x1.round() - cx).max(1.0)) as u32,
                ((y1.round() - cy).max(1.0)) as u32,
            )
        });
        let (width, height, transform) = match crop {
            Some((cx, cy, cw, ch)) => {
                let cx = cx.min(width.saturating_sub(1));
                let cy = cy.min(height.saturating_sub(1));
                let cw = cw.min(width - cx).max(1);
                let ch = ch.min(height - cy).max(1);
                (cw, ch, transform.post_translate(-(cx as f32), -(cy as f32)))
            },
            None => (width, height, transform),
        };

        // Create pixmap
        let mut pixmap = Pixmap::new(width, height)
            .ok_or_else(|| Error::InvalidPdf("Failed to create pixmap".to_string()))?;

        // Fill background — or, on a page that sets a blend mode, paint onto
        // transparency and lay the background under the result at the end.
        // §11.4.7: the page group is an isolated group composited onto the
        // medium with Normal, so a blend mode over bare page blends with
        // nothing; filling first made it blend with the paper, and a
        // Difference group over white came out as its own complement. A page
        // with no blend mode gives the same result either way, and keeps the
        // single fill.
        //
        // The CMYK compose and overprint helpers (CMYK output intent,
        // separation path, overprint) read a paint's coverage from the
        // change in alpha where the backdrop is not opaque, and write their
        // colour premultiplied, so they paint onto transparency as well.
        let page_group_backdrop = self
            .options
            .background
            .filter(|_| super::sidecar::page_declares_blend_mode(doc, &resources));
        if let Some(bg) = self
            .options
            .background
            .filter(|_| page_group_backdrop.is_none())
        {
            let [r, g, b, a] = bg;
            pixmap.fill(Color::from_rgba(r, g, b, a).unwrap_or(Color::WHITE));
        }

        // Get page resources

        // Pre-load resources (v0.3.18 synchronization)
        self.load_resources(doc, &resources)?;

        // Decide whether to allocate the CMYK + spot-ink sidecar. The
        // CMYK plane costs `4·width·height` bytes per page and mirrors
        // every opaque CMYK paint so the compose-first and overprint
        // correction helpers can read the backdrop CMYK quadruple
        // directly instead of inverting the post-ICC RGB. Each spot
        // ink adds one extra plane of `width·height` bytes.
        //
        // Allocation is gated on (a) the OutputIntent declares a
        // CMYK profile — without one, the process-side helpers would
        // not fire at all — and (b) the page resources declare
        // ExtGState entries that could drive transparency or
        // overprint, or the page's Form XObjects declare /Group dicts
        // or /SMask entries (which trigger transparency-group
        // compositing). When either condition is false the sidecar
        // stays `None` and the per-paint mirror is a no-op; the
        // detection-OFF path is byte-identical to the pre-sidecar
        // behaviour.
        //
        // The spot ink set is discovered with the same walker the
        // separation renderer's per-plate path uses (§8.6.6.4 /
        // §8.6.6.5: `/Separation` and non-process `/DeviceN`
        // colorants, with `/All` and `/None` filtered out). Sizing
        // the sidecar's spot lanes up front means subsequent paint
        // operators can blind-index by ink without re-walking the
        // resource tree.
        self.cmyk_sidecar = None;
        // ISO 32000-1 §11.7.3 + §11.7.4.2 + §10.5: the sidecar carries
        // the composite-then-separate workflow's process + spot lanes.
        // The default page-renderer path gates on the OutputIntent CMYK
        // profile because the compose-first / overprint-correction
        // helpers only fire when there is a non-trivial CMYK→RGB
        // transform to compose under. The separation entry point flips
        // `force_cmyk_sidecar` so the sidecar lives on every
        // detection-ON page regardless of OutputIntent — the per-plate
        // output is meaningful even without a press ICC profile (it is
        // the raw subtractive tint at every pixel).
        // (`needs_cmyk_sidecar` and the spot inks were settled above, where
        // the raster budget is shared among the lanes.)
        if needs_cmyk_sidecar {
            self.cmyk_sidecar = Some(CmykSidecar::new(width, height, spot_names));
        }

        // Get page content stream
        let content_data = doc.cached_page_content(page_num)?;

        // Parse content stream
        let operators = match crate::content::with_inline_image_colour_spaces(
            &doc.inline_image_colour_space_components(Some(&resources)),
            || parse_content_stream(&content_data),
        ) {
            Ok(ops) => ops,
            Err(e) => {
                return Err(e);
            },
        };

        // Execute operators. A page whose own group says `/K true` is a knockout
        // group (§11.6.6 reads /K of a page group as of a group XObject; only /I
        // is reinterpreted): each element composites with the page's initial
        // backdrop and later elements replace earlier ones where they overlap.
        if page_group_is_knockout(doc, page_num) {
            self.execute_knockout_group(
                &mut pixmap,
                transform,
                &operators,
                doc,
                page_num,
                &resources,
                None,
                None,
            )?;
        } else {
            self.execute_operators(&mut pixmap, transform, &operators, doc, page_num, &resources)?;
        }

        // Render annotations (if requested and present)
        if self.options.render_annotations {
            self.render_annotations(&mut pixmap, transform, doc, page_num)?;
        }

        if let Some([r, g, b, a]) = page_group_backdrop {
            let mut medium = Pixmap::new(pixmap.width(), pixmap.height())
                .ok_or_else(|| Error::InvalidPdf("Failed to create pixmap".to_string()))?;
            medium.fill(Color::from_rgba(r, g, b, a).unwrap_or(Color::WHITE));
            medium.draw_pixmap(
                0,
                0,
                pixmap.as_ref(),
                &tiny_skia::PixmapPaint::default(),
                Transform::identity(),
                None,
            );
            pixmap = medium;
        }

        // Apply the document's erase regions.
        //
        // `PdfDocument::erase_region` had **four** consumers, every one of them
        // a span filter in the text pipeline, and
        // `git grep erase_regions src/rendering/` returned nothing. So all four
        // text surfaces lost the content while the rasterised page came back
        // byte-identical — a caller building redaction on this API and
        // exporting the page image shipped exactly what they meant to remove.
        //
        // **No ISO 32000-1 clause governs this.** The spec defines no erase
        // operation on a consumer's in-memory model; §12.5.6.23's redaction
        // *annotation* is a marker in the file, not a caller-supplied
        // rectangle, and citing it here would be citing the wrong construct.
        // The contract is the crate's own, and the defect is that the feature
        // was built as an extraction-time filter and named as a document
        // mutation.
        //
        // White fill, matching `DocumentEditor::generate_erase_overlay` at save
        // time, so the three surfaces — text, raster and saved bytes — give one
        // answer. Note this masks rather than redacts, exactly as the save path
        // does; the same caveat holds from the other side.
        self.apply_erase_regions(&mut pixmap, transform, doc, page_num);

        // Encode to output format
        let data = match self.options.format {
            ImageFormat::Png => encode_png(&pixmap)?,
            ImageFormat::Jpeg => self.encode_jpeg(&pixmap)?,
            ImageFormat::RawRgba8 => pixmap.data().to_vec(),
        };

        Ok(RenderedImage {
            data,
            width,
            height,
            format: self.options.format,
        })
    }

    /// Load resources (fonts, color spaces) into local cache.
    fn load_resources(&mut self, doc: &PdfDocument, resources: &Object) -> Result<()> {
        if let Object::Dictionary(res_dict) = resources {
            log::debug!("Loading resources, keys: {:?}", res_dict.keys());
            // Fonts
            if let Some(font_obj) = res_dict.get("Font") {
                log::debug!("Found Font resource");
                let font_dict_obj = doc.resolve_object(font_obj)?;
                if let Some(font_dict) = font_dict_obj.as_dict() {
                    #[expect(
                        clippy::iter_over_hash_type,
                        reason = "each font is inserted into a map under its own name"
                    )]
                    for (name, f_obj) in font_dict {
                        match doc.get_or_load_font_for_rendering(f_obj) {
                            Ok(info) => {
                                log::debug!("Resolved font '{}': subtype={}, encoding={:?}, has_to_unicode={}, has_embedded={}",
                                    info.base_font, info.subtype, info.encoding, info.to_unicode.is_some(), info.embedded_font_data.is_some());
                                self.fonts.insert(name.clone(), info);
                            },
                            Err(e) => {
                                log::warn!(
                                    "Failed to parse font '{}': {}. Text using this font may render incorrectly.",
                                    name, e
                                );
                            },
                        }
                    }
                }
            }

            // Color Spaces
            //
            // §8.6.5.6 takes DefaultGray, DefaultRGB and DefaultCMYK from the
            // *current* resource dictionary, the one attached to the content
            // stream (§7.8.3). A form with Resources of its own does not keep
            // the page's: they are cleared, and only this dictionary's own
            // declare them. A form without Resources is loaded with its
            // parent's dictionary, which declares them again.
            for key in ["DefaultGray", "DefaultRGB", "DefaultCMYK"] {
                self.color_spaces.remove(key);
            }
            if let Some(cs_obj) = res_dict.get("ColorSpace") {
                log::debug!("Found ColorSpace resource");
                let cs_dict_obj = doc.resolve_object(cs_obj)?;
                if let Some(cs_dict) = cs_dict_obj.as_dict() {
                    #[expect(
                        clippy::iter_over_hash_type,
                        reason = "each colour space is inserted into a map under its own name"
                    )]
                    for (name, o) in cs_dict {
                        if let Ok(resolved_cs) = doc.resolve_object(o) {
                            log::debug!("Resolved color space '{}': {:?}", name, resolved_cs);
                            self.color_spaces.insert(name.clone(), resolved_cs);
                        }
                    }
                }
            }

            // XObjects
            // Read in place: a form drawn with its page's resources runs this
            // for every `Do`, and a copy of a page's XObjects for each made a
            // page of n forms n².
            if let Some(xobj_obj) = res_dict.get("XObject") {
                let xobj_dict_obj = doc.resolve_shared(xobj_obj)?;
                if let Some(xobj_dict) = xobj_dict_obj.as_dict() {
                    log::debug!("XObject dict keys: {:?}", xobj_dict.keys());
                }
            }
        }

        Ok(())
    }

    /// Execute PDF operators to render content.
    ///
    /// OCG layer exclusion is sourced from `self.options.excluded_layers`;
    /// BDC/EMC operators referencing matching layers cause graphical operators
    /// inside that scope to be silently dropped.
    fn execute_operators(
        &mut self,
        pixmap: &mut Pixmap,
        base_transform: Transform,
        operators: &[Operator],
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
    ) -> Result<()> {
        self.execute_operators_clipped(
            pixmap,
            base_transform,
            operators,
            doc,
            page_num,
            resources,
            None,
            None,
        )
    }

    /// `execute_operators` with a clip already in force at depth 0.
    ///
    /// A nested content stream gets a fresh clip stack, and `Q` never pops
    /// below depth 0 (`clip_stack.len() > 1` guards the pop), so a clip
    /// installed here survives however unbalanced the stream's own `q`/`Q`
    /// pairs are. That is what makes it safe to express a form's `/BBox` this
    /// way rather than by wrapping the stream's operators in an injected
    /// save/restore, where a stray `Q` would drop the clip partway through.
    #[allow(clippy::too_many_arguments)]
    fn execute_operators_clipped(
        &mut self,
        pixmap: &mut Pixmap,
        base_transform: Transform,
        operators: &[Operator],
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        initial_clip: Option<tiny_skia::Mask>,
        inherited: Option<&GraphicsState>,
    ) -> Result<()> {
        self.execute_operators_hooked(
            pixmap,
            base_transform,
            operators,
            doc,
            page_num,
            resources,
            initial_clip.map(Arc::new),
            inherited,
            None,
        )
    }

    /// [`Self::execute_operators_clipped`], with each painting operator of
    /// this stream (not of the forms it draws) composited as an element of a
    /// knockout group when `knockout` is given (§11.4.6).
    #[allow(clippy::too_many_arguments)]
    fn execute_operators_hooked(
        &mut self,
        pixmap: &mut Pixmap,
        base_transform: Transform,
        operators: &[Operator],
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        initial_clip: Option<Arc<tiny_skia::Mask>>,
        inherited: Option<&GraphicsState>,
        mut knockout: Option<&mut KnockoutPass>,
    ) -> Result<()> {
        // Per-render snapshot lives on `self.excluded_layers_snapshot` (filled
        // by `render_page_with_options`). Recursive calls into this function
        // reuse the same `Arc` without any allocation. We snapshot it as a
        // local `Arc::clone` (cheap pointer copy) so the operator loop below
        // can hold a `&HashSet` reference while still calling `&mut self`
        // methods through the inner match arms.
        let snapshot: Option<Arc<HashSet<String>>> = self.excluded_layers_snapshot.clone();
        static EMPTY: std::sync::OnceLock<HashSet<String>> = std::sync::OnceLock::new();
        let empty_ref: &HashSet<String> = EMPTY.get_or_init(HashSet::new);
        let excluded_layers: &HashSet<String> = snapshot.as_deref().unwrap_or(empty_ref);
        let mut gs_stack = GraphicsStateStack::new();

        // §8.10.1 (`docs/spec/pdf.md`:15226): "Except as described above, the
        // initial graphics state for the form shall be inherited from the
        // graphics state that is in effect at the time Do is invoked." Only
        // the CTM, the /BBox clip and the q/Q bracket are the form's own;
        // everything else — alpha, blend mode, colour and colour space — comes
        // from the caller. Starting a form from a fresh default state instead
        // silently discarded all of it: a highlight annotation drawn under a
        // multiply blend painted opaque over the text it should tint, and a
        // fill in a Separation or DeviceN space resolved to the default black.
        if let Some(parent) = inherited {
            let mut seed = parent.clone();
            // Three pieces of the parent's state are *not* inherited as data,
            // because the `Do` path has already applied them by other means and
            // taking them again would apply them twice.
            //
            // The CTM is one of the "except as described above" items: §8.10.1
            // step (b) concatenates the form's /Matrix onto it, and this
            // renderer carries the result in the transform passed alongside the
            // operators. Copying the parent's matrix here as well composed it a
            // second time and pushed the form's content off the page.
            seed.ctm = Matrix::identity();
            seed.text_matrix = Matrix::identity();
            seed.text_line_matrix = Matrix::identity();
            // A soft mask is applied to the form's *result*, not to each
            // painting operation inside it — §11.6.5.2 composites a group
            // through the mask when it is painted into its parent. Leaving it
            // in the seed made every fill inside the form apply the mask too,
            // so a 50% luminosity mask came out at 25%.
            seed.smask = None;
            *gs_stack.current_mut() = seed;
        } else {
            // Top-level content stream: the PDF default, DeviceGray black.
            let gs = gs_stack.current_mut();
            gs.fill_color_space = "DeviceGray".to_string();
            gs.stroke_color_space = "DeviceGray".to_string();
            gs.fill_color_rgb = (0.0, 0.0, 0.0);
            gs.stroke_color_rgb = (0.0, 0.0, 0.0);
        }

        // Type 3 `d1` glyph description: seed the fill and stroke colours with
        // the locked text colours so the glyph paints in them. Set the same fields the
        // `rg` operator would (RGB, colour space, and components) so the
        // colour-resolution pipeline reproduces it exactly. Colour operators
        // inside the glyph are ignored below (ISO 32000-1:2008 §9.6.5).
        if let Some((fill_alpha, stroke_alpha)) = self.type3_alpha {
            let gs = gs_stack.current_mut();
            gs.fill_alpha = fill_alpha;
            gs.stroke_alpha = stroke_alpha;
        }
        if let Some(blend_mode) = &self.type3_blend {
            gs_stack.current_mut().blend_mode = blend_mode.clone();
        }
        if let Some(Type3Colours { fill, stroke, .. }) = self.type3_fill_lock {
            let gs = gs_stack.current_mut();
            let (r, g, b) = fill;
            gs.fill_color_rgb = fill;
            gs.fill_color_space = "DeviceRGB".to_string();
            gs.fill_color_components.clear();
            gs.fill_color_components.extend_from_slice(&[r, g, b]);
            let (r, g, b) = stroke;
            gs.stroke_color_rgb = stroke;
            gs.stroke_color_space = "DeviceRGB".to_string();
            gs.stroke_color_components.clear();
            gs.stroke_color_components.extend_from_slice(&[r, g, b]);
        }

        let mut in_text_object = false;
        // §9.3.8 text knockout: the backdrop of the open text object, held
        // only where it can show — `/TK` true and a scope that declares
        // transparency (decided once per content stream).
        let mut _text_knockout: Option<super::text_rasterizer::TextKnockoutGuard> = None;
        let mut scope_has_transparency: Option<bool> = None;
        let mut current_path = PathBuilder::new();
        let mut pending_clip: Option<(tiny_skia::Path, tiny_skia::FillRule)> = None;
        // A `W` that arrives before the path it clips to.
        //
        // §8.5.4: "The clipping path shall not be modified until the succeeding
        // path-painting operator" -- so the clip is taken from the path current
        // at that operator, not at `W`. The same clause says `W` "shall appear
        // after the last path construction operator", and for a file that obeys
        // it the two moments hold the same path, which is why snapshotting at
        // `W` worked for everything else. pdf.js's `clippath.pdf` puts
        // `W` first, the snapshot found an empty path, and the clip was dropped
        // entirely: we painted a 200x100 page solid black where all four
        // reference engines paint the 120x60 rectangle -- 0.36 of the page,
        // which is `120*60/(200*100)` exactly.
        //
        // Holding only the fill rule here defers the path to the painting
        // operator, where `materialise_deferred_clip` reads it.
        let mut deferred_clip: Option<tiny_skia::FillRule> = None;
        // Depth 0 carries the clip the caller installed, if any; `Q` cannot pop it.
        //
        // The mask is behind an `Arc` so that `q` shares it rather than copying
        // it. A `tiny_skia::Mask` owns one byte per surface pixel, so a
        // copy is a full-surface `memcpy`, and on a 2384x4533 pt drawing with
        // 36,706 `q` operators — 36,456 of them with a live mask — that term
        // was measured at 302 GB moved in 33.5 s, or 9.0 GB/s, which is memory
        // bandwidth rather than rasterisation. `apply_pending_clip` is the only
        // writer, so the copy was speculative: it paid for a mutation that most
        // scopes never make.
        //
        // Sharing moves the copy to the write, and the write must therefore
        // un-share first — `Arc::make_mut` below. Without that, intersecting a
        // clip inside `q`/`Q` would narrow the enclosing scope's mask too, which
        // §8.4.4 forbids: `Q` restores the state the `q` saved.
        let mut clip_stack: Vec<Option<Arc<tiny_skia::Mask>>> = vec![initial_clip];

        // WS1.5b — text-clip accumulator (ISO 32000-1 §9.3.6 / Table 106,
        // `Tr` modes 4–7). Text render modes ≥4 add the union of their glyph
        // outlines to a "text clip path" that is intersected into the current
        // clip at `ET`. We accumulate that union as opaque glyph coverage in a
        // page-sized scratch pixmap's alpha channel (unioned across shows via
        // SourceOver), then convert it to a `Mask` at `ET`. This stays
        // allocation-free for the normal-text hot path: the scratch is created
        // lazily only when a mode-≥4 show actually fires, and modes 0–3 never
        // touch it. Complexity is inherently capped — coverage folds into a
        // fixed-size buffer, so no unbounded path growth is possible.
        let mut text_clip_accum: Option<Pixmap> = None;

        // OCG layer exclusion tracking.
        // `excluded_layer_depth` counts how many nested BDC/OC scopes we are
        // inside that match an excluded layer. >0 means content is suppressed.
        // `marked_content_depth` tracks total BDC/BMC nesting so EMC correctly
        // decrements only when it pops an excluded-layer entry.
        let mut excluded_layer_depth: u32 = 0;
        let mut marked_content_is_excluded: Vec<bool> = Vec::new();

        // Per-`execute_operators` resolved ExtGState resource dictionary. PDF
        // content streams often invoke `gs<N>` thousands of times per page
        // (vector scatter / contour plots emit one `gs` per marker — a
        // dense plot page can have ~10 000 such calls per Form XObject with
        // ~10 000 unique names because each marker carries its own alpha).
        // Without this hoist, every `gs` op called `doc.resolve_object(...)`
        // which deep-clones the *entire* per-form ExtGState dict (10 000+
        // entries) — that single clone dominated render time. Resolving the
        // resource dict once at the top of the operator loop and keeping a
        // borrow into it collapses the per-`gs` work to a small `get` +
        // resolve of just the inner state dict.
        let ext_g_state_resolved: Option<Object> = match resources {
            Object::Dictionary(rd) => rd.get("ExtGState").and_then(|o| doc.resolve_object(o).ok()),
            _ => None,
        };
        let ext_g_states: Option<&std::collections::HashMap<String, Object>> =
            ext_g_state_resolved.as_ref().and_then(|o| o.as_dict());
        // Cache parsed state per `dict_name` so the inner-dict resolve happens
        // at most once per unique name in scope.
        let mut ext_g_state_cache: std::collections::HashMap<String, ParsedExtGState> =
            std::collections::HashMap::new();
        for op in operators {
            // A knockout group's elements: the previous one is taken into the
            // group's result, and the next starts from the group's backdrop.
            if let Some(k) = knockout.as_deref_mut() {
                k.take_element(pixmap, self.cmyk_sidecar.as_ref());
                if is_paint_operator(op) {
                    let region = knockout_element_region(
                        op,
                        &current_path,
                        gs_stack.current(),
                        base_transform,
                        pixmap,
                    );
                    let element_clip = clip_stack.last().and_then(|c| c.as_deref());
                    // Content in an OFF optional-content group is not painted,
                    // so it has no shape to knock anything out with.
                    let coverage = if excluded_layer_depth > 0 {
                        None
                    } else {
                        knockout_element_coverage(
                            op,
                            &current_path,
                            gs_stack.current(),
                            base_transform,
                            element_clip,
                            pixmap,
                            region,
                            k.coverage_budget(),
                            self.options.thin_lines_at_least_one_pixel,
                        )
                    };
                    k.begin_element(region, coverage, pixmap, self.cmyk_sidecar.as_mut());
                }
            }
            // While a Type 3 `d1` glyph stencil is being painted, colour-
            // setting operators are ignored so the glyph keeps the current
            // fill colour (ISO 32000-1:2008 §9.6.5).
            if self.type3_fill_lock.is_some() && op.is_color_setting() {
                continue;
            }
            match op {
                // Graphics state operators
                Operator::SaveState => {
                    gs_stack.save();
                    // Share the current clip with the new graphics state level.
                    // This is an `Arc` refcount bump, not a mask copy; the new
                    // level may still modify its clip without affecting its
                    // parent, because `apply_pending_clip` un-shares before it
                    // writes.
                    let current_clip = clip_stack.last().cloned().flatten();
                    clip_stack.push(current_clip);
                    log::debug!(
                        "q (SaveState), depth={}, clip_stack depth={}",
                        gs_stack.depth(),
                        clip_stack.len()
                    );
                },
                Operator::RestoreState => {
                    gs_stack.restore();
                    // Restore previous clipping region by popping current level
                    if clip_stack.len() > 1 {
                        clip_stack.pop();
                    }
                    // A `W` still waiting for its path belongs to the state
                    // `Q` discards (§8.4.2, §8.5.4); it must not clip what
                    // follows.
                    deferred_clip = None;
                    pending_clip = None;
                    log::debug!(
                        "Q (RestoreState), depth={}, clip_stack depth={}",
                        gs_stack.depth(),
                        clip_stack.len()
                    );
                },
                Operator::Cm { a, b, c, d, e, f } => {
                    let matrix = Matrix {
                        a: *a,
                        b: *b,
                        c: *c,
                        d: *d,
                        e: *e,
                        f: *f,
                    };
                    let current = gs_stack.current_mut();
                    // PDF spec ISO 32000-1:2008 §8.3.4: cm concatenates as M_cm × CTM
                    current.ctm = matrix.multiply(&current.ctm);
                    log::debug!(
                        "cm: [{}, {}, {}, {}, {}, {}], CTM now: {:?}",
                        a,
                        b,
                        c,
                        d,
                        e,
                        f,
                        current.ctm
                    );
                },

                // Color operators
                Operator::SetFillRgb { r, g, b } => {
                    let gs = gs_stack.current_mut();
                    gs.fill_color_rgb = (*r, *g, *b);
                    gs.fill_color_space = "DeviceRGB".to_string();
                    gs.fill_color_components.clear();
                    gs.fill_color_components.extend_from_slice(&[*r, *g, *b]);
                    // Device-family fill paint: per §11.7.3 the source
                    // covers only the process channels, so any spot ink
                    // identity recorded by a prior /Separation or
                    // /DeviceN paint is no longer the active source.
                    // The sidecar's per-paint spot mirror reads this
                    // empty list as "no spot lane writes for this paint".
                    gs.fill_spot_inks.clear();
                    // ISO 32000-1 §8.6.3: the fill colour and colour
                    // space are coupled — switching to /DeviceRGB
                    // invalidates any prior /DeviceCMYK identity. Failing
                    // to clear `fill_color_cmyk` here means the §11.7.4.3
                    // overprint path would still see the prior paint's
                    // CMYK quadruple as the "current source colour",
                    // producing wrong B(c_b, c_s) = c_s values for the
                    // new RGB paint's region.
                    gs.fill_color_cmyk = None;
                    log::debug!("SetFillRgb: [{}, {}, {}]", r, g, b);
                },
                Operator::SetStrokeRgb { r, g, b } => {
                    let gs = gs_stack.current_mut();
                    gs.stroke_color_rgb = (*r, *g, *b);
                    gs.stroke_color_space = "DeviceRGB".to_string();
                    gs.stroke_color_components.clear();
                    gs.stroke_color_components.extend_from_slice(&[*r, *g, *b]);
                    gs.stroke_spot_inks.clear();
                    gs.stroke_color_cmyk = None;
                    log::debug!("SetStrokeRgb: [{}, {}, {}]", r, g, b);
                },
                Operator::SetFillGray { gray } => {
                    let g = *gray;
                    let gs = gs_stack.current_mut();
                    gs.fill_color_rgb = (g, g, g);
                    gs.fill_color_space = "DeviceGray".to_string();
                    gs.fill_color_components.clear();
                    gs.fill_color_components.push(g);
                    gs.fill_spot_inks.clear();
                    gs.fill_color_cmyk = None;
                    log::debug!("SetFillGray: {}", g);
                },
                Operator::SetStrokeGray { gray } => {
                    let g = *gray;
                    let gs = gs_stack.current_mut();
                    gs.stroke_color_rgb = (g, g, g);
                    gs.stroke_color_space = "DeviceGray".to_string();
                    gs.stroke_color_components.clear();
                    gs.stroke_color_components.push(g);
                    gs.stroke_spot_inks.clear();
                    gs.stroke_color_cmyk = None;
                    log::debug!("SetStrokeGray: {}", g);
                },
                Operator::SetFillCmyk { c, m, y, k } => {
                    // Convert CMYK to RGB
                    let (r, g, b) = cmyk_to_rgb(*c, *m, *y, *k);
                    let gs = gs_stack.current_mut();
                    gs.fill_color_rgb = (r, g, b);
                    gs.fill_color_cmyk = Some((*c, *m, *y, *k));
                    gs.fill_color_space = "DeviceCMYK".to_string();
                    gs.fill_color_components.clear();
                    gs.fill_color_components
                        .extend_from_slice(&[*c, *m, *y, *k]);
                    gs.fill_spot_inks.clear();
                    log::debug!("SetFillCmyk: [{}, {}, {}, {}] -> {:?}", c, m, y, k, (r, g, b));
                },
                Operator::SetStrokeCmyk { c, m, y, k } => {
                    let (r, g, b) = cmyk_to_rgb(*c, *m, *y, *k);
                    let gs = gs_stack.current_mut();
                    gs.stroke_color_rgb = (r, g, b);
                    gs.stroke_color_cmyk = Some((*c, *m, *y, *k));
                    gs.stroke_color_space = "DeviceCMYK".to_string();
                    gs.stroke_color_components.clear();
                    gs.stroke_color_components
                        .extend_from_slice(&[*c, *m, *y, *k]);
                    gs.stroke_spot_inks.clear();
                    log::debug!("SetStrokeCmyk: [{}, {}, {}, {}] -> {:?}", c, m, y, k, (r, g, b));
                },

                // Color space operators
                Operator::SetFillColorSpace { name } => {
                    // ISO 32000-1 §8.6.8: the `cs` operator shall also
                    // set the current colour to its initial value, which
                    // depends on the colour space. For Separation /
                    // DeviceN the initial tint is 1.0 per colorant
                    // (§8.6.6.4 / §8.6.6.5); for DeviceCMYK the initial
                    // colour is (0, 0, 0, 1); device-family RGB / Gray
                    // start at all-zeros. Failing to reset the colour
                    // here means a paint after `cs /CS_B` without an
                    // intervening `scn` would carry the prior space's
                    // identity and tint, including its spot ink list —
                    // round 2 QA pinned that the spot mirror would then
                    // write the prior /CS_A's spot lane.
                    let resolved = self.color_spaces.get(name).cloned();
                    // §10.7.3: the §8.6.8 initial-colour evaluation runs an
                    // ICC retarget for DeviceN /Process /ICCBased; thread
                    // the live gs intent through so a prior `/Perceptual ri`
                    // / ExtGState /RI propagates into the retarget tag pick.
                    let intent_for_initial = crate::color::RenderingIntent::from_pdf_name(
                        &gs_stack.current().rendering_intent,
                    );
                    let initial = sidecar_mod::initial_colour_for_space(
                        name,
                        resolved.as_ref(),
                        doc,
                        intent_for_initial,
                        Some(&self.icc_transform_cache),
                    );
                    let gs = gs_stack.current_mut();
                    gs.fill_color_space = name.clone();
                    gs.fill_color_rgb = initial.rgb;
                    gs.fill_color_cmyk = initial.cmyk;
                    gs.fill_color_components.clear();
                    gs.fill_color_components
                        .extend_from_slice(&initial.components);
                    gs.fill_spot_inks = initial.spot_inks;
                    // Selecting a colour space clears any previously selected
                    // fill pattern; a fresh scn must re-name it (§8.7.3).
                    gs.fill_pattern_name = None;
                    log::debug!("SetFillColorSpace: {}", name);
                },
                Operator::SetStrokeColorSpace { name } => {
                    let resolved = self.color_spaces.get(name).cloned();
                    let intent_for_initial = crate::color::RenderingIntent::from_pdf_name(
                        &gs_stack.current().rendering_intent,
                    );
                    let initial = sidecar_mod::initial_colour_for_space(
                        name,
                        resolved.as_ref(),
                        doc,
                        intent_for_initial,
                        Some(&self.icc_transform_cache),
                    );
                    let gs = gs_stack.current_mut();
                    gs.stroke_color_space = name.clone();
                    gs.stroke_color_rgb = initial.rgb;
                    gs.stroke_color_cmyk = initial.cmyk;
                    gs.stroke_color_components.clear();
                    gs.stroke_color_components
                        .extend_from_slice(&initial.components);
                    gs.stroke_spot_inks = initial.spot_inks;
                    // Same rule as the fill side: selecting a colour space
                    // clears any previously selected stroke pattern, and a
                    // fresh SCN must re-name it (§8.7.3).
                    gs.stroke_pattern_name = None;
                },
                Operator::SetFillColor { components } => {
                    let gs = gs_stack.current_mut();
                    let space_name = gs.fill_color_space.clone();
                    let resolved_space = self.color_spaces.get(&space_name);
                    gs.fill_color_components.clear();
                    gs.fill_color_components.extend_from_slice(components);
                    // ISO 32000-1 §8.6.3 + §11.7.4.3: `sc` mutates the
                    // current fill colour for the active colour space.
                    // Clear any stale CMYK identity left over from a
                    // prior DeviceCMYK paint; the DeviceCMYK arm below
                    // refills it. Without this clear, a SetFillColor on
                    // a non-CMYK space leaves the prior CMYK quadruple
                    // visible to the §11.7.4.3 overprint path and
                    // corrupts the per-channel B(c_b, c_s) result.
                    gs.fill_color_cmyk = None;

                    match space_name.as_str() {
                        "DeviceGray" | "G" if !components.is_empty() => {
                            let g = components[0];
                            gs.fill_color_rgb = (g, g, g);
                        },
                        "DeviceRGB" | "RGB" if components.len() >= 3 => {
                            gs.fill_color_rgb = (components[0], components[1], components[2]);
                        },
                        "DeviceCMYK" | "CMYK" if components.len() >= 4 => {
                            gs.fill_color_rgb = cmyk_to_rgb(
                                components[0],
                                components[1],
                                components[2],
                                components[3],
                            );
                            gs.fill_color_cmyk =
                                Some((components[0], components[1], components[2], components[3]));
                        },
                        _ => {
                            let mut handled = false;
                            if let Some(rs) = resolved_space {
                                if let Some(arr) = rs.as_array() {
                                    if let Some(type_name) = arr.first().and_then(|o| o.as_name()) {
                                        match type_name {
                                            "ICCBased" if arr.len() > 1 => {
                                                if let Ok(dict_obj) = doc.resolve_object(&arr[1]) {
                                                    if let Some(dict) = dict_obj.as_dict() {
                                                        let n = dict
                                                            .get("N")
                                                            .and_then(|o| o.as_integer())
                                                            .unwrap_or(3);
                                                        match n {
                                                            1 if !components.is_empty() => {
                                                                let g = components[0];
                                                                gs.fill_color_rgb = (g, g, g);
                                                                handled = true;
                                                            },
                                                            3 if components.len() >= 3 => {
                                                                gs.fill_color_rgb = (
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                );
                                                                handled = true;
                                                            },
                                                            4 if components.len() >= 4 => {
                                                                gs.fill_color_rgb = cmyk_to_rgb(
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                    components[3],
                                                                );
                                                                handled = true;
                                                            },
                                                            _ => {},
                                                        }
                                                    }
                                                }
                                            },
                                            "Separation" | "DeviceN" => {
                                                // Inline Separation/DeviceN evaluation used to
                                                // live here as a partial reimplementation of the
                                                // colour-resolver's tint-transform path. Wave 5
                                                // promoted the pipeline to the single source of
                                                // truth — the pipeline runs the full Type 2 / 3 /
                                                // 4 evaluator at paint time and splices the
                                                // resulting RGBA via pipeline_resolve_paint_gs.
                                                // The dispatcher just records the components on
                                                // gs.fill_color_components above; the pipeline
                                                // reads those when the paint op fires. Setting
                                                // gs.fill_color_rgb here would only seed the
                                                // rgba_matches short-circuit, and an inline
                                                // approximation would be wrong for any Type 4 or
                                                // Type 3 tint transform — pin it as "handled"
                                                // (no fallback gray write) and let the pipeline
                                                // own the colour.
                                                handled = true;
                                            },
                                            "Indexed" => {
                                                if !components.is_empty() {
                                                    let g = components[0] / 255.0;
                                                    gs.fill_color_rgb = (g, g, g);
                                                    handled = true;
                                                }
                                            },
                                            _ => {},
                                        }
                                    }
                                }
                            }

                            if !handled && !components.is_empty() {
                                let g = components[0];
                                gs.fill_color_rgb = (g, g, g);
                            }
                        },
                    }
                    // Per ISO 32000-1 §8.6.6.4 / §8.6.6.5: when the fill
                    // colour space is /Separation or /DeviceN, record the
                    // colorant names + tints for the sidecar's per-paint
                    // spot lane mirror. Other spaces clear the slot so a
                    // subsequent paint does not inherit stale spot data
                    // from a prior /Separation set.
                    gs.fill_spot_inks = resolved_space
                        .map(|rs| {
                            crate::rendering::sidecar::extract_paint_spot_inks(rs, components, doc)
                        })
                        .unwrap_or_default();
                    log::debug!(
                        "SetFillColor: {} {:?} -> {:?}",
                        space_name,
                        components,
                        gs.fill_color_rgb
                    );
                },
                Operator::SetStrokeColor { components } => {
                    let gs = gs_stack.current_mut();
                    let space_name = gs.stroke_color_space.clone();
                    let resolved_space = self.color_spaces.get(&space_name);
                    gs.stroke_color_components.clear();
                    gs.stroke_color_components.extend_from_slice(components);
                    gs.stroke_color_cmyk = None;

                    match space_name.as_str() {
                        "DeviceGray" | "G" if !components.is_empty() => {
                            let g = components[0];
                            gs.stroke_color_rgb = (g, g, g);
                        },
                        "DeviceRGB" | "RGB" if components.len() >= 3 => {
                            gs.stroke_color_rgb = (components[0], components[1], components[2]);
                        },
                        "DeviceCMYK" | "CMYK" if components.len() >= 4 => {
                            gs.stroke_color_rgb = cmyk_to_rgb(
                                components[0],
                                components[1],
                                components[2],
                                components[3],
                            );
                            gs.stroke_color_cmyk =
                                Some((components[0], components[1], components[2], components[3]));
                        },
                        _ => {
                            let mut handled = false;
                            if let Some(rs) = resolved_space {
                                if let Some(arr) = rs.as_array() {
                                    if let Some(type_name) = arr.first().and_then(|o| o.as_name()) {
                                        match type_name {
                                            "ICCBased" if arr.len() > 1 => {
                                                if let Ok(dict_obj) = doc.resolve_object(&arr[1]) {
                                                    if let Some(dict) = dict_obj.as_dict() {
                                                        let n = dict
                                                            .get("N")
                                                            .and_then(|o| o.as_integer())
                                                            .unwrap_or(3);
                                                        match n {
                                                            1 if !components.is_empty() => {
                                                                let g = components[0];
                                                                gs.stroke_color_rgb = (g, g, g);
                                                                handled = true;
                                                            },
                                                            3 if components.len() >= 3 => {
                                                                gs.stroke_color_rgb = (
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                );
                                                                handled = true;
                                                            },
                                                            4 if components.len() >= 4 => {
                                                                gs.stroke_color_rgb = cmyk_to_rgb(
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                    components[3],
                                                                );
                                                                handled = true;
                                                            },
                                                            _ => {},
                                                        }
                                                    }
                                                }
                                            },
                                            _ => {},
                                        }
                                    }
                                }
                            }
                            if !handled && !components.is_empty() {
                                let g = components[0];
                                gs.stroke_color_rgb = (g, g, g);
                            }
                        },
                    }
                    gs.stroke_spot_inks = resolved_space
                        .map(|rs| {
                            crate::rendering::sidecar::extract_paint_spot_inks(rs, components, doc)
                        })
                        .unwrap_or_default();
                    log::debug!(
                        "SetStrokeColor: {} {:?} -> {:?}",
                        space_name,
                        components,
                        gs.stroke_color_rgb
                    );
                },
                Operator::SetFillColorN { components, name } => {
                    let gs = gs_stack.current_mut();
                    // §8.6.8 Table 74 gives scn a name operand for one thing:
                    // "name shall be the name of an entry in the Pattern
                    // subdictionary". A name cannot be a colour component, so
                    // a scn carrying one selects that pattern even when no
                    // /Pattern cs preceded it — pdfium's reading. Dropping the
                    // name left the default black in force, and a page whose
                    // only fill named a pattern with an undrawable shading
                    // came out solid black where pdfium paints nothing
                    //. The space is switched so the fill routes to
                    // the pattern rasteriser like any Pattern-space fill.
                    if name.is_some() && !self.is_pattern_space(&gs.fill_color_space) {
                        gs.fill_color_space = "Pattern".to_string();
                    }
                    let space_name = gs.fill_color_space.clone();
                    let resolved_space = self.color_spaces.get(&space_name);
                    let is_pattern = self.is_pattern_space(&space_name);
                    gs.fill_color_components.clear();
                    gs.fill_color_components.extend_from_slice(components);
                    gs.fill_color_cmyk = None;
                    // §8.7.3: retain the pattern name for the Fill path when the
                    // active fill space is /Pattern; clear it otherwise so a
                    // later device-colour scn cannot paint a stale pattern.
                    gs.fill_pattern_name = if is_pattern {
                        name.as_ref().map(|n| n.as_str().to_string())
                    } else {
                        None
                    };

                    match space_name.as_str() {
                        "DeviceGray" | "G" if !components.is_empty() => {
                            let g = components[0];
                            gs.fill_color_rgb = (g, g, g);
                        },
                        "DeviceRGB" | "RGB" if components.len() >= 3 => {
                            gs.fill_color_rgb = (components[0], components[1], components[2]);
                        },
                        "DeviceCMYK" | "CMYK" if components.len() >= 4 => {
                            gs.fill_color_rgb = cmyk_to_rgb(
                                components[0],
                                components[1],
                                components[2],
                                components[3],
                            );
                            gs.fill_color_cmyk =
                                Some((components[0], components[1], components[2], components[3]));
                        },
                        _ => {
                            let mut handled = false;
                            if let Some(rs) = resolved_space {
                                if let Some(arr) = rs.as_array() {
                                    if let Some(type_name) = arr.first().and_then(|o| o.as_name()) {
                                        match type_name {
                                            "ICCBased" if arr.len() > 1 => {
                                                if let Ok(dict_obj) = doc.resolve_object(&arr[1]) {
                                                    if let Some(dict) = dict_obj.as_dict() {
                                                        let n = dict
                                                            .get("N")
                                                            .and_then(|o| o.as_integer())
                                                            .unwrap_or(3);
                                                        match n {
                                                            1 if !components.is_empty() => {
                                                                let g = components[0];
                                                                gs.fill_color_rgb = (g, g, g);
                                                                handled = true;
                                                            },
                                                            3 if components.len() >= 3 => {
                                                                gs.fill_color_rgb = (
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                );
                                                                handled = true;
                                                            },
                                                            4 if components.len() >= 4 => {
                                                                gs.fill_color_rgb = cmyk_to_rgb(
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                    components[3],
                                                                );
                                                                handled = true;
                                                            },
                                                            _ => {},
                                                        }
                                                    }
                                                }
                                            },
                                            "Separation" | "DeviceN" => {
                                                // Pipeline owns the colour at paint time —
                                                // see the matching comment in the SetFillColor
                                                // arm above. The dispatcher just records the
                                                // components for the pipeline to read.
                                                //
                                                // BUT: §11.7.4.3 CompatibleOverprint reads
                                                // `gs.fill_color_cmyk` (when populated) /
                                                // `gs.fill_color_rgb` to recover the source
                                                // CMYK for the `B(c_b, c_s)` blend function.
                                                // A DeviceN paint that declares /Process
                                                // attribution (§8.6.6.5) carries process
                                                // colorants directly in its source tints; we
                                                // must populate the graphics-state CMYK
                                                // identity here, otherwise the overprint
                                                // dispatcher reads the stale post-`cs`
                                                // initial `(0,0,0)` RGB and produces a
                                                // constant `(1,1,1,0)` source CMYK
                                                // regardless of actual scn tints.
                                                if type_name == "DeviceN" {
                                                    let intent_for_extract =
                                                        crate::color::RenderingIntent::from_pdf_name(
                                                            &gs.rendering_intent,
                                                        );
                                                    if let Some(cmyk) =
                                                        crate::rendering::sidecar::extract_process_paint_cmyk(
                                                            rs,
                                                            components,
                                                            doc,
                                                            intent_for_extract,
                                                            Some(&self.icc_transform_cache),
                                                        )
                                                    {
                                                        gs.fill_color_cmyk = Some(cmyk);
                                                        gs.fill_color_rgb = cmyk_to_rgb(
                                                            cmyk.0, cmyk.1, cmyk.2, cmyk.3,
                                                        );
                                                    }
                                                }
                                                handled = true;
                                            },
                                            "Indexed" => {
                                                // Pipeline's resolve_indexed handles index/255
                                                // gray fallback at paint time. The inline path
                                                // used to set gs.fill_color_rgb here to seed
                                                // the rgba_matches short-circuit; the pipeline
                                                // now produces the same value unconditionally,
                                                // so the short-circuit either fires or the
                                                // splice clone runs — either way the colour is
                                                // correct.
                                                handled = true;
                                            },
                                            "Pattern" if arr.len() > 1 => {
                                                // Uncoloured tiling pattern (PaintType 2). ISO
                                                // 32000-1:2008 8.7.3.3: the pattern cell has no
                                                // colour of its own, and the operands preceding
                                                // the pattern name are components in the
                                                // *underlying* colour space, which is the second
                                                // element of the [/Pattern base] array. Table 74's
                                                // scn row says the same.
                                                //
                                                // Without this arm the array fell through to the
                                                // grey fallback below, which reads components[0]
                                                // as a grey level: `0 0 1 /P scn` — pure blue —
                                                // became (0,0,0) and the stencil poured black,
                                                // rendering as grey once the cell's own coverage
                                                // was applied. `arr.len() > 1` leaves the bare
                                                // /Pattern and [/Pattern] forms to the existing
                                                // behaviour, since they name no underlying space.
                                                if let Some(rgb) = self.uncoloured_pattern_rgb(
                                                    doc, &arr[1], components,
                                                ) {
                                                    gs.fill_color_rgb = rgb;
                                                    handled = true;
                                                }
                                            },
                                            _ => {},
                                        }
                                    }
                                }
                            }
                            if !handled && !components.is_empty() {
                                let g = components[0];
                                gs.fill_color_rgb = (g, g, g);
                            }
                        },
                    }
                    gs.fill_spot_inks = resolved_space
                        .map(|rs| {
                            crate::rendering::sidecar::extract_paint_spot_inks(rs, components, doc)
                        })
                        .unwrap_or_default();
                    log::debug!(
                        "SetFillColorN: {} {:?} -> {:?}",
                        space_name,
                        components,
                        gs.fill_color_rgb
                    );
                },
                Operator::SetStrokeColorN { components, name } => {
                    // A name operand selects a pattern whatever the declared
                    // space — see `SetFillColorN`.
                    if name.is_some()
                        && !self.is_pattern_space(&gs_stack.current().stroke_color_space)
                    {
                        gs_stack.current_mut().stroke_color_space = "Pattern".to_string();
                    }
                    let space_name = gs_stack.current().stroke_color_space.clone();
                    let is_pattern = self.is_pattern_space(&space_name);
                    let resolved_space = self.color_spaces.get(&space_name);
                    let gs = gs_stack.current_mut();
                    gs.stroke_color_components.clear();
                    gs.stroke_color_components.extend_from_slice(components);
                    gs.stroke_color_cmyk = None;
                    // §8.7.3: retain the pattern name for the stroke path when
                    // the active stroking space is /Pattern; clear it otherwise
                    // so a later device-colour SCN cannot paint a stale one.
                    gs.stroke_pattern_name = if is_pattern {
                        name.as_ref().map(|n| n.as_str().to_string())
                    } else {
                        None
                    };
                    match space_name.as_str() {
                        "DeviceGray" | "G" if !components.is_empty() => {
                            let g = components[0];
                            gs.stroke_color_rgb = (g, g, g);
                        },
                        "DeviceRGB" | "RGB" if components.len() >= 3 => {
                            gs.stroke_color_rgb = (components[0], components[1], components[2]);
                        },
                        "DeviceCMYK" | "CMYK" if components.len() >= 4 => {
                            gs.stroke_color_rgb = cmyk_to_rgb(
                                components[0],
                                components[1],
                                components[2],
                                components[3],
                            );
                            gs.stroke_color_cmyk =
                                Some((components[0], components[1], components[2], components[3]));
                        },
                        _ => {
                            let mut handled = false;
                            if let Some(rs) = resolved_space {
                                if let Some(arr) = rs.as_array() {
                                    if let Some(type_name) = arr.first().and_then(|o| o.as_name()) {
                                        match type_name {
                                            "ICCBased" if arr.len() > 1 => {
                                                if let Ok(dict_obj) = doc.resolve_object(&arr[1]) {
                                                    if let Some(dict) = dict_obj.as_dict() {
                                                        let n = dict
                                                            .get("N")
                                                            .and_then(|o| o.as_integer())
                                                            .unwrap_or(3);
                                                        match n {
                                                            1 if !components.is_empty() => {
                                                                let g = components[0];
                                                                gs.stroke_color_rgb = (g, g, g);
                                                                handled = true;
                                                            },
                                                            3 if components.len() >= 3 => {
                                                                gs.stroke_color_rgb = (
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                );
                                                                handled = true;
                                                            },
                                                            4 if components.len() >= 4 => {
                                                                gs.stroke_color_rgb = cmyk_to_rgb(
                                                                    components[0],
                                                                    components[1],
                                                                    components[2],
                                                                    components[3],
                                                                );
                                                                handled = true;
                                                            },
                                                            _ => {},
                                                        }
                                                    }
                                                }
                                            },
                                            "Separation" | "DeviceN" => {
                                                // Pipeline owns the colour at paint time —
                                                // see the matching comment in the SetFillColor
                                                // arm. The §11.7.4.3 CompatibleOverprint
                                                // source-CMYK reconstruction for /Process-
                                                // attributed DeviceN runs the same way as the
                                                // fill side; see the comment in
                                                // `SetFillColorN` above.
                                                if type_name == "DeviceN" {
                                                    let intent_for_extract =
                                                        crate::color::RenderingIntent::from_pdf_name(
                                                            &gs.rendering_intent,
                                                        );
                                                    if let Some(cmyk) =
                                                        crate::rendering::sidecar::extract_process_paint_cmyk(
                                                            rs,
                                                            components,
                                                            doc,
                                                            intent_for_extract,
                                                            Some(&self.icc_transform_cache),
                                                        )
                                                    {
                                                        gs.stroke_color_cmyk = Some(cmyk);
                                                        gs.stroke_color_rgb = cmyk_to_rgb(
                                                            cmyk.0, cmyk.1, cmyk.2, cmyk.3,
                                                        );
                                                    }
                                                }
                                                handled = true;
                                            },
                                            "Indexed" => {
                                                // Pipeline's resolve_indexed handles
                                                // index/255 gray fallback at paint time.
                                                handled = true;
                                            },
                                            "Pattern" if arr.len() > 1 => {
                                                // Uncoloured tiling pattern as a stroking
                                                // colour: the SCN operands are a colour in
                                                // the underlying space, as for scn.
                                                if let Some(rgb) = self.uncoloured_pattern_rgb(
                                                    doc, &arr[1], components,
                                                ) {
                                                    gs.stroke_color_rgb = rgb;
                                                    handled = true;
                                                }
                                            },
                                            _ => {},
                                        }
                                    }
                                }
                            }
                            if !handled && !components.is_empty() {
                                let g = components[0];
                                gs.stroke_color_rgb = (g, g, g);
                            }
                        },
                    }
                    gs.stroke_spot_inks = resolved_space
                        .map(|rs| {
                            crate::rendering::sidecar::extract_paint_spot_inks(rs, components, doc)
                        })
                        .unwrap_or_default();
                    log::debug!(
                        "SetStrokeColorN: {} {:?} -> {:?}",
                        space_name,
                        components,
                        gs.stroke_color_rgb
                    );
                },

                // Line style operators
                // §8.4.3.2: a width below 0 is forced into range (Annex C).
                Operator::SetLineWidth { width } => {
                    gs_stack.current_mut().line_width = width.max(0.0);
                },
                Operator::SetLineCap { cap_style } => {
                    gs_stack.current_mut().line_cap = *cap_style;
                },
                Operator::SetLineJoin { join_style } => {
                    gs_stack.current_mut().line_join = *join_style;
                },
                Operator::SetMiterLimit { limit } => {
                    gs_stack.current_mut().miter_limit = *limit;
                },
                Operator::SetDash { array, phase } => {
                    gs_stack.current_mut().set_dash_pattern(array, *phase);
                },
                Operator::SetRenderingIntent { intent } => {
                    // ISO 32000-1:2008 §8.6.5.8, "Rendering Intents" — the
                    // clause Table 58's `rendering intent` parameter and
                    // Table 57's `ri` operator both name. (This cited §10.7.3,
                    // which the standard does not have.) Updates
                    // the graphics-state rendering-intent string; the
                    // colour stage reads `gs.rendering_intent` and
                    // dispatches qcms with the matching intent
                    // (`crate::color::RenderingIntent::from_pdf_name`
                    // maps unknown names back to /RelativeColorimetric
                    // per the spec's "unrecognised → relative" rule).
                    // Without this dispatch the parser would update
                    // the operator stream but the gs.rendering_intent
                    // field would stay at its default forever; the
                    // CMYK transform cache would collapse every
                    // intent's paint into a single shared entry.
                    gs_stack.current_mut().rendering_intent = intent.clone();
                },

                // Path construction
                Operator::MoveTo { x, y } => {
                    current_path.move_to(*x, *y);
                },
                Operator::LineTo { x, y } => {
                    current_path.line_to(*x, *y);
                },
                Operator::CurveTo {
                    x1,
                    y1,
                    x2,
                    y2,
                    x3,
                    y3,
                } => {
                    current_path.cubic_to(*x1, *y1, *x2, *y2, *x3, *y3);
                },
                Operator::CurveToV { x2, y2, x3, y3 } => {
                    if let Some(last) = current_path.last_point() {
                        current_path.cubic_to(last.x, last.y, *x2, *y2, *x3, *y3);
                    }
                },
                Operator::CurveToY { x1, y1, x3, y3 } => {
                    current_path.cubic_to(*x1, *y1, *x3, *y3, *x3, *y3);
                },
                Operator::Rectangle {
                    x,
                    y,
                    width,
                    height,
                } => {
                    // §8.5.2.1, Table 59 defines `x y width height re` as the
                    // subpath
                    //
                    //     x y m  (x+width) y l  (x+width) (y+height) l
                    //     x (y+height) l  h
                    //
                    // so the SIGN of each dimension decides the order the four
                    // corners are visited, not merely the extent covered. That
                    // order is the subpath's direction, and §8.5.3.3.2 makes
                    // direction load-bearing: the nonzero winding rule counts
                    // "one for each time it crosses the path from left to right
                    // and one for each time it crosses right to left", so a
                    // subpath walked the other way cancels one walked this way.
                    //
                    // Normalising to a positive-extent rect and handing it to
                    // `push_rect` — which emits one canonical direction —
                    // discarded that. Both rectangles of a hollow frame (an
                    // outer one and an inner one with one dimension's sign
                    // flipped) then wound the same way, nothing cancelled, and
                    // the frame filled SOLID. On a paper's figure page that is
                    // a pale grey frame painted over the figure, which erased
                    // photographs that had already been blitted correctly —
                    // the page's figures came out as white boxes.
                    //
                    // Emit the four corners in the order the operator names.
                    // Degenerate rectangles are still skipped, exactly as the
                    // `Rect::from_xywh` guard skipped them, so a zero-extent
                    // `re` keeps its current behaviour.
                    // Table 59: `re` appends m/l/l/l/h whatever its size. A
                    // rectangle of zero width or height is still a path: stroked
                    // it is a rule, and as a clip it hides everything.
                    let finite =
                        x.is_finite() && y.is_finite() && width.is_finite() && height.is_finite();
                    if finite {
                        current_path.move_to(*x, *y);
                        current_path.line_to(x + width, *y);
                        current_path.line_to(x + width, y + height);
                        current_path.line_to(*x, y + height);
                        current_path.close();
                    }
                },
                Operator::ClosePath => {
                    current_path.close();
                },

                // Path painting — suppressed when inside an excluded OCG layer
                Operator::Stroke | Operator::CloseAndStroke => {
                    // `s` closes the subpath first (Table 60).
                    if matches!(op, Operator::CloseAndStroke) {
                        current_path.close();
                    }
                    // §8.11.3.2: the clip applies even inside hidden content.
                    materialise_deferred_clip(&mut pending_clip, &mut deferred_clip, &current_path);
                    if excluded_layer_depth == 0 {
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        if let Some(path) = current_path.finish().filter(|path| {
                            let gs = gs_stack.current();
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            !Self::path_paint_misses_canvas(path, transform, Some(gs), pixmap)
                        }) {
                            let gs_clone = gs_stack.current().clone();
                            // Stroke side mirrors the path-fill routing —
                            // route through the pipeline so Type 4 Separation
                            // strokes resolve correctly. Line width / cap /
                            // join / dash come from the cloned `gs`
                            // unchanged, so the stroke geometry is unaffected
                            // by the colour splice.
                            let spliced = self.pipeline_resolve_paint_gs(
                                doc,
                                &gs_clone,
                                PipelinePaintKind::PathStroke,
                            );
                            let render_gs: &GraphicsState = spliced.as_ref().unwrap_or(&gs_clone);
                            let transform = combine_transforms(base_transform, &gs_clone.ctm);
                            let smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                            let smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                            let overprint_snap = self.overprint_snapshot(pixmap, &gs_clone, false);
                            let cmyk_compose_snap =
                                self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, false);
                            let cmyk_sidecar_snap =
                                self.cmyk_sidecar_snapshot(pixmap, &gs_clone, false);
                            let rgb_sidecar_snap =
                                self.cmyk_sidecar_snapshot_for_rgb_paint(pixmap, &gs_clone, false);
                            let cmyk_coverage =
                                self.rasterise_stroke_coverage(&path, transform, &gs_clone, clip);
                            if !self.stroke_with_pattern(
                                pixmap,
                                &path,
                                base_transform,
                                transform,
                                &gs_clone,
                                clip,
                                doc,
                                page_num,
                                resources,
                            )? {
                                self.path_rasterizer
                                    .stroke_path_clipped(pixmap, &path, transform, render_gs, clip);
                            }
                            if let Some(snap) = cmyk_compose_snap {
                                self.apply_cmyk_compose_after_paint_with_coverage(
                                    pixmap,
                                    &snap,
                                    cmyk_coverage.as_deref(),
                                    &gs_clone,
                                    doc,
                                    false,
                                );
                            }
                            if let Some(snap) = overprint_snap {
                                self.apply_overprint_after_paint_with_coverage(
                                    pixmap,
                                    &snap,
                                    cmyk_coverage.as_deref(),
                                    &gs_clone,
                                    doc,
                                    false,
                                );
                            }
                            if let Some(snap) = cmyk_sidecar_snap {
                                self.mirror_cmyk_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    cmyk_coverage.as_deref(),
                                    &gs_clone,
                                    doc,
                                    false,
                                );
                            }
                            if let Some(snap) = rgb_sidecar_snap {
                                self.mirror_rgb_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    cmyk_coverage.as_deref(),
                                    &gs_clone,
                                    doc,
                                    false,
                                );
                            }
                            self.mirror_spot_paint_into_sidecar_with_coverage(
                                pixmap,
                                &[],
                                cmyk_coverage.as_deref(),
                                &gs_clone,
                                false,
                            );
                            if let Some(snap) = smask_snap {
                                self.apply_smask_after_paint(
                                    pixmap,
                                    &snap,
                                    smask_spot_snap.as_deref(),
                                    &gs_clone,
                                    doc,
                                    page_num,
                                    resources,
                                    base_transform,
                                )?;
                            }
                        }
                    } else {
                        let _ = current_path.finish();
                    }
                    // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                    // operator has painted, so the new clip is applied here, after
                    // the paint above used the clip that was in force before it.
                    apply_pending_clip(
                        &mut pending_clip,
                        &mut clip_stack,
                        pixmap,
                        base_transform,
                        &gs_stack,
                    );
                    current_path = PathBuilder::new();
                },
                Operator::Fill => {
                    // §8.11.3.2: the clip applies even inside hidden content.
                    materialise_deferred_clip(&mut pending_clip, &mut deferred_clip, &current_path);
                    if excluded_layer_depth == 0 {
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        if let Some(path) = current_path.finish().filter(|path| {
                            let gs = gs_stack.current();
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            !Self::path_paint_misses_canvas(path, transform, None, pixmap)
                        }) {
                            let gs_clone = gs_stack.current().clone();
                            // Resolve the active fill colour through the
                            // pipeline (PostScript Type 4 tint transforms,
                            // ICCBased N=4, etc.) and splice the resulting
                            // RGBA into a transient GraphicsState copy the
                            // rasteriser consumes.
                            let spliced = self.pipeline_resolve_paint_gs(
                                doc,
                                &gs_clone,
                                PipelinePaintKind::PathFill,
                            );
                            let render_gs: &GraphicsState = spliced.as_ref().unwrap_or(&gs_clone);
                            let transform = combine_transforms(base_transform, &gs_clone.ctm);
                            // §8.7.3: a Pattern-space fill routes to the
                            // tiling-pattern rasteriser first. When it paints
                            // the region the solid-colour paint below is
                            // skipped; unsupported/shading patterns return
                            // false and fall through to the solid fallback.
                            // §8.7.3: a Pattern-space fill routes to the tiling
                            // rasteriser; a shading pattern (PatternType 2) is
                            // not yet implemented and falls through to the
                            // solid paint below.
                            //
                            // Do NOT turn that fallthrough into "paint
                            // nothing". It looks right — the operands of an
                            // `scn` in a Pattern space name a pattern rather
                            // than a colour — and real pages say otherwise:
                            // skipping blanked shading-pattern pages that four
                            // renderers agree on, several of which the
                            // fallback had been matching closely. In a `[/Pattern <base>]` space `scn`
                            // carries base-space components alongside the
                            // name, and painting those approximates the
                            // gradient far better than painting nothing.
                            // The real fix is to paint the shading.
                            let pattern_space_fill = gs_clone.fill_pattern_name.is_some()
                                && self.is_pattern_space(&gs_clone.fill_color_space);
                            // §11.6.4.3: the soft mask "shall be used to modify
                            // the results of subsequent painting operations" —
                            // subsequent painting operations, with no exception
                            // for how the colour was arrived at. The pattern
                            // route paints, so its snapshot has to be taken
                            // BEFORE it runs, and applied after. Without this a
                            // shading-pattern fill ignored its mask outright:
                            // `fill_with_tiling_pattern` forwards
                            // `/PatternType 2` to
                            // `paint_shading_pattern_through_mask` and returns
                            // its success, and neither consults `gs.smask` —
                            // the `mask` there is the filled path's coverage.
                            let pattern_smask_snap = if pattern_space_fill {
                                self.smask_snapshot(pixmap, &gs_clone)
                            } else {
                                None
                            };
                            let pattern_smask_spot_snap = if pattern_space_fill {
                                self.smask_spot_snapshot(&gs_clone)
                            } else {
                                None
                            };
                            if pattern_space_fill
                                && self.fill_with_tiling_pattern(
                                    pixmap,
                                    PatternShape::Path {
                                        path: &path,
                                        transform,
                                        fill_rule: tiny_skia::FillRule::Winding,
                                    },
                                    base_transform,
                                    clip,
                                    &gs_clone,
                                    PaintSide::Fill,
                                    doc,
                                    page_num,
                                    resources,
                                )?
                            {
                                // Painted by the tiling pattern — still modulate.
                                if let Some(snap) = pattern_smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        pattern_smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            } else {
                                // §11.4.7 + §11.7.4: snapshot before the
                                // paint so the post-paint modulators can
                                // blend the backdrop (snapshot) with the
                                // painted result.
                                let smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                                let smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                                let overprint_snap =
                                    self.overprint_snapshot(pixmap, &gs_clone, true);
                                let cmyk_compose_snap =
                                    self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, true);
                                let cmyk_sidecar_snap =
                                    self.cmyk_sidecar_snapshot(pixmap, &gs_clone, true);
                                let rgb_sidecar_snap = self
                                    .cmyk_sidecar_snapshot_for_rgb_paint(pixmap, &gs_clone, true);
                                let cmyk_coverage = self.rasterise_fill_coverage(
                                    &path,
                                    transform,
                                    tiny_skia::FillRule::Winding,
                                    clip,
                                );
                                self.path_rasterizer.fill_path_clipped(
                                    pixmap,
                                    &path,
                                    transform,
                                    render_gs,
                                    tiny_skia::FillRule::Winding,
                                    clip,
                                );
                                if let Some(snap) = cmyk_compose_snap {
                                    self.apply_cmyk_compose_after_paint_with_coverage(
                                        pixmap,
                                        &snap,
                                        cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        doc,
                                        true,
                                    );
                                }
                                if let Some(snap) = overprint_snap {
                                    self.apply_overprint_after_paint_with_coverage(
                                        pixmap,
                                        &snap,
                                        cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        doc,
                                        true,
                                    );
                                }
                                if let Some(snap) = cmyk_sidecar_snap {
                                    self.mirror_cmyk_paint_into_sidecar_with_coverage(
                                        pixmap,
                                        &snap,
                                        cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        doc,
                                        true,
                                    );
                                }
                                if let Some(snap) = rgb_sidecar_snap {
                                    self.mirror_rgb_paint_into_sidecar_with_coverage(
                                        pixmap,
                                        &snap,
                                        cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        doc,
                                        true,
                                    );
                                }
                                self.mirror_spot_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &[],
                                    cmyk_coverage.as_deref(),
                                    &gs_clone,
                                    true,
                                );
                                if let Some(snap) = smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            }
                        }
                    } else {
                        let _ = current_path.finish();
                    }
                    // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                    // operator has painted, so the new clip is applied here, after
                    // the paint above used the clip that was in force before it.
                    apply_pending_clip(
                        &mut pending_clip,
                        &mut clip_stack,
                        pixmap,
                        base_transform,
                        &gs_stack,
                    );
                    current_path = PathBuilder::new();
                },
                Operator::FillStroke
                | Operator::CloseFillStroke
                | Operator::CloseFillStrokeEvenOdd => {
                    // §8.11.3.2: the clip applies even inside hidden content.
                    materialise_deferred_clip(&mut pending_clip, &mut deferred_clip, &current_path);
                    if excluded_layer_depth == 0 {
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        // ISO 32000-1 §8.5.3.1 Table 60: `b` and `b*` close
                        // the path before fill+stroke. The parser does not
                        // decompose them (unlike `s`, which is emitted as
                        // `ClosePath` + `Stroke`), so the dispatcher must
                        // perform the close itself or the final segment of
                        // an open subpath will not be painted by the stroke.
                        if matches!(
                            op,
                            Operator::CloseFillStroke | Operator::CloseFillStrokeEvenOdd
                        ) {
                            current_path.close();
                        }
                        if let Some(path) = current_path.finish().filter(|path| {
                            let gs = gs_stack.current();
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            !Self::path_paint_misses_canvas(path, transform, Some(gs), pixmap)
                        }) {
                            let gs_clone = gs_stack.current().clone();
                            let transform = combine_transforms(base_transform, &gs_clone.ctm);
                            let fill_rule = if matches!(op, Operator::CloseFillStrokeEvenOdd) {
                                tiny_skia::FillRule::EvenOdd
                            } else {
                                tiny_skia::FillRule::Winding
                            };
                            // Combos resolve fill and stroke independently
                            // through the pipeline (two `PaintIntent`s per
                            // operator). Each side falls back to the
                            // GraphicsState's existing RGBA if its colour
                            // can't be resolved, so a Type 4 Separation on
                            // the fill side and a plain DeviceRGB on the
                            // stroke side route correctly without
                            // entangling the two.
                            //
                            // Single splice for both sides — the rasteriser
                            // reads fill fields for the fill pass and stroke
                            // fields for the stroke pass, so one clone with
                            // both sides written is equivalent to two
                            // single-side clones.
                            let spliced = self.pipeline_resolve_paint_gs(
                                doc,
                                &gs_clone,
                                PipelinePaintKind::PathFillStroke,
                            );
                            let render_gs: &GraphicsState = spliced.as_ref().unwrap_or(&gs_clone);

                            // §8.7.3: Pattern-space fills route to the tiling
                            // rasteriser first; on success the solid fill side
                            // is skipped (the stroke side still runs below).
                            // §8.7.3: a Pattern-space fill routes to the tiling
                            // rasteriser; a shading pattern (PatternType 2) is
                            // not yet implemented and falls through to the
                            // solid paint below.
                            //
                            // Do NOT turn that fallthrough into "paint
                            // nothing". It looks right — the operands of an
                            // `scn` in a Pattern space name a pattern rather
                            // than a colour — and real pages say otherwise:
                            // skipping blanked shading-pattern pages that four
                            // renderers agree on, several of which the
                            // fallback had been matching closely. In a `[/Pattern <base>]` space `scn`
                            // carries base-space components alongside the
                            // name, and painting those approximates the
                            // gradient far better than painting nothing.
                            // The real fix is to paint the shading.
                            let pattern_space_fill = gs_clone.fill_pattern_name.is_some()
                                && self.is_pattern_space(&gs_clone.fill_color_space);
                            // §11.6.4.3 applies to the pattern route too;
                            // see the `f` handler above. Snapshot before the
                            // pattern paints so the mask can modulate it.
                            let pattern_smask_snap = if pattern_space_fill {
                                self.smask_snapshot(pixmap, &gs_clone)
                            } else {
                                None
                            };
                            let pattern_smask_spot_snap = if pattern_space_fill {
                                self.smask_spot_snapshot(&gs_clone)
                            } else {
                                None
                            };
                            let fill_by_pattern = pattern_space_fill
                                && self.fill_with_tiling_pattern(
                                    pixmap,
                                    PatternShape::Path {
                                        path: &path,
                                        transform,
                                        fill_rule,
                                    },
                                    base_transform,
                                    clip,
                                    &gs_clone,
                                    PaintSide::Fill,
                                    doc,
                                    page_num,
                                    resources,
                                )?;

                            // Fill side: snapshot before paint, paint,
                            // then run compose-first / overprint / SMask
                            // correctors against the fill-side gs fields.
                            // The §11.7.4 + §11.4.7 + §11.4 rules apply
                            // to combos exactly as they do to plain `f`
                            // — the only difference here is the stroke
                            // pass also lays paint on top, so each side
                            // gets its own snapshot/apply cycle.
                            if fill_by_pattern {
                                // Painted by the pattern — still modulate it.
                                if let Some(snap) = pattern_smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        pattern_smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            }
                            if !fill_by_pattern {
                                let fill_smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                                let fill_smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                                let fill_overprint_snap =
                                    self.overprint_snapshot(pixmap, &gs_clone, true);
                                let fill_cmyk_compose_snap =
                                    self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, true);
                                let fill_spot_snap =
                                    self.spot_paint_snapshot(pixmap, &gs_clone, true);
                                // §11.7.3 + §11.3.3 require per-pixel
                                // coverage on every lane. The path-Fill
                                // helper uses `rasterise_fill_coverage`;
                                // the combo arm uses the same call so AA
                                // edges receive fractional coverage and an
                                // alternate-CS RGB collision with backdrop
                                // does not mask the paint from the spot
                                // mirror's diff branch.
                                let knockout = Self::fill_knockout_clip(
                                    pixmap,
                                    &path,
                                    transform,
                                    &gs_clone,
                                    clip,
                                    self.options.thin_lines_at_least_one_pixel,
                                );
                                let fill_clip = knockout.as_ref().or(clip);
                                let fill_cmyk_coverage = self.rasterise_fill_coverage(
                                    &path, transform, fill_rule, fill_clip,
                                );
                                self.path_rasterizer.fill_path_clipped(
                                    pixmap, &path, transform, render_gs, fill_rule, fill_clip,
                                );
                                if let Some(snap) = fill_cmyk_compose_snap {
                                    self.apply_cmyk_compose_after_paint(
                                        pixmap, &snap, &gs_clone, doc, true,
                                    );
                                }
                                if let Some(snap) = fill_overprint_snap {
                                    self.apply_overprint_after_paint(
                                        pixmap, &snap, &gs_clone, doc, true,
                                    );
                                }
                                if let Some(snap) = fill_spot_snap {
                                    self.mirror_spot_paint_into_sidecar_with_coverage(
                                        pixmap,
                                        &snap,
                                        fill_cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        true,
                                    );
                                }
                                if let Some(snap) = fill_smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        fill_smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            }

                            // Stroke side: same snapshot/apply pattern
                            // against the stroke-side fields.
                            let stroke_smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                            let stroke_smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                            let stroke_overprint_snap =
                                self.overprint_snapshot(pixmap, &gs_clone, false);
                            let stroke_cmyk_compose_snap =
                                self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, false);
                            let stroke_spot_snap =
                                self.spot_paint_snapshot(pixmap, &gs_clone, false);
                            let stroke_cmyk_coverage =
                                self.rasterise_stroke_coverage(&path, transform, &gs_clone, clip);
                            if !self.stroke_with_pattern(
                                pixmap,
                                &path,
                                base_transform,
                                transform,
                                &gs_clone,
                                clip,
                                doc,
                                page_num,
                                resources,
                            )? {
                                self.path_rasterizer
                                    .stroke_path_clipped(pixmap, &path, transform, render_gs, clip);
                            }
                            if let Some(snap) = stroke_cmyk_compose_snap {
                                self.apply_cmyk_compose_after_paint(
                                    pixmap, &snap, &gs_clone, doc, false,
                                );
                            }
                            if let Some(snap) = stroke_overprint_snap {
                                self.apply_overprint_after_paint(
                                    pixmap, &snap, &gs_clone, doc, false,
                                );
                            }
                            if let Some(snap) = stroke_spot_snap {
                                self.mirror_spot_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    stroke_cmyk_coverage.as_deref(),
                                    &gs_clone,
                                    false,
                                );
                            }
                            if let Some(snap) = stroke_smask_snap {
                                self.apply_smask_after_paint(
                                    pixmap,
                                    &snap,
                                    stroke_smask_spot_snap.as_deref(),
                                    &gs_clone,
                                    doc,
                                    page_num,
                                    resources,
                                    base_transform,
                                )?;
                            }
                        }
                    } else {
                        let _ = current_path.finish();
                    }
                    // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                    // operator has painted, so the new clip is applied here, after
                    // the paint above used the clip that was in force before it.
                    apply_pending_clip(
                        &mut pending_clip,
                        &mut clip_stack,
                        pixmap,
                        base_transform,
                        &gs_stack,
                    );
                    current_path = PathBuilder::new();
                },
                Operator::FillEvenOdd | Operator::FillStrokeEvenOdd => {
                    // §8.11.3.2: the clip applies even inside hidden content.
                    materialise_deferred_clip(&mut pending_clip, &mut deferred_clip, &current_path);
                    if excluded_layer_depth == 0 {
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        if let Some(path) = current_path.finish().filter(|path| {
                            let gs = gs_stack.current();
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            !Self::path_paint_misses_canvas(
                                path,
                                transform,
                                matches!(op, Operator::FillStrokeEvenOdd).then_some(gs),
                                pixmap,
                            )
                        }) {
                            let gs_clone = gs_stack.current().clone();
                            let transform = combine_transforms(base_transform, &gs_clone.ctm);
                            // One unified resolve covers both fill and the
                            // optional stroke pass — for plain `f*` the
                            // helper produces a fill-only splice; for
                            // `B*`/`b*` both sides are spliced into the
                            // same clone. Either way, the rasteriser reads
                            // the side it needs from `render_gs`.
                            let kind = if matches!(op, Operator::FillStrokeEvenOdd) {
                                PipelinePaintKind::PathFillStroke
                            } else {
                                PipelinePaintKind::PathFill
                            };
                            let spliced = self.pipeline_resolve_paint_gs(doc, &gs_clone, kind);
                            let render_gs: &GraphicsState = spliced.as_ref().unwrap_or(&gs_clone);

                            // §8.7.3: Pattern-space fills route to the tiling
                            // rasteriser first; on success the solid fill side
                            // is skipped (the stroke side, if any, still runs).
                            // §8.7.3: a Pattern-space fill routes to the tiling
                            // rasteriser; a shading pattern (PatternType 2) is
                            // not yet implemented and falls through to the
                            // solid paint below.
                            //
                            // Do NOT turn that fallthrough into "paint
                            // nothing". It looks right — the operands of an
                            // `scn` in a Pattern space name a pattern rather
                            // than a colour — and real pages say otherwise:
                            // skipping blanked shading-pattern pages that four
                            // renderers agree on, several of which the
                            // fallback had been matching closely. In a `[/Pattern <base>]` space `scn`
                            // carries base-space components alongside the
                            // name, and painting those approximates the
                            // gradient far better than painting nothing.
                            // The real fix is to paint the shading.
                            let pattern_space_fill = gs_clone.fill_pattern_name.is_some()
                                && self.is_pattern_space(&gs_clone.fill_color_space);
                            // §11.6.4.3 applies to the pattern route too;
                            // see the `f` handler above. Snapshot before the
                            // pattern paints so the mask can modulate it.
                            let pattern_smask_snap = if pattern_space_fill {
                                self.smask_snapshot(pixmap, &gs_clone)
                            } else {
                                None
                            };
                            let pattern_smask_spot_snap = if pattern_space_fill {
                                self.smask_spot_snapshot(&gs_clone)
                            } else {
                                None
                            };
                            let fill_by_pattern = pattern_space_fill
                                && self.fill_with_tiling_pattern(
                                    pixmap,
                                    PatternShape::Path {
                                        path: &path,
                                        transform,
                                        fill_rule: tiny_skia::FillRule::EvenOdd,
                                    },
                                    base_transform,
                                    clip,
                                    &gs_clone,
                                    PaintSide::Fill,
                                    doc,
                                    page_num,
                                    resources,
                                )?;

                            // Fill side: snapshot + paint + correctors.
                            // §11.4.7 + §11.7.4 + §11.4 compose-first
                            // each apply to `f*` just as they do to `f`
                            // — the only difference is the EvenOdd fill
                            // rule, which only changes coverage, not
                            // the colour-composition rule.
                            if fill_by_pattern {
                                // Painted by the pattern — still modulate it.
                                if let Some(snap) = pattern_smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        pattern_smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            }
                            if !fill_by_pattern {
                                let fill_smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                                let fill_smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                                let fill_overprint_snap =
                                    self.overprint_snapshot(pixmap, &gs_clone, true);
                                let fill_cmyk_compose_snap =
                                    self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, true);
                                let fill_spot_snap =
                                    self.spot_paint_snapshot(pixmap, &gs_clone, true);
                                // §11.7.3 + §11.3.3 spot mirror needs a
                                // real per-pixel coverage mask — see the
                                // FillStroke arm above for the rationale.
                                // `B*` is one object (§11.7.4.4): see the
                                // FillStroke arm. `f*` has no stroke.
                                let knockout = if matches!(op, Operator::FillStrokeEvenOdd) {
                                    Self::fill_knockout_clip(
                                        pixmap,
                                        &path,
                                        transform,
                                        &gs_clone,
                                        clip,
                                        self.options.thin_lines_at_least_one_pixel,
                                    )
                                } else {
                                    None
                                };
                                let fill_clip = knockout.as_ref().or(clip);
                                let fill_cmyk_coverage = self.rasterise_fill_coverage(
                                    &path,
                                    transform,
                                    tiny_skia::FillRule::EvenOdd,
                                    fill_clip,
                                );
                                self.path_rasterizer.fill_path_clipped(
                                    pixmap,
                                    &path,
                                    transform,
                                    render_gs,
                                    tiny_skia::FillRule::EvenOdd,
                                    fill_clip,
                                );
                                if let Some(snap) = fill_cmyk_compose_snap {
                                    self.apply_cmyk_compose_after_paint(
                                        pixmap, &snap, &gs_clone, doc, true,
                                    );
                                }
                                if let Some(snap) = fill_overprint_snap {
                                    self.apply_overprint_after_paint(
                                        pixmap, &snap, &gs_clone, doc, true,
                                    );
                                }
                                if let Some(snap) = fill_spot_snap {
                                    self.mirror_spot_paint_into_sidecar_with_coverage(
                                        pixmap,
                                        &snap,
                                        fill_cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        true,
                                    );
                                }
                                if let Some(snap) = fill_smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        fill_smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            }

                            if matches!(op, Operator::FillStrokeEvenOdd) {
                                // Stroke side: same snapshot/paint/apply
                                // cycle against the stroke fields.
                                let stroke_smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                                let stroke_smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                                let stroke_overprint_snap =
                                    self.overprint_snapshot(pixmap, &gs_clone, false);
                                let stroke_cmyk_compose_snap =
                                    self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, false);
                                let stroke_spot_snap =
                                    self.spot_paint_snapshot(pixmap, &gs_clone, false);
                                let stroke_cmyk_coverage = self
                                    .rasterise_stroke_coverage(&path, transform, &gs_clone, clip);
                                if !self.stroke_with_pattern(
                                    pixmap,
                                    &path,
                                    base_transform,
                                    transform,
                                    &gs_clone,
                                    clip,
                                    doc,
                                    page_num,
                                    resources,
                                )? {
                                    self.path_rasterizer.stroke_path_clipped(
                                        pixmap, &path, transform, render_gs, clip,
                                    );
                                }
                                if let Some(snap) = stroke_cmyk_compose_snap {
                                    self.apply_cmyk_compose_after_paint(
                                        pixmap, &snap, &gs_clone, doc, false,
                                    );
                                }
                                if let Some(snap) = stroke_overprint_snap {
                                    self.apply_overprint_after_paint(
                                        pixmap, &snap, &gs_clone, doc, false,
                                    );
                                }
                                if let Some(snap) = stroke_spot_snap {
                                    self.mirror_spot_paint_into_sidecar_with_coverage(
                                        pixmap,
                                        &snap,
                                        stroke_cmyk_coverage.as_deref(),
                                        &gs_clone,
                                        false,
                                    );
                                }
                                if let Some(snap) = stroke_smask_snap {
                                    self.apply_smask_after_paint(
                                        pixmap,
                                        &snap,
                                        stroke_smask_spot_snap.as_deref(),
                                        &gs_clone,
                                        doc,
                                        page_num,
                                        resources,
                                        base_transform,
                                    )?;
                                }
                            }
                        }
                    } else {
                        let _ = current_path.finish();
                    }
                    // ISO 32000-1 §8.5.4: `W` / `W*` take effect once the painting
                    // operator has painted, so the new clip is applied here, after
                    // the paint above used the clip that was in force before it.
                    apply_pending_clip(
                        &mut pending_clip,
                        &mut clip_stack,
                        pixmap,
                        base_transform,
                        &gs_stack,
                    );
                    current_path = PathBuilder::new();
                },

                // Clipping applies inside hidden optional content too:
                // §8.11.3.2 (`docs/spec/pdf.md` 15700) has graphics state
                // operations, "clipping" among them, "still be applied" there,
                // and a `W n` in a hidden section bounds what follows.
                Operator::ClipNonZero => {
                    if let Some(path) = current_path.clone().finish() {
                        pending_clip = Some((path, tiny_skia::FillRule::Winding));
                    } else if let Some(empty) = degenerate_clip_path(&current_path) {
                        pending_clip = Some((empty, tiny_skia::FillRule::Winding));
                    } else {
                        // No path yet — §8.5.4 takes it at the painting
                        // operator.
                        deferred_clip = Some(tiny_skia::FillRule::Winding);
                    }
                },
                Operator::ClipEvenOdd => {
                    if let Some(path) = current_path.clone().finish() {
                        pending_clip = Some((path, tiny_skia::FillRule::EvenOdd));
                    } else if let Some(empty) = degenerate_clip_path(&current_path) {
                        pending_clip = Some((empty, tiny_skia::FillRule::EvenOdd));
                    } else {
                        deferred_clip = Some(tiny_skia::FillRule::EvenOdd);
                    }
                },

                // Text object operators
                Operator::BeginText => {
                    in_text_object = true;
                    let transparent = *scope_has_transparency.get_or_insert_with(|| {
                        super::sidecar::page_declares_transparency(doc, resources)
                    });
                    _text_knockout = (transparent && gs_stack.current().text_knockout)
                        .then(|| super::text_rasterizer::TextKnockoutGuard::begin(true));
                    // Start each text object with a clean text-clip path
                    // (§9.4.1: the text clip path is reset at BT and applied
                    // at ET). Any leftover from a malformed/unterminated prior
                    // block is discarded here.
                    text_clip_accum = None;
                    let gs = gs_stack.current_mut();
                    gs.text_matrix = Matrix::identity();
                    gs.text_line_matrix = Matrix::identity();
                    log::debug!("BT (BeginText)");
                },
                Operator::EndText => {
                    in_text_object = false;
                    _text_knockout = None;
                    // WS1.5b — apply the accumulated text clip path (Tr 4–7).
                    // If no clip-mode text was shown the accumulator is None and
                    // ET behaves exactly as before. An all-transparent
                    // accumulator (e.g. every glyph was whitespace or lacked an
                    // outline) is treated as degenerate and leaves the clip
                    // unchanged rather than collapsing it to empty.
                    if let Some(scratch) = text_clip_accum.take() {
                        let has_coverage = scratch
                            .data()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .any(|px| px[3] != 0);
                        if has_coverage {
                            let text_mask = tiny_skia::Mask::from_pixmap(
                                scratch.as_ref(),
                                tiny_skia::MaskType::Alpha,
                            );
                            // Intersect (logical AND) the glyph silhouette with
                            // the current scope's clip so subsequent content is
                            // confined to the text shape *within* the existing
                            // clip — never widened past it.
                            if let Some(slot) = clip_stack.last_mut() {
                                let existing = slot.take();
                                *slot = Some(Arc::new(intersect_with_inherited(
                                    text_mask,
                                    existing.as_deref(),
                                )));
                            }
                        }
                    }
                },

                // Text state operators
                Operator::Tc { char_space } => {
                    gs_stack.current_mut().char_space = *char_space;
                },
                Operator::Tw { word_space } => {
                    gs_stack.current_mut().word_space = *word_space;
                },
                Operator::Tz { scale } => {
                    gs_stack.current_mut().horizontal_scaling = *scale;
                },
                Operator::TL { leading } => {
                    gs_stack.current_mut().leading = *leading;
                },
                Operator::Ts { rise } => {
                    gs_stack.current_mut().text_rise = *rise;
                },
                Operator::Tr { render } => {
                    gs_stack.current_mut().render_mode = *render;
                },

                // Text showing — glyphs suppressed inside an excluded OCG layer,
                // but the text matrix still advances so that subsequent visible
                // text inside the same BT/ET paints at the correct X position.
                Operator::Tj { text } => {
                    if in_text_object {
                        // Type 3 fonts have no outline program; each glyph is a
                        // CharProcs content stream painted under FontMatrix ×
                        // text-space × CTM (ISO 32000-1 §9.6.5). It is handled
                        // here because it re-enters the content-stream renderer.
                        if self.current_font_is_type3(gs_stack.current()) {
                            let advance = if excluded_layer_depth == 0 {
                                let gs_snap = gs_stack.current().clone();
                                {
                                    let outer = std::mem::replace(
                                        &mut self.type3_clip,
                                        clip_stack.last().cloned().flatten(),
                                    );
                                    let drawn = self.render_type3_text(
                                        pixmap,
                                        text,
                                        base_transform,
                                        &gs_snap,
                                        doc,
                                        page_num,
                                        resources,
                                    );
                                    self.type3_clip = outer;
                                    drawn?
                                }
                            } else {
                                self.text_rasterizer.measure_text(
                                    text,
                                    gs_stack.current(),
                                    &self.fonts,
                                )
                            };
                            gs_stack.current_mut().advance_text_matrix(advance);
                            continue;
                        }
                        let gs = gs_stack.current();
                        let advance = if excluded_layer_depth == 0 {
                            let clip = clip_stack.last().and_then(|c| c.as_deref());
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            // WS1.5b — modes 4–7 add this show's glyph
                            // outlines to the text clip path (applied at ET).
                            // Gated here so modes 0–3 pay nothing.
                            if gs.render_mode >= 4 {
                                self.accumulate_text_clip_tj(
                                    &mut text_clip_accum,
                                    pixmap.width(),
                                    pixmap.height(),
                                    text,
                                    transform,
                                    gs,
                                    resources,
                                    doc,
                                );
                            }
                            // Resolve the fill (and/or stroke per Tr mode)
                            // once for the whole `Tj` call and hand the
                            // resolved RGBA to the rasteriser. The rasteriser
                            // already clones `gs` to advance `text_matrix`
                            // per element, so it splices the override into
                            // that clone — no operator-arm-side clone
                            // needed.
                            let colors = self.pipeline_resolve_text_colors(doc, gs);
                            // §11.4.7 + §11.7.4 + §11.4 cycle: text-
                            // showing is a fill-side paint (modulated by
                            // Tr render mode for stroke). One snapshot
                            // per Tj call brackets the whole string.
                            let smask_snap = self.smask_snapshot(pixmap, gs);
                            let smask_spot_snap = self.smask_spot_snapshot(gs);
                            let overprint_snap = self.overprint_snapshot(pixmap, gs, true);
                            let cmyk_compose_snap =
                                self.cmyk_compose_snapshot(pixmap, gs, doc, true);
                            let spot_snap = self.text_fill_spot_snapshot(pixmap, gs);
                            // §9.4 + §11.7.3 + §11.3.3: rasterise the
                            // glyph-outline coverage in parallel with
                            // the visible paint so the spot mirror has
                            // a geometry-true per-pixel coverage mask
                            // (AA-edge fidelity + identical-RGB
                            // collision insulated) instead of a
                            // snapshot-vs-post-paint diff.
                            let text_coverage = spot_snap.as_ref().and_then(|_| {
                                self.rasterise_text_coverage_render_text(
                                    text, transform, gs, resources, doc, clip,
                                )
                            });
                            // A shading pattern paints the glyphs through
                            // their own coverage; the advance still has to come
                            // from the font, or the text matrix stops moving.
                            let pattern_painted = if self.text_takes_a_fill_pattern(gs) {
                                match self.glyph_coverage_mask(
                                    pixmap.width(),
                                    pixmap.height(),
                                    gs,
                                    |r, scratch, cgs, fonts| {
                                        let _ = r.render_text(
                                            scratch, text, transform, cgs, None, resources, doc,
                                            clip, fonts,
                                        );
                                    },
                                ) {
                                    Some(mask) => self.paint_pattern_through_mask_from_resources(
                                        pixmap,
                                        &mask,
                                        base_transform,
                                        gs,
                                        PaintSide::Fill,
                                        doc,
                                        page_num,
                                        resources,
                                    )?,
                                    None => false,
                                }
                            } else {
                                false
                            };
                            let adv = if pattern_painted {
                                // Table 106: modes 2 and 6 are "fill, THEN
                                // stroke". The pattern has just painted the
                                // fill through the glyph coverage; the stroke
                                // side is an ordinary colour and still has to
                                // be drawn. Re-show the same text with the mode
                                // narrowed to stroke-only. Modes 0 and 4 do not
                                // stroke and keep the measure-only path.
                                if matches!(gs.render_mode, 2 | 6) {
                                    let mut stroke_gs = gs.clone();
                                    stroke_gs.render_mode = 1;
                                    self.text_rasterizer.render_text(
                                        pixmap,
                                        text,
                                        transform,
                                        &stroke_gs,
                                        colors.as_ref(),
                                        resources,
                                        doc,
                                        clip,
                                        &self.fonts,
                                    )?
                                } else {
                                    self.text_rasterizer.measure_text(text, gs, &self.fonts)
                                }
                            } else {
                                self.text_rasterizer.render_text(
                                    pixmap,
                                    text,
                                    transform,
                                    gs,
                                    colors.as_ref(),
                                    resources,
                                    doc,
                                    clip,
                                    &self.fonts,
                                )?
                            };
                            let gs_for_apply = gs_stack.current().clone();
                            if let Some(snap) = cmyk_compose_snap {
                                self.apply_cmyk_compose_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = overprint_snap {
                                self.apply_overprint_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = spot_snap {
                                self.mirror_spot_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    text_coverage.as_deref(),
                                    &gs_for_apply,
                                    true,
                                );
                            }
                            if let Some(snap) = smask_snap {
                                self.apply_smask_after_paint(
                                    pixmap,
                                    &snap,
                                    smask_spot_snap.as_deref(),
                                    &gs_for_apply,
                                    doc,
                                    page_num,
                                    resources,
                                    base_transform,
                                )?;
                            }
                            adv
                        } else {
                            self.text_rasterizer.measure_text(text, gs, &self.fonts)
                        };

                        // The rasterizer returns a scalar magnitude along the
                        // active writing axis. advance_text_matrix routes it
                        // to x (WMode 0) or y (WMode 1), keeping the axis
                        // swap in exactly one place.
                        gs_stack.current_mut().advance_text_matrix(advance);
                    }
                },
                Operator::Quote { text } => {
                    if in_text_object {
                        // Quote (') is T* followed by Tj — always advance line
                        let gs_mut = gs_stack.current_mut();
                        let leading = gs_mut.leading;
                        let translation = Matrix::translation(0.0, -leading);
                        gs_mut.text_line_matrix = translation.multiply(&gs_mut.text_line_matrix);
                        gs_mut.text_matrix = gs_mut.text_line_matrix;

                        // Type 3 glyphs are painted via the content-stream renderer.
                        if self.current_font_is_type3(gs_stack.current()) {
                            let advance = if excluded_layer_depth == 0 {
                                let gs_snap = gs_stack.current().clone();
                                {
                                    let outer = std::mem::replace(
                                        &mut self.type3_clip,
                                        clip_stack.last().cloned().flatten(),
                                    );
                                    let drawn = self.render_type3_text(
                                        pixmap,
                                        text,
                                        base_transform,
                                        &gs_snap,
                                        doc,
                                        page_num,
                                        resources,
                                    );
                                    self.type3_clip = outer;
                                    drawn?
                                }
                            } else {
                                self.text_rasterizer.measure_text(
                                    text,
                                    gs_stack.current(),
                                    &self.fonts,
                                )
                            };
                            gs_stack.current_mut().advance_text_matrix(advance);
                            continue;
                        }

                        let gs = gs_stack.current();
                        let advance = if excluded_layer_depth == 0 {
                            let clip = clip_stack.last().and_then(|c| c.as_deref());
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            log::debug!(
                                "' (Quote): rendering text at Tm=[{}, {}, {}, {}, {}, {}]",
                                gs.text_matrix.a,
                                gs.text_matrix.b,
                                gs.text_matrix.c,
                                gs.text_matrix.d,
                                gs.text_matrix.e,
                                gs.text_matrix.f
                            );
                            // WS1.5b — accumulate clip-mode glyph outlines.
                            if gs.render_mode >= 4 {
                                self.accumulate_text_clip_tj(
                                    &mut text_clip_accum,
                                    pixmap.width(),
                                    pixmap.height(),
                                    text,
                                    transform,
                                    gs,
                                    resources,
                                    doc,
                                );
                            }
                            // Same shape as `Tj`. `'` is `T* Tj` per
                            // ISO 32000-1; the resolved colour depends only
                            // on the prior colour-setting ops, so the resolve
                            // happens here, not inside `T*`.
                            let colors = self.pipeline_resolve_text_colors(doc, gs);
                            let smask_snap = self.smask_snapshot(pixmap, gs);
                            let smask_spot_snap = self.smask_spot_snapshot(gs);
                            let overprint_snap = self.overprint_snapshot(pixmap, gs, true);
                            let cmyk_compose_snap =
                                self.cmyk_compose_snapshot(pixmap, gs, doc, true);
                            let spot_snap = self.text_fill_spot_snapshot(pixmap, gs);
                            let text_coverage = spot_snap.as_ref().and_then(|_| {
                                self.rasterise_text_coverage_render_text(
                                    text, transform, gs, resources, doc, clip,
                                )
                            });
                            // A shading pattern paints the glyphs through
                            // their own coverage; the advance still has to come
                            // from the font, or the text matrix stops moving.
                            let pattern_painted = if self.text_takes_a_fill_pattern(gs) {
                                match self.glyph_coverage_mask(
                                    pixmap.width(),
                                    pixmap.height(),
                                    gs,
                                    |r, scratch, cgs, fonts| {
                                        let _ = r.render_text(
                                            scratch, text, transform, cgs, None, resources, doc,
                                            clip, fonts,
                                        );
                                    },
                                ) {
                                    Some(mask) => self.paint_pattern_through_mask_from_resources(
                                        pixmap,
                                        &mask,
                                        base_transform,
                                        gs,
                                        PaintSide::Fill,
                                        doc,
                                        page_num,
                                        resources,
                                    )?,
                                    None => false,
                                }
                            } else {
                                false
                            };
                            let adv = if pattern_painted {
                                // Table 106: modes 2 and 6 are "fill, THEN
                                // stroke". The pattern has just painted the
                                // fill through the glyph coverage; the stroke
                                // side is an ordinary colour and still has to
                                // be drawn. Re-show the same text with the mode
                                // narrowed to stroke-only. Modes 0 and 4 do not
                                // stroke and keep the measure-only path.
                                if matches!(gs.render_mode, 2 | 6) {
                                    let mut stroke_gs = gs.clone();
                                    stroke_gs.render_mode = 1;
                                    self.text_rasterizer.render_text(
                                        pixmap,
                                        text,
                                        transform,
                                        &stroke_gs,
                                        colors.as_ref(),
                                        resources,
                                        doc,
                                        clip,
                                        &self.fonts,
                                    )?
                                } else {
                                    self.text_rasterizer.measure_text(text, gs, &self.fonts)
                                }
                            } else {
                                self.text_rasterizer.render_text(
                                    pixmap,
                                    text,
                                    transform,
                                    gs,
                                    colors.as_ref(),
                                    resources,
                                    doc,
                                    clip,
                                    &self.fonts,
                                )?
                            };
                            let gs_for_apply = gs_stack.current().clone();
                            if let Some(snap) = cmyk_compose_snap {
                                self.apply_cmyk_compose_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = overprint_snap {
                                self.apply_overprint_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = spot_snap {
                                self.mirror_spot_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    text_coverage.as_deref(),
                                    &gs_for_apply,
                                    true,
                                );
                            }
                            if let Some(snap) = smask_snap {
                                self.apply_smask_after_paint(
                                    pixmap,
                                    &snap,
                                    smask_spot_snap.as_deref(),
                                    &gs_for_apply,
                                    doc,
                                    page_num,
                                    resources,
                                    base_transform,
                                )?;
                            }
                            adv
                        } else {
                            self.text_rasterizer.measure_text(text, gs, &self.fonts)
                        };

                        // The rasterizer returns a scalar magnitude along the
                        // active writing axis. advance_text_matrix routes it
                        // to x (WMode 0) or y (WMode 1), keeping the axis
                        // swap in exactly one place.
                        gs_stack.current_mut().advance_text_matrix(advance);
                    }
                },
                Operator::TJ { array } => {
                    if in_text_object {
                        // Type 3 glyphs are painted via the content-stream renderer.
                        if self.current_font_is_type3(gs_stack.current()) {
                            let advance = if excluded_layer_depth == 0 {
                                let gs_snap = gs_stack.current().clone();
                                {
                                    let outer = std::mem::replace(
                                        &mut self.type3_clip,
                                        clip_stack.last().cloned().flatten(),
                                    );
                                    let drawn = self.render_type3_tj_array(
                                        pixmap,
                                        array,
                                        base_transform,
                                        &gs_snap,
                                        doc,
                                        page_num,
                                        resources,
                                    );
                                    self.type3_clip = outer;
                                    drawn?
                                }
                            } else {
                                self.text_rasterizer.measure_tj_array(
                                    array,
                                    gs_stack.current(),
                                    &self.fonts,
                                )
                            };
                            gs_stack.current_mut().advance_text_matrix(advance);
                            continue;
                        }
                        let gs = gs_stack.current();
                        let advance = if excluded_layer_depth == 0 {
                            let clip = clip_stack.last().and_then(|c| c.as_deref());
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            log::debug!(
                                "TJ: rendering array at Tm=[{}, {}, {}, {}, {}, {}]",
                                gs.text_matrix.a,
                                gs.text_matrix.b,
                                gs.text_matrix.c,
                                gs.text_matrix.d,
                                gs.text_matrix.e,
                                gs.text_matrix.f
                            );
                            // WS1.5b — accumulate clip-mode glyph outlines
                            // (Tr 4–7) for the whole positioning array.
                            if gs.render_mode >= 4 {
                                self.accumulate_text_clip_tj_array(
                                    &mut text_clip_accum,
                                    pixmap.width(),
                                    pixmap.height(),
                                    array,
                                    transform,
                                    gs,
                                    resources,
                                    doc,
                                );
                            }
                            // Resolve once for the whole `TJ` array — the
                            // numeric offsets inside `array` only adjust
                            // positioning; they cannot alter the active
                            // colour mid-string. The rasteriser threads the
                            // override into the per-element `render_text`
                            // calls so the colour propagates without an
                            // operator-arm-side clone of `gs`.
                            let colors = self.pipeline_resolve_text_colors(doc, gs);
                            let smask_snap = self.smask_snapshot(pixmap, gs);
                            let smask_spot_snap = self.smask_spot_snapshot(gs);
                            let overprint_snap = self.overprint_snapshot(pixmap, gs, true);
                            let cmyk_compose_snap =
                                self.cmyk_compose_snapshot(pixmap, gs, doc, true);
                            let spot_snap = self.text_fill_spot_snapshot(pixmap, gs);
                            let text_coverage = spot_snap.as_ref().and_then(|_| {
                                self.rasterise_text_coverage_render_tj_array(
                                    array, transform, gs, resources, doc, clip,
                                )
                            });
                            let pattern_painted = if self.text_takes_a_fill_pattern(gs) {
                                match self.glyph_coverage_mask(
                                    pixmap.width(),
                                    pixmap.height(),
                                    gs,
                                    |r, scratch, cgs, fonts| {
                                        let _ = r.render_tj_array(
                                            scratch, array, transform, cgs, None, resources, doc,
                                            clip, fonts,
                                        );
                                    },
                                ) {
                                    Some(mask) => self.paint_pattern_through_mask_from_resources(
                                        pixmap,
                                        &mask,
                                        base_transform,
                                        gs,
                                        PaintSide::Fill,
                                        doc,
                                        page_num,
                                        resources,
                                    )?,
                                    None => false,
                                }
                            } else {
                                false
                            };
                            let adv = if pattern_painted {
                                // Table 106: modes 2 and 6 are "fill, THEN
                                // stroke". The pattern has just painted the
                                // fill through the glyph coverage; the stroke
                                // side is an ordinary colour and still has to
                                // be drawn. Re-show the same text with the mode
                                // narrowed to stroke-only. Modes 0 and 4 do not
                                // stroke and keep the measure-only path.
                                if matches!(gs.render_mode, 2 | 6) {
                                    let mut stroke_gs = gs.clone();
                                    stroke_gs.render_mode = 1;
                                    self.text_rasterizer.render_tj_array(
                                        pixmap,
                                        array,
                                        transform,
                                        &stroke_gs,
                                        colors.as_ref(),
                                        resources,
                                        doc,
                                        clip,
                                        &self.fonts,
                                    )?
                                } else {
                                    self.text_rasterizer
                                        .measure_tj_array(array, gs, &self.fonts)
                                }
                            } else {
                                self.text_rasterizer.render_tj_array(
                                    pixmap,
                                    array,
                                    transform,
                                    gs,
                                    colors.as_ref(),
                                    resources,
                                    doc,
                                    clip,
                                    &self.fonts,
                                )?
                            };
                            let gs_for_apply = gs_stack.current().clone();
                            if let Some(snap) = cmyk_compose_snap {
                                self.apply_cmyk_compose_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = overprint_snap {
                                self.apply_overprint_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = spot_snap {
                                self.mirror_spot_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    text_coverage.as_deref(),
                                    &gs_for_apply,
                                    true,
                                );
                            }
                            if let Some(snap) = smask_snap {
                                self.apply_smask_after_paint(
                                    pixmap,
                                    &snap,
                                    smask_spot_snap.as_deref(),
                                    &gs_for_apply,
                                    doc,
                                    page_num,
                                    resources,
                                    base_transform,
                                )?;
                            }
                            adv
                        } else {
                            self.text_rasterizer
                                .measure_tj_array(array, gs, &self.fonts)
                        };

                        // The rasterizer returns a scalar magnitude along the
                        // active writing axis. advance_text_matrix routes it
                        // to x (WMode 0) or y (WMode 1), keeping the axis
                        // swap in exactly one place.
                        gs_stack.current_mut().advance_text_matrix(advance);
                    }
                },
                Operator::DoubleQuote {
                    word_space,
                    char_space,
                    text,
                } => {
                    if in_text_object {
                        // Double Quote (") always updates state
                        let gs_mut = gs_stack.current_mut();
                        gs_mut.word_space = *word_space;
                        gs_mut.char_space = *char_space;

                        let leading = gs_mut.leading;
                        let translation = Matrix::translation(0.0, -leading);
                        gs_mut.text_line_matrix = translation.multiply(&gs_mut.text_line_matrix);
                        gs_mut.text_matrix = gs_mut.text_line_matrix;

                        // Type 3 glyphs are painted via the content-stream renderer.
                        if self.current_font_is_type3(gs_stack.current()) {
                            let advance = if excluded_layer_depth == 0 {
                                let gs_snap = gs_stack.current().clone();
                                {
                                    let outer = std::mem::replace(
                                        &mut self.type3_clip,
                                        clip_stack.last().cloned().flatten(),
                                    );
                                    let drawn = self.render_type3_text(
                                        pixmap,
                                        text,
                                        base_transform,
                                        &gs_snap,
                                        doc,
                                        page_num,
                                        resources,
                                    );
                                    self.type3_clip = outer;
                                    drawn?
                                }
                            } else {
                                self.text_rasterizer.measure_text(
                                    text,
                                    gs_stack.current(),
                                    &self.fonts,
                                )
                            };
                            gs_stack.current_mut().advance_text_matrix(advance);
                            continue;
                        }

                        let gs = gs_stack.current();
                        let advance = if excluded_layer_depth == 0 {
                            let clip = clip_stack.last().and_then(|c| c.as_deref());
                            let transform = combine_transforms(base_transform, &gs.ctm);
                            log::debug!(
                                "\" (DoubleQuote): rendering text at Tm=[{}, {}, {}, {}, {}, {}]",
                                gs.text_matrix.a,
                                gs.text_matrix.b,
                                gs.text_matrix.c,
                                gs.text_matrix.d,
                                gs.text_matrix.e,
                                gs.text_matrix.f
                            );
                            // WS1.5b — accumulate clip-mode glyph outlines.
                            if gs.render_mode >= 4 {
                                self.accumulate_text_clip_tj(
                                    &mut text_clip_accum,
                                    pixmap.width(),
                                    pixmap.height(),
                                    text,
                                    transform,
                                    gs,
                                    resources,
                                    doc,
                                );
                            }
                            // `"` is equivalent to setting Tw, Tc, then
                            // `T* Tj`. Tw/Tc are state-only and don't
                            // influence the resolved colour, so the resolve
                            // happens immediately before painting just like
                            // in `Tj` / `'`.
                            let colors = self.pipeline_resolve_text_colors(doc, gs);
                            let smask_snap = self.smask_snapshot(pixmap, gs);
                            let smask_spot_snap = self.smask_spot_snapshot(gs);
                            let overprint_snap = self.overprint_snapshot(pixmap, gs, true);
                            let cmyk_compose_snap =
                                self.cmyk_compose_snapshot(pixmap, gs, doc, true);
                            let spot_snap = self.text_fill_spot_snapshot(pixmap, gs);
                            let text_coverage = spot_snap.as_ref().and_then(|_| {
                                self.rasterise_text_coverage_render_text(
                                    text, transform, gs, resources, doc, clip,
                                )
                            });
                            // A shading pattern paints the glyphs through
                            // their own coverage; the advance still has to come
                            // from the font, or the text matrix stops moving.
                            let pattern_painted = if self.text_takes_a_fill_pattern(gs) {
                                match self.glyph_coverage_mask(
                                    pixmap.width(),
                                    pixmap.height(),
                                    gs,
                                    |r, scratch, cgs, fonts| {
                                        let _ = r.render_text(
                                            scratch, text, transform, cgs, None, resources, doc,
                                            clip, fonts,
                                        );
                                    },
                                ) {
                                    Some(mask) => self.paint_pattern_through_mask_from_resources(
                                        pixmap,
                                        &mask,
                                        base_transform,
                                        gs,
                                        PaintSide::Fill,
                                        doc,
                                        page_num,
                                        resources,
                                    )?,
                                    None => false,
                                }
                            } else {
                                false
                            };
                            let adv = if pattern_painted {
                                // Table 106: modes 2 and 6 are "fill, THEN
                                // stroke". The pattern has just painted the
                                // fill through the glyph coverage; the stroke
                                // side is an ordinary colour and still has to
                                // be drawn. Re-show the same text with the mode
                                // narrowed to stroke-only. Modes 0 and 4 do not
                                // stroke and keep the measure-only path.
                                if matches!(gs.render_mode, 2 | 6) {
                                    let mut stroke_gs = gs.clone();
                                    stroke_gs.render_mode = 1;
                                    self.text_rasterizer.render_text(
                                        pixmap,
                                        text,
                                        transform,
                                        &stroke_gs,
                                        colors.as_ref(),
                                        resources,
                                        doc,
                                        clip,
                                        &self.fonts,
                                    )?
                                } else {
                                    self.text_rasterizer.measure_text(text, gs, &self.fonts)
                                }
                            } else {
                                self.text_rasterizer.render_text(
                                    pixmap,
                                    text,
                                    transform,
                                    gs,
                                    colors.as_ref(),
                                    resources,
                                    doc,
                                    clip,
                                    &self.fonts,
                                )?
                            };
                            let gs_for_apply = gs_stack.current().clone();
                            if let Some(snap) = cmyk_compose_snap {
                                self.apply_cmyk_compose_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = overprint_snap {
                                self.apply_overprint_after_paint(
                                    pixmap,
                                    &snap,
                                    &gs_for_apply,
                                    doc,
                                    true,
                                );
                            }
                            if let Some(snap) = spot_snap {
                                self.mirror_spot_paint_into_sidecar_with_coverage(
                                    pixmap,
                                    &snap,
                                    text_coverage.as_deref(),
                                    &gs_for_apply,
                                    true,
                                );
                            }
                            if let Some(snap) = smask_snap {
                                self.apply_smask_after_paint(
                                    pixmap,
                                    &snap,
                                    smask_spot_snap.as_deref(),
                                    &gs_for_apply,
                                    doc,
                                    page_num,
                                    resources,
                                    base_transform,
                                )?;
                            }
                            adv
                        } else {
                            self.text_rasterizer.measure_text(text, gs, &self.fonts)
                        };

                        // The rasterizer returns a scalar magnitude along the
                        // active writing axis. advance_text_matrix routes it
                        // to x (WMode 0) or y (WMode 1), keeping the axis
                        // swap in exactly one place.
                        gs_stack.current_mut().advance_text_matrix(advance);
                    }
                },

                // XObject (images) — suppressed when inside an excluded OCG layer
                Operator::Do { name } => {
                    if excluded_layer_depth == 0 {
                        let gs_clone = gs_stack.current().clone();
                        let transform = combine_transforms(base_transform, &gs_clone.ctm);
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        log::debug!("Do: rendering XObject '{}'", name);
                        // §11.4.7 + §11.7.4 + §11.4 cycle: the entire
                        // XObject paint (Form or Image) sits inside the
                        // snapshot bracket so a /SMask attached via
                        // ExtGState modulates the cumulative
                        // contribution. Image XObjects always behave as
                        // fill-side paints; Form XObjects honour their
                        // own internal ExtGState changes (the snapshot
                        // captures the page-level state, the Form runs
                        // recursively, and the apply blends the Form's
                        // contribution against the captured backdrop).
                        //
                        // Per-subtype dispatch for the post-Do colour-
                        // lane modulators: Image / ImageMask XObjects do
                        // NOT execute their own paint operators — their
                        // pixel data is painted using the outer
                        // graphics state, so the post-Do CMYK compose,
                        // overprint and spot-lane mirrors are how those
                        // lanes learn about the contribution. Form
                        // XObjects DO execute their own paint operators
                        // (Fill / Stroke / FillStroke / Do / ShowText /
                        // shading), each of which runs its own per-
                        // paint sidecar mirror with the FORM's gs at
                        // the time of the paint. Re-applying the outer
                        // gs's CMYK / overprint / spot mirror after a
                        // Form Do would composite the form's region
                        // again with whatever colour the OUTER gs had,
                        // double-counting (and, when the outer colour
                        // differs from the form's, overwriting the
                        // form's mirror writes — the QA-6 / QA-6-DIAG-2
                        // failure mode where outer /K's iteration 2
                        // /Inner Do lost the inner Form's spot
                        // contribution). SMask attenuation always
                        // applies — an outer /SMask gs in effect at the
                        // Do attaches to the Do's entire region
                        // regardless of how the inner produced its
                        // pixels.
                        let xobj_dict = self.xobject_dict(name, resources, doc);
                        let xobj_subtype = xobj_dict
                            .as_ref()
                            .and_then(|d| d.get("Subtype"))
                            .and_then(|o| o.as_name())
                            .map(String::from);
                        let is_form = matches!(xobj_subtype.as_deref(), Some("Form"));
                        // Table 89: an image's own /SMask overrides the
                        // graphics state's soft mask for that image.
                        let image_smask = matches!(xobj_subtype.as_deref(), Some("Image"))
                            && xobj_dict.as_ref().is_some_and(|d| {
                                d.get("SMask").is_some_and(|m| !matches!(m, Object::Null))
                            });
                        let (smask_snap, smask_spot_snap) = if image_smask {
                            (None, None)
                        } else {
                            (
                                self.smask_snapshot(pixmap, &gs_clone),
                                self.smask_spot_snapshot(&gs_clone),
                            )
                        };
                        // §8.6.7: nonzero overprint mode "shall not apply to
                        // the painting of images", and under mode 0 a
                        // composite's process lanes take the paint as drawn,
                        // so the pass composing the current colour over the
                        // footprint is for a stencil mask alone, which paints
                        // that colour. A sampled image's colours are its own.
                        let stencil = xobj_dict.as_ref().is_some_and(|d| {
                            d.get("ImageMask").and_then(Object::as_bool) == Some(true)
                        });
                        let overprint_snap = if is_form || !stencil {
                            None
                        } else {
                            self.overprint_snapshot(pixmap, &gs_clone, true)
                        };
                        // The compose paints the current colour: a stencil
                        // mask's paint, not a sampled image's own colours.
                        let cmyk_compose_snap = if is_form || !stencil {
                            None
                        } else {
                            self.cmyk_compose_snapshot(pixmap, &gs_clone, doc, true)
                        };
                        let spot_snap = if is_form {
                            None
                        } else {
                            self.spot_paint_snapshot(pixmap, &gs_clone, true)
                        };
                        // §8.9.5 + §8.9.6.2 + §11.7.3: rasterise the
                        // Image / ImageMask footprint + stencil-bit
                        // coverage so the spot mirror has a geometry-
                        // true per-pixel mask. Skipped for Form
                        // XObjects (their per-paint mirror runs
                        // inside the recursive content stream — the
                        // post-Do mirror for Forms is already
                        // suppressed by round 3's P0 fix).
                        let image_coverage = spot_snap.as_ref().and_then(|_| {
                            self.rasterise_image_xobject_coverage(
                                name, transform, &gs_clone, resources, doc, clip,
                            )
                        });
                        self.render_xobject(
                            pixmap,
                            name,
                            transform,
                            &gs_clone,
                            resources,
                            doc,
                            page_num,
                            clip,
                            base_transform,
                        )?;
                        if let Some(snap) = cmyk_compose_snap {
                            self.apply_cmyk_compose_after_paint(
                                pixmap, &snap, &gs_clone, doc, true,
                            );
                        }
                        if let Some(snap) = overprint_snap {
                            self.apply_overprint_after_paint(pixmap, &snap, &gs_clone, doc, true);
                        }
                        if let Some(snap) = spot_snap {
                            self.mirror_spot_paint_into_sidecar_with_coverage(
                                pixmap,
                                &snap,
                                image_coverage.as_deref(),
                                &gs_clone,
                                true,
                            );
                        }
                        if let Some(snap) = smask_snap {
                            self.apply_smask_after_paint(
                                pixmap,
                                &snap,
                                smask_spot_snap.as_deref(),
                                &gs_clone,
                                doc,
                                page_num,
                                resources,
                                base_transform,
                            )?;
                        }
                    }
                },

                // Inline image (`BI ... ID <data> EI`) — §8.9.7. Unlike a
                // `Do`-invoked image XObject, the pixel data sits directly in
                // the content stream (no indirect object, so no encryption
                // and no `/SMask` or `/Mask`, both of which the spec only
                // allows as indirect references). Expand the abbreviated
                // dictionary keys/values into the same shape
                // `extract_image_from_xobject` expects, wrap it in a
                // synthetic `Object::Stream`, and paint it through the same
                // `render_image`/`render_image_mask` used for `Do` images.
                Operator::InlineImage { dict, data } => {
                    if excluded_layer_depth == 0 {
                        let gs_clone = gs_stack.current().clone();
                        let transform = combine_transforms(base_transform, &gs_clone.ctm);
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        let expanded =
                            crate::extractors::images::expand_inline_image_dict((**dict).clone());
                        let is_image_mask = expanded
                            .get("ImageMask")
                            .map(|o| matches!(o, Object::Boolean(true)))
                            .unwrap_or(false);
                        let synthetic = Object::Stream {
                            dict: expanded,
                            data: bytes::Bytes::from(data.clone()),
                        };
                        if is_image_mask {
                            if let Err(e) = self.render_image_mask(
                                pixmap,
                                &synthetic,
                                None,
                                transform,
                                doc,
                                page_num,
                                clip,
                                &gs_clone,
                                base_transform,
                                resources,
                            ) {
                                report_skipped(format!(
                                    "Skipping unrenderable inline ImageMask: {e}"
                                ));
                            }
                        } else if let Err(e) = self.render_image(
                            pixmap, &synthetic, None, transform, doc, clip, None, None, &gs_clone,
                        ) {
                            report_skipped(format!("Skipping unrenderable inline image: {e}"));
                        }
                    }
                },

                // Text positioning
                Operator::Td { tx, ty } => {
                    if in_text_object {
                        let gs = gs_stack.current_mut();
                        let translation = Matrix::translation(*tx, *ty);
                        gs.text_line_matrix = translation.multiply(&gs.text_line_matrix);
                        gs.text_matrix = gs.text_line_matrix;
                        log::debug!("Td: [{}, {}], text_matrix now: {:?}", tx, ty, gs.text_matrix);
                    }
                },
                Operator::TD { tx, ty } => {
                    if in_text_object {
                        let gs = gs_stack.current_mut();
                        gs.leading = -(*ty);
                        let translation = Matrix::translation(*tx, *ty);
                        gs.text_line_matrix = translation.multiply(&gs.text_line_matrix);
                        gs.text_matrix = gs.text_line_matrix;
                        log::debug!("TD: [{}, {}], text_matrix now: {:?}", tx, ty, gs.text_matrix);
                    }
                },
                Operator::Tm { a, b, c, d, e, f } => {
                    if in_text_object {
                        let gs = gs_stack.current_mut();
                        gs.text_matrix = Matrix {
                            a: *a,
                            b: *b,
                            c: *c,
                            d: *d,
                            e: *e,
                            f: *f,
                        };
                        gs.text_line_matrix = gs.text_matrix;
                        log::debug!(
                            "Tm: [{}, {}, {}, {}, {}, {}], text_matrix now: {:?}",
                            a,
                            b,
                            c,
                            d,
                            e,
                            f,
                            gs.text_matrix
                        );
                    }
                },
                Operator::TStar => {
                    if in_text_object {
                        let gs = gs_stack.current_mut();
                        let leading = gs.leading;
                        let translation = Matrix::translation(0.0, -leading);
                        gs.text_line_matrix = translation.multiply(&gs.text_line_matrix);
                        gs.text_matrix = gs.text_line_matrix;
                        log::debug!("T*: text_matrix now: {:?}", gs.text_matrix);
                    }
                },
                Operator::Tf { font, size } => {
                    // Cache the font's writing mode on the graphics state so
                    // the rasterizer hot path can branch on a single
                    // primitive read instead of dereferencing the FontInfo
                    // through the cache for every glyph.
                    let wmode = self.fonts.get(font).map(|f| f.wmode).unwrap_or(0);
                    let gs = gs_stack.current_mut();
                    gs.font_name = Some(font.clone());
                    gs.font_size = *size;
                    gs.text_wmode = wmode;
                },

                // Extended graphics state
                Operator::SetExtGState { dict_name } => {
                    // Fast path: resource dict is already resolved (see top of
                    // this function), so the per-`gs` cost is one HashMap
                    // lookup + one resolve of the small inner state dict.
                    let entry = ext_g_state_cache
                        .entry(dict_name.clone())
                        .or_insert_with(|| {
                            if let Some(states) = ext_g_states {
                                if let Some(state_obj) = states.get(dict_name) {
                                    return parse_ext_g_state_inner(state_obj, doc)
                                        .unwrap_or_default();
                                }
                            }
                            ParsedExtGState::default()
                        });
                    entry.apply(gs_stack.current_mut());
                    // Table 58: `/Font [font size]` is `Tf`. The font is named
                    // by reference; it is held under a key of its own, the
                    // object shared with any resource name for it through the
                    // document's font cache.
                    if let Some((font_ref, size)) = entry.params.font {
                        let key = format!("\u{1}ExtGState font {} {}", font_ref.id, font_ref.gen);
                        if !self.fonts.contains_key(&key) {
                            match doc.get_or_load_font_for_rendering(&Object::Reference(font_ref)) {
                                Ok(info) => {
                                    self.fonts.insert(key.clone(), info);
                                },
                                Err(e) => {
                                    // Not tried again at the next `gs` of this
                                    // dictionary.
                                    log::warn!("ExtGState /Font {font_ref}: {e}");
                                    entry.params.font = None;
                                },
                            }
                        }
                        let wmode = self.fonts.get(&key).map(|f| f.wmode).unwrap_or(0);
                        let gs = gs_stack.current_mut();
                        gs.font_name = Some(key);
                        gs.font_size = size;
                        gs.text_wmode = wmode;
                    }
                },

                // EndPath (n operator): discard current path without painting,
                // but apply any pending clip. Per PDF spec, W n is the standard
                // way to set a clipping path without filling or stroking.
                // §8.11.3.2: the clip applies inside hidden content too.
                Operator::EndPath => {
                    materialise_deferred_clip(&mut pending_clip, &mut deferred_clip, &current_path);
                    apply_pending_clip(
                        &mut pending_clip,
                        &mut clip_stack,
                        pixmap,
                        base_transform,
                        &gs_stack,
                    );
                    current_path = PathBuilder::new();
                },

                // Shading (gradient) operator — suppressed when inside excluded layer
                Operator::PaintShading { name } => {
                    if excluded_layer_depth == 0 {
                        let mut gs_clone = gs_stack.current().clone();
                        // §8.7.4 + §11.7.3: when the shading's
                        // /ColorSpace is /Separation or non-process
                        // /DeviceN, surface the ink-name list (paired
                        // with the /Function /C0 endpoint tints) onto
                        // `gs_clone.fill_spot_inks` so the spot mirror
                        // sees a non-empty source ink set and fires.
                        // Without this the shading paint silently
                        // bypasses the spot mirror because the gating
                        // (`spot_paint_active`) checks
                        // `gs.fill_spot_inks`, which is otherwise
                        // populated only by `cs`/`scn` colour-set
                        // operators — none of which fire before `sh`.
                        if !self.spot_paint_active(&gs_clone, true) && self.cmyk_sidecar.is_some() {
                            if let Some(inks) = self.resolve_shading_spot_inks(name, resources, doc)
                            {
                                if !inks.is_empty() {
                                    gs_clone.fill_spot_inks = inks;
                                }
                            }
                        }
                        let transform = combine_transforms(base_transform, &gs_clone.ctm);
                        let clip = clip_stack.last().and_then(|c| c.as_deref());
                        // §11.4.7 + §11.7.4 + §11.4 cycle: shading is
                        // a fill-side paint, so the snapshot/apply
                        // cadence mirrors the path-Fill arm. The
                        // overprint and compose-first paths short-
                        // circuit when the active fill colour is not
                        // CMYK (the shading paint's per-pixel colour
                        // comes from the gradient interpolator, not
                        // `gs.fill_color_cmyk`), so they only fire when
                        // the page set a CMYK fill before invoking
                        // `sh`.
                        let smask_snap = self.smask_snapshot(pixmap, &gs_clone);
                        let smask_spot_snap = self.smask_spot_snapshot(&gs_clone);
                        // §8.6.7: nor to "colours that are the result of a
                        // computation, such as those in a shading pattern";
                        // the gradient's colours are not the current colour.
                        let overprint_snap = None::<Vec<u8>>;
                        // Nor is it the colour the CMYK compose paints, which
                        // is the current colour.
                        let cmyk_compose_snap = None::<Vec<u8>>;
                        let spot_snap = self.spot_paint_snapshot(pixmap, &gs_clone, true);
                        // §8.7.4 + §11.7.3: rasterise the shading
                        // geometry (intersected with the active clip)
                        // so the spot mirror sees the geometry-true
                        // per-pixel coverage of the gradient.
                        let shading_coverage = spot_snap.as_ref().and_then(|_| {
                            self.rasterise_shading_coverage(
                                name, transform, &gs_clone, resources, doc, clip,
                            )
                        });
                        self.render_shading(
                            pixmap, name, transform, &gs_clone, resources, doc, clip,
                        )?;
                        if let Some(snap) = cmyk_compose_snap {
                            self.apply_cmyk_compose_after_paint(
                                pixmap, &snap, &gs_clone, doc, true,
                            );
                        }
                        if let Some(snap) = overprint_snap {
                            self.apply_overprint_after_paint(pixmap, &snap, &gs_clone, doc, true);
                        }
                        if let Some(snap) = spot_snap {
                            self.mirror_spot_paint_into_sidecar_with_coverage(
                                pixmap,
                                &snap,
                                shading_coverage.as_deref(),
                                &gs_clone,
                                true,
                            );
                        }
                        if let Some(snap) = smask_snap {
                            self.apply_smask_after_paint(
                                pixmap,
                                &snap,
                                smask_spot_snap.as_deref(),
                                &gs_clone,
                                doc,
                                page_num,
                                resources,
                                base_transform,
                            )?;
                        }
                    }
                },

                // Marked content operators — track OCG layer exclusion
                Operator::BeginMarkedContent { .. } => {
                    marked_content_is_excluded.push(false);
                },
                Operator::BeginMarkedContentDict { tag, properties } => {
                    let mut is_excluded = false;
                    // Tag "OC" scopes can hide content even with empty excluded_layers
                    // when the OCMD uses /VE /Not or /P /AllOff/AnyOff (the
                    // expression evaluates with all OCGs on by default). We can
                    // only short-circuit cheaply for simple OCG refs, which the
                    // optional_content module handles internally.
                    if tag == "OC" {
                        is_excluded = crate::optional_content::resolve_and_check_ocg_excluded(
                            properties,
                            Some(resources),
                            Some(doc),
                            excluded_layers,
                        );
                    }
                    if is_excluded {
                        excluded_layer_depth += 1;
                    }
                    marked_content_is_excluded.push(is_excluded);
                },
                Operator::EndMarkedContent => {
                    if let Some(was_excluded) = marked_content_is_excluded.pop() {
                        if was_excluded && excluded_layer_depth > 0 {
                            excluded_layer_depth -= 1;
                        }
                    }
                },

                _ => {},
            }
        }

        Ok(())
    }

    /// Returns `true` when the font currently selected in `gs` is a Type 3
    /// font. Type 3 glyphs are user-defined content streams, rendered by
    /// [`Self::render_type3_text`] rather than the outline rasteriser.
    fn current_font_is_type3(&self, gs: &GraphicsState) -> bool {
        gs.font_name
            .as_deref()
            .and_then(|n| self.fonts.get(n))
            .map(|f| f.subtype == "Type3")
            .unwrap_or(false)
    }

    /// Render a Type 3 `TJ` array: each string element paints glyphs and each
    /// numeric element shifts the cursor by `-offset/1000 × Tfs` (× `Th` in
    /// horizontal writing, [`GraphicsState::tj_adjustment`]) along the
    /// writing axis. Returns the total text-space advance; the caller applies
    /// it once via `advance_text_matrix`.
    fn render_type3_tj_array(
        &mut self,
        pixmap: &mut Pixmap,
        array: &[crate::content::operators::TextElement],
        base_transform: Transform,
        gs: &GraphicsState,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
    ) -> Result<f32> {
        use crate::content::operators::TextElement;
        // A local graphics-state copy tracks the cursor across elements; the
        // real text matrix is advanced once by the caller with the returned sum.
        let mut gs_local = gs.clone();
        let mut total = 0.0f32;
        for element in array {
            match element {
                TextElement::String(text) => {
                    let adv = self.render_type3_text(
                        pixmap,
                        text,
                        base_transform,
                        &gs_local,
                        doc,
                        page_num,
                        resources,
                    )?;
                    gs_local.advance_text_matrix(adv);
                    total += adv;
                },
                TextElement::Offset(offset) => {
                    let shift = gs_local.tj_adjustment(*offset);
                    gs_local.advance_text_matrix(shift);
                    total += shift;
                },
            }
        }
        Ok(total)
    }

    /// Render one Type 3 text string. For each byte code the glyph name is
    /// resolved through the font's `/Encoding` `/Differences`, its `/CharProcs`
    /// content stream is executed under `FontMatrix × text-space × CTM`
    /// (ISO 32000-1 §9.6.5) using the font's own `/Resources`, and the cursor
    /// is advanced by the glyph width. Returns the total text-space advance.
    fn render_type3_text(
        &mut self,
        pixmap: &mut Pixmap,
        text: &[u8],
        base_transform: Transform,
        gs: &GraphicsState,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
    ) -> Result<f32> {
        let font_name = match gs.font_name.as_deref() {
            Some(n) => n,
            None => return Ok(0.0),
        };
        let font_info = match self.fonts.get(font_name) {
            Some(f) => Arc::clone(f),
            None => return Ok(0.0),
        };

        // Total advance for the whole string. Computed up front so it is
        // applied even when individual glyph descriptions are missing, and
        // shared with the outline text path for a consistent cursor.
        let string_advance = self.text_rasterizer.measure_text(text, gs, &self.fonts);

        // Resolve the raw Type 3 font dictionary from the resource tree.
        let font_dict_obj = resources
            .as_dict()
            .and_then(|rd| rd.get("Font"))
            .and_then(|f| doc.resolve_object(f).ok())
            .and_then(|fonts| fonts.as_dict().and_then(|fd| fd.get(font_name)).cloned())
            .and_then(|fref| doc.resolve_object(&fref).ok());
        let font_dict = match font_dict_obj.as_ref().and_then(|o| o.as_dict()) {
            Some(d) => d,
            None => return Ok(string_advance),
        };

        // Glyph-space → text-space FontMatrix (default 1/1000 em, Type 1-like).
        let font_matrix = type3_font_matrix(font_dict);

        // /CharProcs (glyph name → content stream).
        let char_procs_obj = font_dict
            .get("CharProcs")
            .and_then(|o| doc.resolve_object(o).ok());
        let char_procs = match char_procs_obj.as_ref().and_then(|o| o.as_dict()) {
            Some(cp) => cp,
            None => return Ok(string_advance),
        };

        // The font's own /Resources, falling back to the page/form resources.
        let font_resources = font_dict
            .get("Resources")
            .and_then(|o| doc.resolve_object(o).ok())
            .unwrap_or_else(|| resources.clone());

        // combined_base = base · CTM · Tm  (user→device · text matrix).
        let transform = combine_transforms(base_transform, &gs.ctm);
        let tm = &gs.text_matrix;
        let combined_base =
            transform.pre_concat(Transform::from_row(tm.a, tm.b, tm.c, tm.d, tm.e, tm.f));

        let font_size = gs.font_size;
        let h_scale = gs.horizontal_scaling / 100.0;
        // §9.3.6: "Only a value of 3 for text rendering mode shall have any
        // effect on text displayed in a Type 3 font" — its glyph procedures
        // paint as they paint. Mode 3 (invisible) suppresses them; every other
        // mode, clip-only 7 included, paints them normally.
        let paint_glyphs = gs.render_mode != 3;

        // Load the Type 3 font's own resources into the font / colour-space
        // caches for the duration of the glyph descriptions (mirrors the Form
        // XObject path so CharProcs that reference fonts / XObjects resolve).
        let saved_fonts = self.fonts.clone();
        let saved_color_spaces = self.color_spaces.clone();
        let _ = self.load_resources(doc, &font_resources);

        // §9.6.5: a d1 glyph "shall be painted using the current fill
        // colour", and §8.7.4.1 names Tj among the operators a shading pattern
        // set as that colour may paint with. An outline glyph under a pattern
        // fill already becomes a coverage mask for the pattern; a Type 3
        // stencil took the graphics state's default black instead.
        // Stencils are drawn into a scratch pixmap here and the pattern is
        // painted through their coverage after the loop; d0 glyphs, which
        // set their own colours, go straight to the page.
        let pattern_fill = paint_glyphs && self.text_takes_a_fill_pattern(gs);
        let mut stencil_coverage: Option<Pixmap> = if pattern_fill {
            Pixmap::new(pixmap.width(), pixmap.height())
        } else {
            None
        };

        // §11.6.5.1: the graphics state's soft mask modulates the text as it
        // modulates any paint. One snapshot brackets the whole string, as for
        // outline text; the glyph descriptions paint unmasked inside it (a
        // description starts from a graphics state of its own).
        let smask_snap = if paint_glyphs {
            self.smask_snapshot(pixmap, gs)
        } else {
            None
        };
        let smask_spot_snap = smask_snap
            .as_ref()
            .and_then(|_| self.smask_spot_snapshot(gs));

        let mut x_cursor = 0.0f32;
        for &code in text {
            // §9.2.4: a glyph's width is in GLYPH space, and §9.6.5 makes
            // `/FontMatrix` the map from glyph space to text space — the same
            // matrix already applied to the placement below. Dividing by 1000
            // hard-codes the Type 1 matrix, so a Type 3 font declaring its own
            // loses every advance and its glyphs pile up on the first.
            //
            // A file declares `/FontMatrix [1 0 0 1 0 0]` with widths of
            // 0.6: at 14 pt that gave 0.0084 pt per glyph, and its whole slug
            // line painted 104 pixels across x 10..18 where MuPDF spans
            // x 10..386.
            //
            // `font_matrix_a` is the matrix's horizontal scale — zero under a
            // 90-degree rotation, 0.001 only for a non-finite value — and its
            // own doc comment states this contract:
            // `advance_in_text_space = width x font_matrix_a x font_size`.
            let glyph_adv =
                font_info.get_glyph_width(code as u16) * font_size * font_info.font_matrix_a;

            if paint_glyphs {
                if let Some(name) = font_info.diff_glyph_names.get(&code) {
                    if let Some(stream) = char_procs.get(name).filter(|_| self.charge_type3_glyph())
                    {
                        if let Some(data) = self.type3_charproc(doc, stream) {
                            // Glyph placement: combined_base · translate(cursor)
                            // · scale(Tfs × Th, Tfs) · FontMatrix — §9.4.4's Trm,
                            // so Tz narrows or widens the glyph as it does its
                            // advance. The cursor is the un-scaled x position
                            // with Th applied at placement, matching the
                            // outline text path.
                            let px = x_cursor * h_scale;
                            let glyph_transform = combined_base
                                .pre_translate(px, gs.text_rise)
                                .pre_scale(font_size * h_scale, font_size)
                                .pre_concat(font_matrix);
                            match stencil_coverage.as_mut() {
                                Some(scratch) if self.type3_glyph_is_stencil(&data) => {
                                    let _ = self.render_type3_glyph(
                                        scratch,
                                        &data,
                                        glyph_transform,
                                        doc,
                                        page_num,
                                        &font_resources,
                                        Type3Colours {
                                            fill: (0.0, 0.0, 0.0),
                                            stroke: (0.0, 0.0, 0.0),
                                            fill_alpha: 1.0,
                                            stroke_alpha: 1.0,
                                        },
                                    );
                                },
                                _ => {
                                    // §9.6.5: a `d1` glyph is a mask for the
                                    // text's paint — the stroke colour when the
                                    // text is only stroked (Tr 1, 5), the fill
                                    // colour otherwise — so its fills and
                                    // strokes alike take that one colour.
                                    let paint = if matches!(gs.render_mode, 1 | 5) {
                                        gs.stroke_color_rgb
                                    } else {
                                        gs.fill_color_rgb
                                    };
                                    let colours = Type3Colours {
                                        fill: paint,
                                        stroke: paint,
                                        fill_alpha: gs.fill_alpha,
                                        stroke_alpha: gs.stroke_alpha,
                                    };
                                    // Knockout is only in play for transparent paint
                                    // in a text object that has it; an opaque glyph
                                    // loses nothing by being painted directly.
                                    // The glyph is painted in the text's blend mode as well
                                    // as its alpha; its soft mask is applied to the whole
                                    // string after the loop.
                                    let prev_blend = self.type3_blend.take();
                                    if gs.blend_mode != "Normal" {
                                        self.type3_blend = Some(gs.blend_mode.clone());
                                    }
                                    let knockout =
                                        super::text_rasterizer::text_knockout_applies(gs);
                                    let glyph_box =
                                        type3_glyph_device_box(font_dict, glyph_transform, pixmap)
                                            .filter(|_| knockout);
                                    if knockout && glyph_box.is_none() {
                                        self.report_type3_without_knockout(
                                            "its font declares no usable /FontBBox",
                                        );
                                    }
                                    if !glyph_box.is_some_and(|glyph_box| {
                                        self.knock_out_type3_glyph(
                                            pixmap,
                                            &data,
                                            glyph_transform,
                                            doc,
                                            page_num,
                                            &font_resources,
                                            colours,
                                            gs,
                                            glyph_box,
                                        )
                                    }) {
                                        let _ = self.render_type3_glyph(
                                            pixmap,
                                            &data,
                                            glyph_transform,
                                            doc,
                                            page_num,
                                            &font_resources,
                                            colours,
                                        );
                                    }
                                    self.type3_blend = prev_blend;
                                },
                            }
                        }
                    }
                }
            }

            x_cursor += glyph_adv + gs.char_space;
            if code == 0x20 {
                x_cursor += gs.word_space;
            }
        }

        self.fonts = saved_fonts;
        self.color_spaces = saved_color_spaces;

        if let Some(scratch) = stencil_coverage {
            if scratch.data().iter().skip(3).step_by(4).any(|&a| a != 0) {
                let mask =
                    tiny_skia::Mask::from_pixmap(scratch.as_ref(), tiny_skia::MaskType::Alpha);
                // The pattern is a resource of the stream that showed the
                // text, not of the Type 3 font (§8.7.2 NOTE 1).
                self.paint_pattern_through_mask_from_resources(
                    pixmap,
                    &mask,
                    base_transform,
                    gs,
                    PaintSide::Fill,
                    doc,
                    page_num,
                    resources,
                )?;
            }
        }
        if let Some(snap) = smask_snap {
            self.apply_smask_after_paint(
                pixmap,
                &snap,
                smask_spot_snap.as_deref(),
                gs,
                doc,
                page_num,
                resources,
                base_transform,
            )?;
        }
        Ok(string_advance)
    }

    /// Paint a `d1` glyph as an element of its text object's knockout group
    /// (§9.3.8, `/TK true`), the way an outline glyph is: the glyph over the text
    /// object's backdrop, and its coverage alone, are taken into the page so
    /// that it replaces what the glyphs before it left instead of compositing
    /// over them. `false` when knockout does not apply (opaque glyph, `/TK`
    /// false, no open text object): the caller paints the glyph directly.
    #[allow(clippy::too_many_arguments)]
    fn knock_out_type3_glyph(
        &mut self,
        pixmap: &mut Pixmap,
        data: &[u8],
        glyph_transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        colours: Type3Colours,
        gs: &GraphicsState,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
    ) -> bool {
        // An empty box (the declared box lies off the raster) says nothing about
        // where the glyph is: it is painted directly.
        if x1 <= x0 || y1 <= y0 {
            return false;
        }
        let (bw, bh) = (x1 - x0, y1 - y0);
        let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
        // Only a glyph of the text itself is knocked out: a glyph shown by another
        // glyph's own description would make a scratch pair at every level.
        let area = (bw as u64) * (bh as u64);
        if self.type3_depth > 0 {
            self.report_type3_without_knockout("it is shown by another glyph's description");
            return false;
        }
        if area > TYPE3_KNOCKOUT_GLYPH_MAX_PIXELS || area > self.type3_knockout_pixels {
            self.report_type3_without_knockout(
                "its box is too large or the render's budget for it is spent",
            );
            return false;
        }
        let Some(backdrop) =
            super::text_rasterizer::text_knockout_backdrop_region(pixmap, gs, x0, y0, bw, bh)
        else {
            self.report_type3_without_knockout(
                "its box lies outside the backdrop kept for the text object",
            );
            return false;
        };
        // The scratch is paid for before it is used, whether or not the knockout
        // goes ahead: a font whose box is always too small must not be allowed to
        // make and render two scratch rasters for every glyph of a long text.
        self.type3_knockout_pixels -= area;
        let (Some(mut over), Some(mut coverage)) =
            (Pixmap::new(bw as u32, bh as u32), Pixmap::new(bw as u32, bh as u32))
        else {
            self.report_type3_without_knockout("the scratch raster for it could not be allocated");
            return false;
        };
        let local = glyph_transform.post_translate(-(x0 as f32), -(y0 as f32));
        // The scratch is the glyph's box: the clip is cropped to it for the two
        // passes below, and restored after.
        let page_clip = self.type3_clip.clone();
        let box_clip = page_clip
            .as_deref()
            .map(|c| Arc::new(crop_mask(c, x0 as u32, y0 as u32, bw as u32, bh as u32)));
        // The coverage is drawn unclipped, so that the test below sees the whole
        // glyph (a clip that blanked the box's edge would hide a glyph that runs
        // past it), and the clip is applied to it after the test.
        self.type3_clip = None;
        // The coverage first, alone: a glyph that reaches an edge of its box that
        // is not an edge of the raster is larger than the box its font declared (or
        // the font declared none), and the knockout would cut it off. Nothing has
        // been written to the page yet, so it is painted directly instead.
        let opaque = Type3Colours {
            fill: (1.0, 1.0, 1.0),
            stroke: (1.0, 1.0, 1.0),
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
        };
        // The coverage is the glyph's shape alone: not blended.
        let blend = self.type3_blend.take();
        let _ =
            self.render_type3_glyph(&mut coverage, data, local, doc, page_num, resources, opaque);
        self.type3_blend = blend;
        let alpha_at = |col: usize, row: usize| coverage.data()[(row * bw + col) * 4 + 3] != 0;
        let reaches_edge = (x0 > 0 && (0..bh).any(|r| alpha_at(0, r)))
            || (x1 < w && (0..bh).any(|r| alpha_at(bw - 1, r)))
            || (y0 > 0 && (0..bw).any(|c| alpha_at(c, 0)))
            || (y1 < h && (0..bw).any(|c| alpha_at(c, bh - 1)));
        if reaches_edge {
            self.type3_clip = page_clip;
            self.report_type3_without_knockout("it is larger than its font's /FontBBox");
            return false;
        }
        if let Some(clip) = box_clip.as_deref() {
            for (px, &m) in coverage
                .data_mut()
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(clip.data())
            {
                for v in px {
                    *v = ((u16::from(*v) * u16::from(m) + 127) / 255) as u8;
                }
            }
        }
        self.type3_clip = box_clip;
        over.data_mut().copy_from_slice(&backdrop);
        let _ = self.render_type3_glyph(&mut over, data, local, doc, page_num, resources, colours);
        self.type3_clip = page_clip;
        super::text_rasterizer::knock_out_region(
            pixmap,
            (x0, y0, bw, bh),
            &backdrop,
            &over,
            &coverage,
            super::text_rasterizer::text_shape_alpha(gs),
        );
        true
    }

    /// Charge one glyph to the render's Type 3 budget ([`MAX_TYPE3_GLYPHS_DRAWN`]),
    /// before its description is decoded: `false`, reported once, when the
    /// budget is spent and the glyph is not to be drawn.
    fn charge_type3_glyph(&mut self) -> bool {
        if self.type3_glyphs_left > 0 {
            self.type3_glyphs_left -= 1;
            return true;
        }
        if !self.type3_budget_reported {
            self.type3_budget_reported = true;
            report_skipped(format!(
                "the render's budget of {MAX_TYPE3_GLYPHS_DRAWN} Type 3 glyph descriptions is \
                 spent; the remaining Type 3 glyphs are not drawn"
            ));
        }
        false
    }

    /// Say, once per render, that a Type 3 glyph is painted without the knockout of
    /// its text object (it is then composited over what lies beneath, alpha
    /// included, so an overlap shows both layers).
    fn report_type3_without_knockout(&mut self, why: &str) {
        if !self.type3_knockout_reported {
            self.type3_knockout_reported = true;
            report_skipped(format!("a Type 3 glyph is painted without text knockout: {why}"));
        }
    }

    /// Execute a single Type 3 glyph description under `glyph_transform`. The
    /// first glyph operator selects the colour model: `d1` marks a stencil
    /// painted with the current fill colour (all colour operators inside are
    /// ignored), while `d0` lets the glyph set its own colours (ISO 32000-1
    /// §9.6.5). Malformed streams and over-deep recursion are skipped.
    /// The decoded description of the Type 3 glyph `stream`, decoded once a
    /// page when it is an object of its own.
    fn type3_charproc(&mut self, doc: &PdfDocument, stream: &Object) -> Option<Arc<Vec<u8>>> {
        let Some(r) = stream.as_reference() else {
            return decode_type3_charproc(doc, stream).map(Arc::new);
        };
        if let Some(seen) = self.type3_charprocs.get(&r) {
            return seen.clone();
        }
        let data = decode_type3_charproc(doc, stream).map(Arc::new);
        let len = data.as_ref().map_or(0, |d| d.len());
        if self.type3_bytes_held + len <= MAX_CACHED_TYPE3_BYTES {
            self.type3_bytes_held += len;
            self.type3_charprocs.insert(r, data.clone());
        }
        data
    }

    /// Whether the Type 3 glyph description `data` is a stencil (`d1`),
    /// from its operators parsed without inline-image colour spaces.
    fn type3_glyph_is_stencil(&mut self, data: &[u8]) -> bool {
        self.type3_parse(data, None)
            .is_some_and(|ops| type3_operators_are_stencil(&ops))
    }

    /// The operators of Type 3 glyph description `data`, parsed once a page
    /// for each set of inline-image colour spaces (`under`; `None` parses
    /// without them), or `None` where it does not parse. A hit is checked
    /// against the bytes, so it is what a parse would give.
    fn type3_parse(
        &mut self,
        data: &[u8],
        under: Option<&HashMap<String, u64>>,
    ) -> Option<Arc<Vec<Operator>>> {
        use std::hash::{Hash, Hasher};
        let key = under.map(|c| {
            let mut k: Vec<(String, u64)> = c.iter().map(|(n, v)| (n.clone(), *v)).collect();
            k.sort();
            k
        });
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        data.hash(&mut hasher);
        let digest = hasher.finish();
        if let Some(found) = self
            .type3_parsed
            .get(&digest)
            .and_then(|all| all.iter().find(|g| g.under == key && g.data == data))
        {
            return found.operators.clone();
        }
        crate::work::add(crate::work::Work::Type3DescriptionParses, 1);
        let parsed = match under {
            Some(c) => {
                crate::content::with_inline_image_colour_spaces(c, || parse_content_stream(data))
            },
            None => parse_content_stream(data),
        };
        let operators = parsed.ok().map(Arc::new);
        if self.type3_bytes_held + data.len() <= MAX_CACHED_TYPE3_BYTES {
            self.type3_bytes_held += data.len();
            self.type3_parsed
                .entry(digest)
                .or_default()
                .push(ParsedGlyph {
                    data: data.to_vec(),
                    under: key,
                    operators: operators.clone(),
                });
        }
        operators
    }

    fn render_type3_glyph(
        &mut self,
        pixmap: &mut Pixmap,
        data: &[u8],
        glyph_transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        colours: Type3Colours,
    ) -> Result<()> {
        if self.type3_depth >= MAX_TYPE3_DEPTH {
            if !self.type3_depth_reported {
                self.type3_depth_reported = true;
                report_skipped(format!(
                    "a Type 3 glyph nested more than {MAX_TYPE3_DEPTH} glyph descriptions deep \
                     is not drawn"
                ));
            }
            return Ok(());
        }
        let components = doc.inline_image_colour_space_components(Some(resources));
        let Some(operators) = self.type3_parse(data, Some(&components)) else {
            return Ok(()); // malformed glyph — skip, width already applied
        };
        let operators = &*operators;

        // Detect the d0 / d1 metric operator (parsed as `Other`). `d1` locks
        // the colours; `d0` leaves the glyph free to set its own.
        let is_d1 = operators
            .iter()
            .find_map(|op| match op {
                Operator::Other { name, .. } if name == "d1" => Some(true),
                Operator::Other { name, .. } if name == "d0" => Some(false),
                _ => None,
            })
            .unwrap_or(false);

        self.type3_depth += 1;
        let prev_lock = self.type3_fill_lock.take();
        if is_d1 {
            self.type3_fill_lock = Some(colours);
        }
        let prev_alpha = self
            .type3_alpha
            .replace((colours.fill_alpha, colours.stroke_alpha));
        let result = self.execute_operators_hooked(
            pixmap,
            glyph_transform,
            &operators,
            doc,
            page_num,
            resources,
            self.type3_clip.clone(),
            None,
            None,
        );
        self.type3_alpha = prev_alpha;
        self.type3_fill_lock = prev_lock;
        self.type3_depth -= 1;
        result
    }

    /// Render a shading pattern (gradient).
    fn render_shading(
        &self,
        pixmap: &mut Pixmap,
        name: &str,
        transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Result<()> {
        // Table 137's non-separable modes: paint in Normal into a scratch
        // pixmap and compose it per pixel, as for paths and images.
        if let Some(mode) = crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            let mut normal = gs.clone();
            normal.blend_mode = "Normal".to_string();
            let mut result = Ok(());
            crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                result = self
                    .render_shading(scratch, name, transform, &normal, resources, doc, clip_mask);
            });
            return result;
        }
        // Look up shading resource. Retain the full resolved object — for
        // mesh shadings (Types 4-7) the geometry lives in the object's
        // stream body, which `as_dict()` alone would drop.
        let shading_obj = if let Object::Dictionary(res_dict) = resources {
            if let Some(shading_res) = res_dict.get("Shading") {
                let resolved = doc.resolve_object(shading_res)?;
                if let Some(shadings) = resolved.as_dict() {
                    if let Some(sh_obj) = shadings.get(name) {
                        Some(doc.resolve_object(sh_obj)?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let Some(shading_obj) = shading_obj else {
            log::debug!("Shading '{}' not found in resources", name);
            return Ok(());
        };

        self.render_shading_object(pixmap, &shading_obj, transform, gs, doc, clip_mask)
    }

    /// Paint an already-resolved shading object.
    ///
    /// Split out of `render_shading` so a type 2 (shading) pattern can reach
    /// the same painter: its shading is inline at `Pattern/<name>/Shading`
    /// rather than named in the `Shading` subdictionary, so there is nothing
    /// to look up by name.
    #[allow(clippy::too_many_arguments)]
    /// Intersect the active clip with a shading's own `/BBox` (Table 78).
    ///
    /// Returns `None` when the shading declares no box, when it is unusable,
    /// or when a mask cannot be allocated — in each case the caller keeps the
    /// clip it already had, because failing to allocate must never paint
    /// *less* than the file asked for.
    ///
    /// A box that cannot be rasterized is the one case where that reasoning
    /// inverts. If it lies wholly off-page it excludes everything, so keeping
    /// the old clip paints a shading the file asked to be hidden — §8.5.4 says
    /// content outside the clipping path shall not be painted. That case
    /// returns an empty mask; a merely enormous box that still reaches the page
    /// restricts nothing visible and still returns `None`.
    fn shading_bbox_mask(
        shading: &std::collections::HashMap<String, Object>,
        pixmap: &Pixmap,
        transform: Transform,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Option<tiny_skia::Mask> {
        let arr = shading.get("BBox")?.as_array()?;
        if arr.len() < 4 {
            return None;
        }
        let n = |i: usize| -> Option<f32> {
            arr.get(i).and_then(|o| {
                o.as_real()
                    .map(|r| r as f32)
                    .or_else(|| o.as_integer().map(|i| i as f32))
            })
        };
        let (x0, y0, x1, y1) = (n(0)?, n(1)?, n(2)?, n(3)?);
        // §7.9.5: a rectangle may be given by any two diagonally opposite
        // corners, so normalise rather than assume.
        let rect = tiny_skia::Rect::from_ltrb(x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1))?;

        let mut pb = PathBuilder::new();
        pb.push_rect(rect);
        let path = pb.finish()?;
        if !device_bounds_rasterizable(&path, transform) {
            // Two very different unrasterizable boxes, and they must not be
            // conflated — the same distinction the `W`/`W*` clip path already
            // draws.
            //
            // A `/BBox` placed wholly off-page excludes everything, so
            // discarding it paints the whole shading the file asked to be
            // hidden. §8.5.4: content outside the clipping path shall not be
            // painted, and Annex C.1 licenses *having* an arithmetic limit but
            // not resolving past one in the direction that paints more.
            if super::device_bounds_miss_pixmap(&path, transform, pixmap.width(), pixmap.height()) {
                log::debug!(
                    "shading /BBox lies wholly off-pixmap and cannot be rasterized;                      clipping the shading away: {:?}",
                    path.bounds()
                );
                return tiny_skia::Mask::new(pixmap.width(), pixmap.height());
            }
            // Merely enormous but still reaching the page: it restricts nothing
            // visible, so keeping the caller's existing clip is harmless and an
            // empty mask here would wrongly erase the shading.
            return None;
        }

        let mut mask = tiny_skia::Mask::new(pixmap.width(), pixmap.height())?;
        guarded_mask_fill_path(&mut mask, &path, tiny_skia::FillRule::Winding, true, transform);
        if let Some(c) = clip_mask {
            for (mv, cv) in mask.data_mut().iter_mut().zip(c.data().iter()) {
                *mv = (*mv).min(*cv);
            }
        }
        Some(mask)
    }

    fn render_shading_object(
        &self,
        pixmap: &mut Pixmap,
        shading_obj: &Object,
        transform: Transform,
        gs: &GraphicsState,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Result<()> {
        let mut shading = match shading_obj.as_dict() {
            Some(d) => d.clone(),
            None => {
                log::debug!("shading object is not a dictionary");
                return Ok(());
            },
        };
        Self::resolve_shading_geometry(&mut shading, doc);
        let shading_obj = Some(shading_obj.clone());

        // Table 78 (`docs/spec/pdf.md`:12997): a shading's own `/BBox` is "an
        // array of four numbers giving the left, bottom, right, and top
        // coordinates … interpreted in the shading's target coordinate space.
        // If present, this bounding box shall be applied as a temporary
        // clipping boundary when the shading is painted, in addition to the
        // current clipping path and any other clipping boundaries in effect."
        //
        // Without it a pattern fill covering more area than the shading
        // declares paints the whole fill: one page fills 595x842 with a
        // pattern whose shading is bounded to [72 72 540 720], and we covered
        // 74.3% of the page where the panel covers 51.9%.
        let bbox_clip = Self::shading_bbox_mask(&shading, pixmap, transform, clip_mask);
        let clip_mask = bbox_clip.as_ref().or(clip_mask);

        let shading_type = shading
            .get("ShadingType")
            .and_then(|o| o.as_integer())
            .unwrap_or(0);

        // Pre-resolve gradient endpoint colours through the resolution
        // pipeline for the shading types we migrate (axial=2, radial=3).
        // For both types the endpoint
        // colours live in the shading's `/Function` (Type 2 exponential
        // interpolation puts the endpoints directly in `/C0` and
        // `/C1`; Type 3 stitching wraps a sub-function whose first /
        // last sub-functions carry them). The current inline path reads
        // `/C0` and `/C1` raw and treats them as already-RGB, which
        // silently truncates DeviceCMYK to its first three components
        // and drops Separation tint-transform evaluation entirely. The
        // pipeline-resolved endpoints respect the shading dict's
        // `/ColorSpace`, so a Type 4 Separation `/C0` becomes the
        // function's actual output rather than a `1 - tint` fall-back.
        //
        // Types 1 (function-based) and 4-7 (mesh) carry per-point /
        // per-vertex colours, not endpoints; this wave does NOT migrate
        // them. They fall straight through to the existing inline path,
        // unmodified.
        let resolved_endpoints = if shading_type == 2 || shading_type == 3 {
            let extent = Self::shading_device_extent(&shading, shading_type, transform);
            self.pipeline_resolve_shading_endpoints(&shading, gs, doc, extent)
        } else {
            None
        };

        match shading_type {
            2 => self.render_axial_shading(
                pixmap,
                &shading,
                transform,
                gs,
                clip_mask,
                resolved_endpoints,
            ),
            3 => self.render_radial_shading(
                pixmap,
                &shading,
                transform,
                gs,
                clip_mask,
                resolved_endpoints,
            ),
            1 | 4 | 5 | 6 | 7 => {
                // Mesh (Types 4-7) and function-based (Type 1) shadings are
                // rasterised by the dedicated hand-written backend — they do
                // not map onto a tiny-skia gradient shader. Colours read from
                // the geometry stream (or produced by the shading's optional
                // `/Function`) are routed back through the standard §8.6
                // colour-space resolution path via this closure so DeviceN /
                // Separation / ICCBased colour spaces resolve identically to
                // the axial/radial endpoints.
                let shading_obj = match shading_obj.as_ref() {
                    Some(o) => o,
                    None => return Ok(()),
                };
                let resolved_cs = shading
                    .get("ColorSpace")
                    .and_then(|o| doc.resolve_object(o).ok());
                // §11.6.2: a shading is one object, so its overlapping
                // triangles or patches must not composite with each other at
                // the constant alpha. Under alpha < 1 the mesh is painted
                // opaque into a scratch pixmap and that composited once.
                let alpha = gs.fill_alpha;
                // Also under a blend mode (§11.3.5): the per-triangle compose
                // is source-over, so the mesh composites once with the mode.
                let translucent = alpha < 1.0 || gs.blend_mode != "Normal";
                let resolve_color = |comps: &[f32]| -> Option<(f32, f32, f32, f32)> {
                    let cs = resolved_cs.as_ref()?;
                    self.pipeline_resolve_components(
                        doc,
                        &self.color_spaces,
                        cs,
                        comps,
                        if translucent { 1.0 } else { alpha },
                    )
                    .map(|c| with_transfer(gs, c))
                };
                if translucent {
                    let Some(mut scratch) = Pixmap::new(pixmap.width(), pixmap.height()) else {
                        return Ok(());
                    };
                    crate::rendering::mesh_shading::render_mesh_shading(
                        &mut scratch,
                        &shading,
                        shading_obj,
                        shading_type,
                        transform,
                        doc,
                        clip_mask,
                        &resolve_color,
                    )?;
                    let paint = PixmapPaint {
                        opacity: alpha,
                        blend_mode: crate::rendering::pdf_blend_mode_to_skia(&gs.blend_mode),
                        ..PixmapPaint::default()
                    };
                    pixmap.draw_pixmap(0, 0, scratch.as_ref(), &paint, Transform::identity(), None);
                    return Ok(());
                }
                crate::rendering::mesh_shading::render_mesh_shading(
                    pixmap,
                    &shading,
                    shading_obj,
                    shading_type,
                    transform,
                    doc,
                    clip_mask,
                    &resolve_color,
                )
            },
            _ => {
                log::debug!("Unsupported shading type {shading_type}");
                Ok(())
            },
        }
    }

    /// Read a shading dictionary's geometry entries through indirect
    /// references, in place.
    ///
    /// ISO 32000-1:2008 §7.3.10: any object in a dictionary may be an
    /// indirect reference, and Tables 78, 80 and 81 do not make `/Coords`,
    /// `/Domain`, `/Extend` or `/BBox` direct. The shading code reads them
    /// with `as_array()`, which is `None` for a reference: an indirect
    /// `/Coords` painted nothing, and an indirect `/Domain` or `/Extend`
    /// silently took its default. The same holds for a function shading's
    /// `/Matrix` (Table 79) and a mesh shading's `/Decode` and bit depths
    /// (Tables 82–85), and for the numbers inside each of these arrays.
    /// `/Function` and `/ColorSpace` are resolved where they are used.
    fn resolve_shading_geometry(
        shading: &mut std::collections::HashMap<String, Object>,
        doc: &PdfDocument,
    ) {
        const KEYS: [&str; 11] = [
            "ShadingType",
            "Coords",
            "Domain",
            "Extend",
            "BBox",
            "Matrix",
            "Decode",
            "BitsPerCoordinate",
            "BitsPerComponent",
            "BitsPerFlag",
            "VerticesPerRow",
        ];
        let resolve = |key: &str, value: &mut Object| {
            if matches!(value, Object::Reference(_)) {
                match doc.resolve_object(value) {
                    Ok(resolved) => *value = resolved,
                    Err(e) => report_skipped(format!(
                        "a shading's /{key} does not resolve ({e}); it is read as absent"
                    )),
                }
            }
        };
        for key in KEYS {
            if let Some(value) = shading.get_mut(key) {
                resolve(key, value);
                if let Object::Array(items) = value {
                    for item in items {
                        resolve(key, item);
                    }
                }
            }
        }
    }

    /// The length in device pixels over which an axial or radial shading's
    /// parameter runs — the axis for type 2, the larger circle's diameter
    /// for type 3 — under `transform`; `None` when `/Coords` is unusable.
    /// It bounds how many gradient stops can be told apart on the page.
    fn shading_device_extent(
        shading: &std::collections::HashMap<String, Object>,
        shading_type: i64,
        transform: Transform,
    ) -> Option<f32> {
        let coords: Vec<f32> = shading
            .get("Coords")?
            .as_array()?
            .iter()
            .filter_map(|o| {
                o.as_real()
                    .map(|r| r as f32)
                    .or_else(|| o.as_integer().map(|i| i as f32))
            })
            .collect();
        let scale = (transform.sx * transform.sy - transform.kx * transform.ky)
            .abs()
            .sqrt();
        let len = match (shading_type, coords.len()) {
            (2, 4) => (coords[2] - coords[0]).hypot(coords[3] - coords[1]),
            (3, 6) => 2.0 * coords[2].max(coords[5]),
            _ => return None,
        };
        (len * scale).is_finite().then_some(len * scale)
    }

    /// Resolve a Type 2 / Type 3 shading dictionary's colour ramp through
    /// the resolution pipeline, sampled across `/Domain`. The shading
    /// dict's `/ColorSpace` selects the colour space; `/Function` (a
    /// Type 2 exponential or a Type 3 stitching wrapper) carries the
    /// endpoint component arrays. Returns `None` when either endpoint
    /// can't be resolved (missing `/Function`, unsupported sub-function
    /// type, non-RGBA resolver output, etc.) — the caller falls back to
    /// the existing inline behaviour in that case.
    ///
    /// Splits the "what colour" decision (pipeline-resolved) from the
    /// "how to interpolate" decision (still owned by the gradient
    /// backend). The interpolation math is untouched — only the two
    /// fixed endpoint colours are routed through the pipeline.
    fn pipeline_resolve_shading_endpoints(
        &self,
        shading: &std::collections::HashMap<String, Object>,
        gs: &GraphicsState,
        doc: &PdfDocument,
        device_extent: Option<f32>,
    ) -> Option<Vec<(f32, (f32, f32, f32, f32))>> {
        // The shading dict's `/ColorSpace` can be a Name (DeviceRGB,
        // CS1, ...) or an inline Array ([/Separation ... funcRef]).
        // Resolve indirect references so the helper sees the final
        // shape.
        let cs_obj = shading.get("ColorSpace")?;
        let resolved_cs = doc.resolve_object(cs_obj).ok()?;

        // Per ISO 32000-1 §8.7.4.5.3, axial/radial shadings carry a
        // `/Domain` array on the shading dict (default `[0 1]`) that
        // names the parameter range mapped to the gradient axis.
        // Geometric `t=0` evaluates the function at `Domain[0]` and
        // `t=1` evaluates it at `Domain[1]` — the endpoints aren't
        // necessarily `f(0)` and `f(1)`.
        let (domain0, domain1) = shading
            .get("Domain")
            .and_then(|o| o.as_array())
            .and_then(|arr| {
                let d0 = arr.first()?;
                let d1 = arr.get(1)?;
                let parse = |o: &Object| -> Option<f32> {
                    match o {
                        Object::Real(v) => Some(*v as f32),
                        Object::Integer(v) => Some(*v as f32),
                        _ => None,
                    }
                };
                Some((parse(d0)?, parse(d1)?))
            })
            .unwrap_or((0.0, 1.0));

        // Evaluate the shading's `/Function` at the two ends of `/Domain`.
        //
        // Reading `/C0` and `/C1` off the dictionary only ever worked for a
        // type 2 (exponential) function. §7.10 allows three others, and a
        // **type 3 stitching function over type 0 sampled sub-functions** —
        // which is what a gradient exported by most authoring tools actually
        // is — has neither entry. That fell through to `None`, and
        // `render_axial_shading`'s black-to-white safety net then painted a
        // grey ramp where the file asks for a colour.
        //
        // Evaluating also honours the stitching `/Encode`, which the previous
        // "first sub-function's C0, last one's C1" shortcut could not: an
        // `/Encode [1 0 1 0]` reverses each sub-domain, so those two entries
        // are not the endpoints at all.
        let func_obj = shading.get("Function")?;
        let resolved_func = doc.resolve_object(func_obj).ok()?;

        // §8.7.4.5.3 defines the colour at parametric distance t by the
        // shading's function, not by two endpoint colours. A gradient is
        // only its endpoints when the function between them is monotonic,
        // and a sampled (type 0) function need not be: one axial shading
        // ramps white to near-black and back to white across 5120 samples,
        // so reading its two ends gives white at both and the gradient
        // paints the page a flat white — the whole ramp thrown away.
        //
        // Sample the ramp instead. `STOPS` points at 1/32 of the domain
        // resolve the shape of any ramp an authoring tool exports while
        // staying far below the cost of the per-pixel evaluation a fully
        // faithful renderer would do.
        //
        // Evaluate through `mesh_shading::eval_pdf_function`, which is the
        // evaluator that covers every shape §7.10 allows. The local
        // `evaluate_pdf_function_at` this path used refused three of them, each
        // for its own reason, and every refusal fell through to the
        // black-to-white safety net below:
        //
        //   * a `/Function` **array** — §7.10.1 allows n 1-out functions in
        //     place of one n-out function, and the local evaluator opened with
        //     `func.as_dict()?`;
        //   * **`/FunctionType 4`** — no arm, the match ended `_ => None`;
        //   * a **`/FunctionType 0` whose `/BitsPerSample` is not 8** — an
        //     explicit early return justified by a comment claiming "currently
        //     the only consumer is /BC", which was false, this path being one.
        //     §7.10.2 admits 1, 2, 4, 8, 12, 16, 24 and 32, so that rejected
        //     seven of the eight legal depths.
        //
        // Preparing the function once outside the loop also compiles a type 4
        // program once rather than at each stop.
        //
        // How many stops. The function decides what there is to resolve: a
        // stitching function (§7.10.4) gets four stops per sub-function, so a
        // ramp built from many pieces keeps each of them — 33 fixed stops
        // turned a 199-piece red-green-blue cycle into eight soft bands
        //a sampled function (§7.10.2) one per sample; the smooth
        // types (2 and 4) 64. The page decides what can be seen: no more
        // stops than twice the shading's device extent in pixels, which is
        // where the cost lives — every stop is a function evaluation, and a
        // PostScript-calculator page of a thousand thumbnail-sized shadings
        // took four times longer at 128 stops than at 33. The floor stays at
        // the 33 those pages were painted with; the cap bounds the gradient
        // shader's per-pixel stop search.
        let (pieces, stitched) = Self::function_feature_count(&resolved_func, doc);
        let wanted = if stitched {
            (4 * (pieces + 1)).clamp(33, 1024)
        } else if pieces > 0 {
            pieces.clamp(33, 256)
        } else {
            64
        };
        let visible = device_extent
            .map(|px| (2.0 * px).ceil().clamp(33.0, 1024.0) as usize)
            .unwrap_or(wanted);
        let stop_count = wanted.min(visible);
        let prepared = crate::rendering::mesh_shading::prepare_function(&resolved_func, doc);
        let colour_at = |x: f32| -> Option<(f32, f32, f32, f32)> {
            let comps = crate::rendering::mesh_shading::eval_pdf_function(
                &resolved_func,
                doc,
                &[x],
                &prepared,
            )?;
            self.pipeline_resolve_components(
                doc,
                &self.color_spaces,
                &resolved_cs,
                &comps,
                gs.fill_alpha,
            )
            .map(|c| with_transfer(gs, c))
        };

        // Where the function jumps. §7.10.4 gives a stitching function's
        // output a new subfunction at each `/Bounds` value, so the colour may
        // change abruptly there — and evenly spaced stops land on either side
        // of each jump at whatever distance the spacing happens to give,
        // blending the two colours over a whole stop interval and, when the
        // jumps fall unevenly between the stops, handing one colour part of
        // the other's share. Each jump gets two stops at its own position
        // instead, the colour just before it and the colour just after, which
        // the gradient shader draws as a hard edge (as MuPDF, pdfium and
        // poppler draw it).
        let span = domain1 - domain0;
        let (lo, hi) = (f64::from(domain0.min(domain1)), f64::from(domain0.max(domain1)));
        let mut breaks = if stitched && span != 0.0 && span.is_finite() {
            crate::rendering::mesh_shading::stitching_breakpoints(&resolved_func, doc, lo, hi)
        } else {
            Vec::new()
        };
        // More jumps than half-pixels along the axis cannot be drawn as
        // edges; the evenly spaced stops stand for them, as they always did.
        let break_cap = device_extent
            .map(|px| (2.0 * px).ceil().clamp(0.0, 1024.0) as usize)
            .unwrap_or(1024);
        if breaks.len() > break_cap {
            breaks.clear();
        }
        let t_of = |x: f64| ((x - f64::from(domain0)) / f64::from(span)) as f32;
        let mut break_ts: Vec<f32> = breaks.iter().map(|&x| t_of(x)).collect();
        break_ts.sort_by(f32::total_cmp);
        let on_a_break = |t: f32| {
            let i = break_ts.partition_point(|&b| b < t);
            [i.checked_sub(1), Some(i)]
                .into_iter()
                .flatten()
                .filter_map(|j| break_ts.get(j))
                .any(|&b| (b - t).abs() < 1e-6)
        };

        let mut stops: Vec<(f32, (f32, f32, f32, f32))> =
            Vec::with_capacity(stop_count + 2 * breaks.len());
        for i in 0..stop_count {
            let t = i as f32 / (stop_count - 1) as f32;
            if on_a_break(t) {
                continue; // the break's own pair of stops stands here
            }
            stops.push((t, colour_at(domain0 + span * t)?));
        }
        for (i, &x) in breaks.iter().enumerate() {
            let prev = if i == 0 { lo } else { breaks[i - 1] };
            let next = breaks.get(i + 1).copied().unwrap_or(hi);
            // Far enough from the jump to be on one side of it in f32, never
            // as far as the next jump.
            let reach = ((hi - lo) * 1e-5).max(x.abs() * 4.0 * f64::from(f32::EPSILON));
            let before = colour_at((x - reach.min((x - prev) / 2.0)) as f32)?;
            let after = colour_at((x + reach.min((next - x) / 2.0)) as f32)?;
            let t = t_of(x);
            // With a reversed `/Domain` the parameter falls as t rises.
            if span > 0.0 {
                stops.push((t, before));
                stops.push((t, after));
            } else {
                stops.push((t, after));
                stops.push((t, before));
            }
        }
        // Stable, so each break's pair keeps its order.
        stops.sort_by(|p, q| p.0.total_cmp(&q.0));
        Some(stops)
    }

    /// How many distinct features a one-input shading function can have
    /// across its domain, and whether it is a stitching function: the
    /// `/Functions` count of a type 3 function (§7.10.4, `true`), the first
    /// `/Size` of a type 0 sampled function (§7.10.2, `false`), the largest
    /// of those across an array of functions, and `(0, false)` for the
    /// smooth types (2 and 4).
    fn function_feature_count(func: &Object, doc: &PdfDocument) -> (usize, bool) {
        let Some(_nesting) = NestingGuard::enter("a shading function") else {
            return (0, false);
        };
        match func {
            Object::Array(items) => items
                .iter()
                .map(|f| match doc.resolve_object(f) {
                    Ok(resolved) => Self::function_feature_count(&resolved, doc),
                    Err(_) => (0, false),
                })
                .max()
                .unwrap_or((0, false)),
            _ => {
                let Some(dict) = func.as_dict() else {
                    return (0, false);
                };
                let entry = |key: &str| dict.get(key).and_then(|o| doc.resolve_object(o).ok());
                match dict.get("FunctionType").and_then(|o| o.as_integer()) {
                    Some(3) => (
                        entry("Functions")
                            .and_then(|f| f.as_array().map(|a| a.len()))
                            .unwrap_or(0),
                        true,
                    ),
                    Some(0) => (
                        entry("Size")
                            .and_then(|s| {
                                s.as_array()
                                    .and_then(|a| a.first())
                                    .and_then(|o| o.as_integer())
                            })
                            .map(|n| n.max(0) as usize)
                            .unwrap_or(0),
                        false,
                    ),
                    _ => (0, false),
                }
            },
        }
    }

    /// Render axial (linear) gradient shading (Type 2).
    ///
    /// `resolved_endpoints`, when `Some`, supplies pre-resolved RGBA
    /// values for the two gradient stops with `gs.fill_alpha` already
    /// folded in — the resolution-pipeline route produced by
    /// [`Self::pipeline_resolve_shading_endpoints`]. When `None`, the
    /// shading has no usable function and paints nothing rather than an
    /// invented ramp.
    fn render_axial_shading(
        &self,
        pixmap: &mut Pixmap,
        shading: &std::collections::HashMap<String, Object>,
        transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
        resolved_endpoints: Option<Vec<(f32, (f32, f32, f32, f32))>>,
    ) -> Result<()> {
        // Parse Coords [x0 y0 x1 y1]
        let coords = shading.get("Coords").and_then(|o| o.as_array());
        let coords = match coords {
            Some(c) if c.len() >= 4 => c,
            _ => return Ok(()),
        };
        let get_f = |i: usize| -> f32 {
            match &coords[i] {
                Object::Real(v) => *v as f32,
                Object::Integer(v) => *v as f32,
                _ => 0.0,
            }
        };
        let (x0, y0, x1, y1) = (get_f(0), get_f(1), get_f(2), get_f(3));

        // Parse Extend [bool bool]
        let extend = shading.get("Extend").and_then(|o| o.as_array());
        let (extend_start, extend_end) = if let Some(ext) = extend {
            let e0 = ext
                .get(0)
                .map(|o| matches!(o, Object::Boolean(true)))
                .unwrap_or(false);
            let e1 = ext
                .get(1)
                .map(|o| matches!(o, Object::Boolean(true)))
                .unwrap_or(false);
            (e0, e1)
        } else {
            (false, false)
        };

        // The gradient stops come from the pipeline's pre-resolved ramp.
        // Without a usable /Function (§8.7.4.5.3, Table 80) the shading
        // has no colour at any point, and nothing is painted.
        let Some(ramp) = shading_gradient_stops(resolved_endpoints) else {
            log::warn!("{}", shading_unpainted_reason("axial", shading));
            return Ok(());
        };

        // The axis end points stay in the shading's own space: §8.7.4.5.3
        // computes t' from (x, y) in that space, so the contours are
        // perpendicular to the axis there, and the matrix only maps that
        // field to the page. Mapping the end points first would make the
        // contours perpendicular in device space, which only agrees for a
        // rotation, a flip or a uniform scale.
        let p0 = tiny_skia::Point { x: x0, y: y0 };
        let p1 = tiny_skia::Point { x: x1, y: y1 };

        // Per ISO 32000-1 §8.7.4.5.3 the `/Extend` array names whether
        // the gradient paints past its geometric endpoints with the
        // adjacent stop colour. tiny-skia's `SpreadMode::Pad` is the
        // `[true true]` behaviour. For the other three combinations
        // the area past the unwanted side must not be painted at all,
        // so we build an extra clip path from the gradient slab and
        // intersect it with the inherited `clip_mask`.
        let spread = tiny_skia::SpreadMode::Pad;

        // Build an axis-perpendicular slab clip when at least one side
        // is `false`. The slab is the strip between the two
        // perpendicular lines through `p0` and `p1`; for asymmetric
        // `/Extend`, one side of the strip is the page boundary, the
        // other is the perpendicular.
        let slab_clip_mask = match build_axial_extend_clip(
            pixmap,
            transform,
            p0,
            p1,
            extend_start,
            extend_end,
            clip_mask,
        ) {
            AxialSlab::NotNeeded => None,
            AxialSlab::Clip(mask) => Some(mask),
            AxialSlab::Unbuildable => {
                log::warn!(
                    "axial shading not painted: /Extend ends its field but the slab \
                     cannot be built (non-invertible matrix or non-finite coordinates)"
                );
                return Ok(());
            },
        };
        let effective_clip = slab_clip_mask.as_ref().or(clip_mask);

        let gradient = tiny_skia::LinearGradient::new(
            tiny_skia::Point { x: p0.x, y: p0.y },
            tiny_skia::Point { x: p1.x, y: p1.y },
            ramp,
            spread,
            transform,
        );

        if let Some(shader) = gradient {
            let mut paint = tiny_skia::Paint::default();
            paint.shader = shader;
            paint.anti_alias = true;
            // §11.3.5: `sh` composites with the current blend mode.
            paint.blend_mode = crate::rendering::pdf_blend_mode_to_skia(&gs.blend_mode);

            // Fill entire pixmap with gradient (clipped by clip_mask)
            let rect =
                tiny_skia::Rect::from_xywh(0.0, 0.0, pixmap.width() as f32, pixmap.height() as f32)
                    .unwrap();
            let path = PathBuilder::from_rect(rect);
            pixmap.fill_path(
                &path,
                &paint,
                tiny_skia::FillRule::Winding,
                Transform::identity(),
                effective_clip,
            );
            log::debug!(
                "Rendered axial gradient from ({:.1},{:.1}) to ({:.1},{:.1}) in shading space",
                p0.x,
                p0.y,
                p1.x,
                p1.y
            );
        }

        Ok(())
    }

    /// Render radial gradient shading (Type 3).
    ///
    /// `resolved_endpoints`, when `Some`, supplies pre-resolved RGBA
    /// values for the two gradient stops with `gs.fill_alpha` already
    /// folded in — the resolution-pipeline route produced by
    /// [`Self::pipeline_resolve_shading_endpoints`]. When `None`, the
    /// shading has no usable function and paints nothing rather than an
    /// invented ramp.
    fn render_radial_shading(
        &self,
        pixmap: &mut Pixmap,
        shading: &std::collections::HashMap<String, Object>,
        transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
        resolved_endpoints: Option<Vec<(f32, (f32, f32, f32, f32))>>,
    ) -> Result<()> {
        // Parse Coords [x0 y0 r0 x1 y1 r1]
        let coords = shading.get("Coords").and_then(|o| o.as_array());
        let coords = match coords {
            Some(c) if c.len() >= 6 => c,
            _ => return Ok(()),
        };
        let get_f = |i: usize| -> f32 {
            match &coords[i] {
                Object::Real(v) => *v as f32,
                Object::Integer(v) => *v as f32,
                _ => 0.0,
            }
        };
        let (x0, y0, r0, x1, y1, r1) = (get_f(0), get_f(1), get_f(2), get_f(3), get_f(4), get_f(5));

        // Parse Extend [bool bool] — same shape as the axial case.
        let extend = shading.get("Extend").and_then(|o| o.as_array());
        let (extend_start, extend_end) = if let Some(ext) = extend {
            let e0 = ext
                .first()
                .map(|o| matches!(o, Object::Boolean(true)))
                .unwrap_or(false);
            let e1 = ext
                .get(1)
                .map(|o| matches!(o, Object::Boolean(true)))
                .unwrap_or(false);
            (e0, e1)
        } else {
            (false, false)
        };

        // As `render_axial_shading`: no usable /Function (Table 81), no paint.
        let Some(colours) = shading_ramp(resolved_endpoints) else {
            log::warn!("{}", shading_unpainted_reason("radial", shading));
            return Ok(());
        };

        // Per ISO 32000-1 §8.7.4.5.4 the `/Extend` array names whether the
        // shading paints past its start and end circles. tiny-skia's
        // two-point gradient with `SpreadMode::Pad` is the `[true true]`
        // case. With either side unextended a point is coloured by the
        // largest blend circle the shading paints through it, which the
        // gradient's own root choice cannot express, so those are shaded
        // here from the circles themselves.
        if !(extend_start && extend_end) {
            if let Some(blend) =
                RadialBlend::new([(x0, y0, r0), (x1, y1, r1)], extend_start, extend_end)
            {
                paint_radial_blend_circles(
                    pixmap,
                    &blend,
                    transform,
                    &colours,
                    crate::rendering::pdf_blend_mode_to_skia(&gs.blend_mode),
                    clip_mask,
                );
            }
            return Ok(());
        }
        let ramp = shading_stops(colours);

        // Per ISO 32000-1 §8.7.4.5.4, the radial gradient interpolates
        // between two circles `(x0, y0, r0)` (the inner / start circle,
        // mapped to the function value at the gradient's `Domain[0]`)
        // and `(x1, y1, r1)` (the outer / end circle, mapped to
        // `Domain[1]`). When `(x0, y0) == (x1, y1)` and `r0 == 0` the
        // result is a familiar centred radial; non-concentric inputs
        // produce off-centre / cone gradients that real PDFs use for
        // highlight, spotlight, and lens effects.
        let mut center0 = tiny_skia::Point { x: x0, y: y0 };
        let mut edge0 = tiny_skia::Point { x: x0 + r0, y: y0 };
        let mut center1 = tiny_skia::Point { x: x1, y: y1 };
        let mut edge1 = tiny_skia::Point { x: x1 + r1, y: y1 };
        transform.map_point(&mut center0);
        transform.map_point(&mut edge0);
        transform.map_point(&mut center1);
        transform.map_point(&mut edge1);
        let radius0 = ((edge0.x - center0.x).powi(2) + (edge0.y - center0.y).powi(2)).sqrt();
        let radius1 = ((edge1.x - center1.x).powi(2) + (edge1.y - center1.y).powi(2)).sqrt();

        // Build the gradient in the shading's own space and let the shader
        // carry the transform, rather than pre-mapping the circles to device
        // space.
        //
        // §8.7.4.5.4 defines a type 3 shading by two circles in shading space,
        // and Table 77 (`docs/spec/pdf.md`:12929) puts a type 2 pattern's
        // coordinates in *pattern* space, which the pattern `/Matrix` maps to
        // the page. A non-uniform matrix therefore turns those circles into
        // ellipses — nothing in the shading dictionary describes an ellipse,
        // so the matrix is the only place that shape can come from.
        //
        // Reducing each mapped radius to a scalar Euclidean distance threw
        // that away: a scalar radius can only describe a circle. On a
        // shading whose `/Matrix [440 0 0 -200 20 220]` gives semi-axes of
        // 220 and 100, points near the top and bottom edges sat
        // at about t = 0.45 where the ellipse puts them at t = 1.0. Its ramp
        // runs yellow → dark green → white, so the error read as too little
        // blue and too much green: `122.5, 189.0, 43.0` against MuPDF's
        // `138.4, 196.8, 102.1`.
        //
        // An isotropic matrix maps a circle to a circle, so every uniformly
        // scaled shading — which is nearly all of them — is unchanged.
        //
        // The unextended cases above are worked out in shading space too, so
        // an anisotropic matrix shades the same ellipses.
        let gradient = tiny_skia::RadialGradient::new(
            tiny_skia::Point { x: x0, y: y0 },
            r0, // start_radius, in the shading's own space
            tiny_skia::Point { x: x1, y: y1 },
            r1, // end_radius, in the shading's own space
            ramp,
            tiny_skia::SpreadMode::Pad,
            transform,
        );

        if let Some(shader) = gradient {
            let mut paint = tiny_skia::Paint::default();
            paint.shader = shader;
            paint.anti_alias = true;
            // §11.3.5: `sh` composites with the current blend mode.
            paint.blend_mode = crate::rendering::pdf_blend_mode_to_skia(&gs.blend_mode);
            let rect =
                tiny_skia::Rect::from_xywh(0.0, 0.0, pixmap.width() as f32, pixmap.height() as f32)
                    .unwrap();
            let path = PathBuilder::from_rect(rect);
            pixmap.fill_path(
                &path,
                &paint,
                tiny_skia::FillRule::Winding,
                Transform::identity(),
                clip_mask,
            );
            log::debug!(
                "Rendered radial gradient from ({:.1},{:.1}) r={:.1} to ({:.1},{:.1}) r={:.1}",
                center0.x,
                center0.y,
                radius0,
                center1.x,
                center1.y,
                radius1,
            );
        }

        Ok(())
    }

    /// Render an XObject (image or form).
    /// Resolve the `/Subtype` name of the named XObject in the active
    /// resources without rendering it. Returns `Some("Form")`,
    /// `Some("Image")`, etc., or `None` when the lookup fails or the
    /// XObject lacks a `/Subtype`. Used by the `Do` operator dispatcher
    /// to pick the correct post-Do colour-lane modulators per ISO
    /// 32000-1 §11.4.7. Both inherit the invoking graphics state: §8.10.1
    /// (pdf.md:15226) says a form's initial state "shall be inherited from
    /// the graphics state that is in effect at the time Do is invoked",
    /// with only the CTM, the /BBox clip and the q/Q bracket its own.
    /// The stream dictionary of XObject `name` in `resources`.
    fn xobject_dict(
        &self,
        name: &str,
        resources: &Object,
        doc: &PdfDocument,
    ) -> Option<std::collections::HashMap<String, Object>> {
        let res_dict = resources.as_dict()?;
        let xobj_entry = res_dict.get("XObject")?;
        let xobjects_obj = doc.resolve_shared(xobj_entry).ok()?;
        let xobjects = xobjects_obj.as_dict()?;
        let xobj_ref_obj = xobjects.get(name)?;
        match doc.resolve_object(xobj_ref_obj).ok()? {
            Object::Stream { dict, .. } => Some(dict),
            _ => None,
        }
    }

    /// Whether an `/OC` entry hides its content under the current
    /// configuration and the caller's excluded layers.
    fn oc_hides(&self, oc_entry: &Object, resources: &Object, doc: &PdfDocument) -> bool {
        let snapshot = self.excluded_layers_snapshot.clone();
        let empty = HashSet::new();
        let excluded: &HashSet<String> = snapshot.as_deref().unwrap_or(&empty);
        crate::optional_content::resolve_and_check_ocg_excluded(
            oc_entry,
            Some(resources),
            Some(doc),
            excluded,
        )
    }

    /// §8.9.5.4, Table 91: an image XObject whose /OC hides it, and which has
    /// /Alternates, is replaced by the first alternate that has an /OC making
    /// it visible; an alternate with no /OC is not shown. Table 91 puts that
    /// /OC in the alternate image dictionary (`<< /Image … /OC … >>`), and the
    /// alternate image XObject's own /OC is read when the dictionary has none,
    /// as files written that way exist. A shown image
    /// rendered for printing is replaced by its alternate marked
    /// /DefaultForPrinting. `None` when no alternate applies.
    fn visible_image_alternate(
        &self,
        xobj: &Object,
        resources: &Object,
        doc: &PdfDocument,
    ) -> Option<(Object, Option<ObjectRef>)> {
        let dict = xobj.as_dict()?;
        if dict.get("Subtype").and_then(Object::as_name) != Some("Image") {
            return None;
        }
        let alternates = doc.resolve_object(dict.get("Alternates")?).ok()?;
        let hidden = dict
            .get("OC")
            .is_some_and(|oc| self.oc_hides(oc, resources, doc));
        if !hidden {
            if self.options.intent != RenderIntent::Print {
                return None;
            }
            // The version marked to print, in place of a shown image.
            return alternates.as_array()?.iter().find_map(|alternate| {
                let alternate = doc.resolve_object(alternate).ok()?;
                let alternate = alternate.as_dict()?;
                if alternate
                    .get("DefaultForPrinting")
                    .and_then(Object::as_bool)
                    != Some(true)
                {
                    return None;
                }
                let image_entry = alternate.get("Image")?;
                let image = doc.resolve_object(image_entry).ok()?;
                Some((image, image_entry.as_reference()))
            });
        }
        for alternate in alternates.as_array()? {
            let Some(alternate) = doc.resolve_object(alternate).ok() else {
                continue;
            };
            let Some(image_entry) = alternate.as_dict().and_then(|a| a.get("Image")) else {
                continue;
            };
            let Ok(image) = doc.resolve_object(image_entry) else {
                continue;
            };
            let oc = alternate
                .as_dict()
                .and_then(|a| a.get("OC"))
                .or_else(|| image.as_dict().and_then(|d| d.get("OC")));
            let visible = oc.is_some_and(|oc| !self.oc_hides(oc, resources, doc));
            if visible {
                return Some((image, image_entry.as_reference()));
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn render_xobject(
        &mut self,
        pixmap: &mut Pixmap,
        name: &str,
        transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
        page_num: usize,
        clip_mask: Option<&tiny_skia::Mask>,
        base_transform: Transform,
    ) -> Result<()> {
        // Get XObject from resources
        if let Object::Dictionary(res_dict) = resources {
            // PDF spec uses "XObject" (singular)
            if let Some(xobj_entry) = res_dict.get("XObject") {
                // Looked up in place: a copy of the dictionary per `Do` made
                // a page of n XObjects cost n².
                let xobjects_obj = doc.resolve_shared(xobj_entry)?;
                if let Some(xobjects) = xobjects_obj.as_dict() {
                    if let Some(xobj_ref_obj) = xobjects.get(name) {
                        // Resolve reference if needed
                        let xobj = doc.resolve_object(xobj_ref_obj)?;
                        let xobj_ref = xobj_ref_obj.as_reference();
                        log::debug!("Resolved XObject '{}' type: {:?}", name, xobj);
                        // §8.9.5.4: an image its /OC hides shows its first
                        // alternate whose own /OC makes it visible.
                        let (xobj, xobj_ref) =
                            match self.visible_image_alternate(&xobj, resources, doc) {
                                Some((alternate, r)) => (alternate, r),
                                None => (xobj, xobj_ref),
                            };

                        if let Object::Stream { ref dict, .. } = xobj {
                            // ISO 32000-1 Table 96 (`pdf.md:15271`) for forms and
                            // `pdf.md:14533` for images, in the same words:
                            // "Before the form is processed, its visibility shall
                            // be determined based on this entry. If it is
                            // determined to be invisible, the entire form shall be
                            // skipped, as if there were no Do operator to invoke
                            // it."
                            //
                            // "As if there were no Do" is the operative phrase: the
                            // stream is never executed, so no graphics-state side
                            // effect inside it happens either. That is why the check
                            // sits here — before the subtype dispatch — rather than
                            // at paint time, and why one site covers both the form
                            // and the image arm. Splitting them would leave the
                            // crate answering the same question two ways.
                            //
                            // §7.3.10 lets any value be an indirect reference, and
                            // /OC usually is one because a group is shared between
                            // XObjects. The reference is passed as is: it is the
                            // group's identity, which the document's default
                            // configuration is matched by (§8.11.4.3), and the
                            // resolver loads it.
                            if let Some(oc_entry) = dict.get("OC") {
                                let snapshot = self.excluded_layers_snapshot.clone();
                                static EMPTY: std::sync::OnceLock<HashSet<String>> =
                                    std::sync::OnceLock::new();
                                let empty_ref: &HashSet<String> = EMPTY.get_or_init(HashSet::new);
                                let excluded: &HashSet<String> =
                                    snapshot.as_deref().unwrap_or(empty_ref);
                                if crate::optional_content::resolve_and_check_ocg_excluded(
                                    oc_entry,
                                    Some(resources),
                                    Some(doc),
                                    excluded,
                                ) {
                                    log::debug!(
                                        "XObject '{}' is in an off optional-content group; \
                                         skipping as if there were no Do",
                                        name
                                    );
                                    return Ok(());
                                }
                            }
                            if let Some(smask) = dict.get("SMask") {
                                log::debug!("Image has SMask: {:?}", smask);
                            }
                            if let Some(mask) = dict.get("Mask") {
                                log::debug!("Image has Mask: {:?}", mask);
                            }
                            if let Some(imask) = dict.get("ImageMask") {
                                log::debug!("Image is ImageMask: {:?}", imask);
                            }
                            // Check subtype
                            if let Some(subtype) = dict.get("Subtype").and_then(|o| o.as_name()) {
                                match subtype {
                                    "Image" => {
                                        // ImageMask XObjects (1-bit stencil painted with
                                        // the current fill colour) take their fill from
                                        // graphics state, not from the pixel data. Route
                                        // that fill through the resolution pipeline so a
                                        // Type 4 Separation fill paints the mask with the
                                        // function-evaluated tint rather than the legacy
                                        // `1 - tint` fallback.
                                        //
                                        // Standard images (`/ImageMask` absent or false)
                                        // carry their colour in the pixel data and do
                                        // not interact with the pipeline; they pass
                                        // straight through to `render_image`.
                                        let is_image_mask = dict
                                            .get("ImageMask")
                                            .map(|o| matches!(o, Object::Boolean(true)))
                                            .unwrap_or(false);
                                        if is_image_mask {
                                            let spliced = self.pipeline_resolve_paint_gs(
                                                doc,
                                                gs,
                                                PipelinePaintKind::ImageMask,
                                            );
                                            let render_gs: &GraphicsState =
                                                spliced.as_ref().unwrap_or(gs);
                                            if let Err(e) = self.render_image_mask(
                                                pixmap,
                                                &xobj,
                                                xobj_ref,
                                                transform,
                                                doc,
                                                page_num,
                                                clip_mask,
                                                render_gs,
                                                base_transform,
                                                resources,
                                            ) {
                                                report_skipped(format!("Skipping unrenderable ImageMask XObject '{}': {}",
                                                    name,
                                                    e));
                                            }
                                        } else {
                                            let smask = dict.get("SMask").cloned();
                                            // Table 89: an /SMask overrides the
                                            // graphics state's soft mask and the
                                            // image's /Mask.
                                            let (mask, own_gs) = if smask.is_some() {
                                                let mut g = gs.clone();
                                                g.smask = None;
                                                (None, Some(g))
                                            } else {
                                                (dict.get("Mask").cloned(), None)
                                            };
                                            let image_gs = own_gs.as_ref().unwrap_or(gs);
                                            if let Err(e) = self.render_image(
                                                pixmap, &xobj, xobj_ref, transform, doc, clip_mask,
                                                smask, mask, image_gs,
                                            ) {
                                                report_skipped(format!(
                                                    "Skipping unrenderable image XObject '{}': {}",
                                                    name, e
                                                ));
                                            }
                                        }
                                    },
                                    "Form" => {
                                        log::debug!("XObject '{}' is a Form", name);
                                        // Decoded stream data
                                        let stream_data = match xobj_ref {
                                            Some(r) => self.form_stream(doc, &xobj, r)?,
                                            None => Arc::new(xobj.decode_stream_data()?),
                                        };

                                        // Form XObjects can have their own Resources dictionary,
                                        // and §7.3.10 (pdf.md:2032) allows it to be written as a
                                        // reference: "Except were documented to the contrary any
                                        // object value may be a direct or an indirect reference".
                                        // It must therefore be resolved before use — `load_resources`
                                        // matches only `Object::Dictionary`, so handing it an
                                        // unresolved reference loaded nothing and returned `Ok`.
                                        // The form's fonts then went missing from the cache and its
                                        // text fell back to a system font matched on the resource
                                        // name, painting the raw content bytes as Latin-1.
                                        // Table 79 (pdf.md:15249) makes this the only place those
                                        // fonts can be found: an independent form XObject's
                                        // resources "shall not be promoted to the outer content
                                        // stream's resource dictionary".
                                        // In place, not copied for every `Do`.
                                        let resolved_form_resources = dict
                                            .get("Resources")
                                            .and_then(|r| doc.resolve_shared(r).ok());
                                        let form_resources =
                                            resolved_form_resources.as_deref().unwrap_or(resources);

                                        // Save current fonts and load form-specific fonts
                                        let old_fonts = self.fonts.clone();
                                        let old_cs = self.color_spaces.clone();
                                        self.load_resources(doc, form_resources)?;

                                        // §8.10.1 (pdf.md:15226): the form's
                                        // initial graphics state is inherited
                                        // from the state in effect at `Do`.
                                        let invoking = gs.clone();
                                        if let Err(e) = self.render_form_xobject(
                                            pixmap,
                                            &dict,
                                            &stream_data,
                                            xobj_ref,
                                            transform,
                                            doc,
                                            page_num,
                                            form_resources,
                                            clip_mask,
                                            Some(&invoking),
                                        ) {
                                            report_skipped(format!(
                                                "Skipping malformed Form XObject '{}': {}",
                                                name, e
                                            ));
                                        }

                                        // Restore caches
                                        self.fonts = old_fonts;
                                        self.color_spaces = old_cs;
                                    },
                                    _ => {},
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The size in device pixels that an image drawn under `transform` occupies.
    ///
    /// An image "shall be mapped to the unit square in user space (as are all
    /// images)" (`docs/spec/pdf.md`:23985), so its painted extent is the length of
    /// that square's two edge vectors under the CTM. One source sample per device
    /// pixel is the most the rasteriser can represent, which makes this the
    /// useful decode and resample target.
    ///
    /// The result is additionally capped by the surface: an image scaled far
    /// past the page cannot show more detail than the page can hold. The
    /// surface is the pixmap being painted, except inside a transparency group
    /// drawn into a pixmap bounded to its footprint, where it is the parent's
    /// size (`footprint_cap`): the cap bounds the work by what the page shows,
    /// and a group's box is not the page — measured against the box, an image
    /// with a soft mask finer than its samples was upsampled to a different
    /// grid inside a group than outside one, and four plotted curves moved by
    /// up to 93 levels along every edge. Returns `None` when the
    /// transform is degenerate or non-finite, meaning "no useful bound".
    fn device_footprint(&self, transform: Transform, pixmap: &Pixmap) -> Option<(u32, u32)> {
        let (cap_w, cap_h) = self
            .footprint_cap
            .unwrap_or((pixmap.width(), pixmap.height()));
        let edge_w = transform.sx.hypot(transform.ky).abs();
        let edge_h = transform.kx.hypot(transform.sy).abs();
        if !edge_w.is_finite() || !edge_h.is_finite() {
            return None;
        }

        let fit = |edge: f32, page: u32| -> u32 {
            let want = edge.ceil();
            if want < 1.0 {
                1
            } else {
                (want as u32).min(page.max(1))
            }
        };

        Some((fit(edge_w, cap_w), fit(edge_h, cap_h)))
    }

    /// Render an image XObject.
    /// The unit square, which §8.9.5.2 makes every image's extent in user
    /// space: "the image is mapped to the unit square in user space by
    /// temporarily altering the CTM". Under a paint's transform its corners
    /// are the image's device extent.
    fn unit_square_path() -> Option<tiny_skia::Path> {
        let mut pb = PathBuilder::new();
        pb.push_rect(tiny_skia::Rect::from_xywh(0.0, 0.0, 1.0, 1.0)?);
        pb.finish()
    }

    /// An image dictionary's `/Interpolate`, defaulting to **false**.
    ///
    /// Table 89 (`pdf.md:14512`) gives the entry the default value false, and
    /// §8.9.5.3 (`pdf.md:14726`) restates it normatively: interpolation "shall
    /// be disabled by default". The key was parsed on the *extraction* path
    /// (`extractors/images.rs`) and never reached the renderer, where the
    /// sampling mode was a constant — so there was no predicate to be wrong,
    /// the input was simply never read.
    ///
    /// Resolved through `doc.resolve_object`: §7.3.10 lets any value be an
    /// indirect reference, and an earlier defect was a `/Group`
    /// matched against an unresolved entry.
    pub(crate) fn image_interpolate(
        dict: &std::collections::HashMap<String, Object>,
        doc: &PdfDocument,
    ) -> bool {
        let Some(entry) = dict.get("Interpolate") else {
            return false;
        };
        let resolved = match doc.resolve_object(entry) {
            Ok(o) => o,
            Err(_) => return false,
        };
        matches!(resolved, Object::Boolean(true))
    }

    /// Whether a path paint under `transform` can reach no pixel of
    /// `pixmap`, so that building its paint, resolving its colour and
    /// handing it to the rasteriser would all be work towards nothing.
    ///
    /// A fill's ink stops at the path; a stroke's reaches past it by
    /// [`super::stroke_device_reach_bound`], read from `stroked`'s line width
    /// and miter limit. The test is against the whole pixmap rather than the
    /// active clip, which can only shrink what a paint touches.
    ///
    /// The path arms call this after `apply_pending_clip`, so a path that
    /// paints nothing still installs the clip a preceding `W` asked for, and
    /// they skip the whole paint including the soft-mask, overprint and
    /// sidecar passes around it. Each of those is a function of (dest,
    /// snapshot, coverage) that leaves a pixel alone when the paint left it
    /// alone — the modulation skips `dest == snapshot`, the overprint and
    /// sidecar mirrors skip zero coverage or an unchanged pixel — and a paint
    /// that reaches no pixel leaves every one alone, so skipping them is
    /// exactly what running them would have done.
    fn path_paint_misses_canvas(
        path: &tiny_skia::Path,
        transform: Transform,
        stroked: Option<&GraphicsState>,
        pixmap: &Pixmap,
    ) -> bool {
        let reach = stroked.map_or(0.0, |gs| {
            super::stroke_device_reach_bound(gs.line_width, gs.miter_limit, transform)
        });
        let misses = super::device_bounds_miss_pixmap_by(
            path,
            transform,
            reach,
            pixmap.width(),
            pixmap.height(),
        );
        if misses {
            #[cfg(test)]
            PATHS_REJECTED_OFF_CANVAS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            log::debug!("skipping path paint whose device bounds miss the canvas");
        }
        misses
    }

    fn render_image(
        &mut self,
        pixmap: &mut Pixmap,
        xobject: &Object,
        obj_ref: Option<ObjectRef>,
        transform: Transform,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
        smask_obj: Option<Object>,
        mask_obj: Option<Object>,
        gs: &GraphicsState,
    ) -> Result<()> {
        use crate::extractors::images::extract_image_from_xobject_at;

        // An image that cannot reach the canvas is decoded, resampled
        // and blitted to nothing.
        //
        // §8.9.5.2 maps every image to the unit square in user space "by
        // temporarily altering the CTM", so the image's device extent is that
        // square's under `transform` — known before a single sample is read.
        // On a 2384x4533 pt drawing rendered to a 256x256 crop, 87.9% of the
        // image `Do`s cannot reach it, and the decode is the expensive part.
        //
        // **The reject is here, at the paint, and not at the `Do` arm above.**
        // The caller takes soft-mask, overprint and CMYK-sidecar snapshots
        // around this call; skipping the arm outright would skip those too,
        // and reasoning about whether each is a no-op outside the paint's own
        // region is a separate argument for each. Returning from inside leaves
        // every one of them running against a region this paint would not have
        // touched, which is the same thing they do for any paint that happens
        // to be fully masked.
        //
        // Graphics state is untouched either way: `render_image` mutates none.
        if let Some(unit) = Self::unit_square_path() {
            if super::device_bounds_miss_pixmap(&unit, transform, pixmap.width(), pixmap.height()) {
                #[cfg(test)]
                IMAGES_REJECTED_OFF_CANVAS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                log::debug!("skipping image whose unit square misses the canvas");
                return Ok(());
            }
        }

        // Use robust image extractor to handle various formats and color spaces
        let color_space_map = self.color_spaces.clone();
        // Tell the extractor how large this image will actually be painted, so
        // a format that can decode progressively (JPEG 2000) stops at the
        // resolution level that covers it instead of decoding samples that the
        // resampler below would immediately discard.
        let target = self.device_footprint(transform, pixmap);
        // Table 146: an /SMask with /Matte says the image's colours were
        // pre-blended with the matte colour, given in the image's own colour
        // space. The mask is read first so the extractor can undo the blend on
        // the samples before they leave that space.
        let resolved_smask = smask_obj
            .as_ref()
            .and_then(|smask_ref| doc.resolve_object(smask_ref).ok());
        let matte = resolved_smask
            .as_ref()
            .and_then(|s| s.as_dict())
            .and_then(|d| d.get("Matte"))
            .and_then(|m| matte_values(m, doc));
        // An image drawn again at the size it was drawn before, under the
        // same colour spaces and rendering intent, decodes to the same
        // samples: it is decoded once a page. An image whose soft mask
        // carries a /Matte is decoded against that mask each time.
        let intent = image_rendering_intent(xobject, &gs.rendering_intent);
        let mut smask_gray: Option<image::GrayImage> = None;
        let mut matte_undone_in_rgb = false;
        let decoded: Arc<DecodedImage> = if matte.is_some() {
            crate::work::add(crate::work::Work::ImageDecodes, 1);
            Arc::new({
                if matte.is_some() {
                    if let Some(resolved) = &resolved_smask {
                        smask_gray = extract_image_from_xobject_at(
                            Some(doc),
                            resolved,
                            smask_obj.as_ref().and_then(|o| o.as_reference()),
                            Some(&color_space_map),
                            // As for /Mask below: an /SMask shares the base image's
                            // unit square, so it shares its footprint.
                            target,
                        )
                        .and_then(|m| m.to_dynamic_image())
                        .ok()
                        .map(|m| m.to_luma8());
                    }
                }
                let mut matte_undone = false;
                let mut pdf_image = match (&matte, &smask_gray) {
                    (Some(matte), Some(mask)) => {
                        let mut unblend = crate::extractors::images::MatteUnblend {
                            mask: mask.as_raw(),
                            mask_size: mask.dimensions(),
                            matte,
                            applied: false,
                        };
                        let img = crate::extractors::images::extract_image_unblending_matte(
                            Some(doc),
                            xobject,
                            obj_ref,
                            Some(&color_space_map),
                            target,
                            &mut unblend,
                        )?;
                        matte_undone = unblend.applied;
                        img
                    },
                    _ => extract_image_from_xobject_at(
                        Some(doc),
                        xobject,
                        obj_ref,
                        Some(&color_space_map),
                        target,
                    )?,
                };
                // Whether a /Matte the extractor could not undo on the stored samples
                // may be undone on the RGB pixels instead: only when the image is in
                // DeviceGray or DeviceRGB, whose conversion to RGB is the identity on
                // each component, so the un-blend commutes with it.
                matte_undone_in_rgb = !matte_undone
                    && matches!(
                        (pdf_image.color_space(), matte.as_ref().map(Vec::len)),
                        (crate::extractors::images::ColorSpace::DeviceGray, Some(1))
                            | (crate::extractors::images::ColorSpace::DeviceRGB, Some(3))
                    );
                if matte.is_some() && !matte_undone && !matte_undone_in_rgb {
                    report_skipped(
                        "an image's soft mask /Matte could not be undone in the image's colour \
                         space (ISO 32000-1:2008 Table 146); its colours keep the matte \
                         pre-blend"
                            .to_string(),
                    );
                }
                pdf_image.set_rendering_intent(intent);
                let dynamic = pdf_image.to_dynamic_image()?;
                DecodedImage {
                    pdf: pdf_image,
                    dynamic,
                }
            })
        } else {
            let key = obj_ref.map(|r| (r, target));
            let kept = key.and_then(|k| {
                self.images_seen.get(&k).and_then(|all| {
                    all.iter()
                        .find(|d| d.intent == intent && d.color_spaces == color_space_map)
                        .map(|d| Arc::clone(&d.image))
                })
            });
            match kept {
                Some(decoded) => decoded,
                None => {
                    crate::work::add(crate::work::Work::ImageDecodes, 1);
                    let mut pdf = extract_image_from_xobject_at(
                        Some(doc),
                        xobject,
                        obj_ref,
                        Some(&color_space_map),
                        target,
                    )?;
                    pdf.set_rendering_intent(intent);
                    let dynamic = pdf.to_dynamic_image()?;
                    let decoded = Arc::new(DecodedImage { pdf, dynamic });
                    if let Some(k) = key {
                        // The samples twice over: as decoded and as converted.
                        let bytes = decoded.dynamic.as_bytes().len().saturating_mul(2);
                        if self.image_bytes_held.saturating_add(bytes) <= MAX_CACHED_IMAGE_BYTES {
                            self.image_bytes_held += bytes;
                            self.images_seen.entry(k).or_default().push(KeptImage {
                                intent,
                                color_spaces: color_space_map.clone(),
                                image: Arc::clone(&decoded),
                            });
                        }
                    }
                    decoded
                },
            }
        };
        let pdf_image = &decoded.pdf;
        let dynamic_image = &decoded.dynamic;
        // An opaque 8-bit gray or RGB image that nothing changes before it is
        // scaled (no /Mask, /SMask, transfer function or JPX opacity) and that
        // is drawn smaller than it is stored, is scaled in its own layout and
        // only then expanded to RGBA. The bilinear convolution weighs each
        // channel alone with the same weights, and its alpha would be a
        // constant 255 (which premultiplying leaves as it is), so the pixels
        // are those of expanding first; a unit test holds the two equal. The
        // device spaces convert to RGB per component (§8.6.4.2, §8.6.4.3).
        let pre_scaled = if mask_obj.is_none()
            && smask_obj.is_none()
            && gs.transfer.is_none()
            && pdf_image.jpx_alpha().is_none()
        {
            let (w, h) = (dynamic_image.width(), dynamic_image.height());
            downscaled_size(transform, w, h).and_then(|(dst_w, dst_h, fast)| {
                resize_opaque_to_rgba(dynamic_image, dst_w, dst_h)
                    .map(|px| (dst_w, dst_h, px, fast))
            })
        } else {
            None
        };
        let mut rgba_image = match pre_scaled {
            // Nothing below reads the full-size raster on this path.
            Some((dst_w, dst_h, ..)) => {
                crate::work::add(
                    crate::work::Work::RgbaSamplesExpanded,
                    dst_w as usize * dst_h as usize,
                );
                image::RgbaImage::new(0, 0)
            },
            None => {
                crate::work::add(
                    crate::work::Work::RgbaSamplesExpanded,
                    dynamic_image.width() as usize * dynamic_image.height() as usize,
                );
                expand_to_rgba(dynamic_image)
            },
        };
        // §10.4: the transfer function maps each output component.
        if let Some(t) = gs.transfer.as_deref() {
            for px in rgba_image.pixels_mut() {
                let [r, g, b] = t.map_bytes([px[0], px[1], px[2]]);
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
        }

        // Handle /Mask (stencil mask image) — PDF spec section 8.9.6.2
        // The mask is a separate image whose samples define opacity (1=opaque, 0=transparent)
        if let Some(mask_ref) = mask_obj {
            if let Some(ref_obj) = mask_ref.as_reference() {
                // Table 89 (`docs/spec/pdf.md`:14510) types the entry as
                // "an image XObject defining an image mask", and §8.9.6.2
                // makes `/ImageMask true` part of what that is. A 1-bit
                // grey image in the slot is malformed, and the readers
                // this crate measures against split on it: pdf.js drops
                // the entry ("Ignoring /Mask in image without
                // /ImageMask"), poppler reads it as a soft mask. So do
                // the files — one producer writes the stencil polarity
                // (a 0 where the picture shows, and reading it
                // as grey blanked the page), another the grey polarity
                // (a court seal whose mask is white inside the circle,
                // and reading it as a stencil blanked *that* page). Not
                // applying the entry paints both, as pdf.js does.
                let mask_stream = match doc.load_object(ref_obj) {
                    Ok(stream) if is_image_mask_stream(&stream) => Some(stream),
                    Ok(_) => {
                        log::warn!(
                            "Ignoring image /Mask {ref_obj:?}: the stream is not an image \
                             mask (no /ImageMask true), so §8.9.6.3 does not apply to it"
                        );
                        None
                    },
                    Err(_) => None,
                };
                if let Some(mask_stream) = mask_stream {
                    // Try to decode the mask as an image
                    match extract_image_from_xobject_at(
                        Some(doc),
                        &mask_stream,
                        Some(ref_obj),
                        Some(&color_space_map),
                        // A /Mask is mapped to the same unit square as the
                        // image it masks (pdf.md:23985), so it is painted at
                        // the same footprint and needs no more detail.
                        target,
                    ) {
                        Ok(mask_image) => {
                            if let Ok(mask_dyn) = mask_image.to_dynamic_image() {
                                let mask_gray = mask_dyn.to_luma8();
                                let mw = mask_gray.width();
                                let mh = mask_gray.height();
                                let iw = rgba_image.width();
                                let ih = rgba_image.height();
                                if fold_mask_into_alpha(&mut rgba_image, &mask_gray, target) {
                                    log::debug!(
                                        "Applied image Mask ({}x{}) to image ({}x{})",
                                        mw,
                                        mh,
                                        iw,
                                        ih
                                    );
                                } else {
                                    // No mask sample to test: leave the base
                                    // image fully opaque rather than guessing.
                                    log::warn!(
                                        "Ignoring image Mask: it is {mw}x{mh} and carries \
                                         no sample to test"
                                    );
                                }
                            }
                        },
                        Err(_) => {
                            // Fallback: decode stencil mask (ImageMask=true) directly from stream
                            if let Object::Stream { ref dict, .. } = mask_stream {
                                let mask_dict = dict;
                                let is_image_mask = mask_dict
                                    .get("ImageMask")
                                    .map(|o| matches!(o, Object::Boolean(true)))
                                    .unwrap_or(false);
                                if is_image_mask {
                                    // `as u32` turns a negative /Width into a
                                    // near-u32::MAX stride that passes the
                                    // check below.
                                    let mw = mask_dict
                                        .get("Width")
                                        .and_then(|o| o.as_integer())
                                        .and_then(|v| u32::try_from(v).ok())
                                        .unwrap_or(0);
                                    let mh = mask_dict
                                        .get("Height")
                                        .and_then(|o| o.as_integer())
                                        .and_then(|v| u32::try_from(v).ok())
                                        .unwrap_or(0);
                                    if mw > 0 && mh > 0 {
                                        if let Ok(raw_mask_data) =
                                            doc.decode_stream_with_encryption(&mask_stream, ref_obj)
                                        {
                                            // CCITT data may be pass-through (not decompressed).
                                            // Check if we need to decompress Group 4 CCITT.
                                            let expected_bytes =
                                                ((mw as usize + 7) / 8) * mh as usize;
                                            // The filter name is authoritative about whether the
                                            // bytes are still compressed; the size heuristic below
                                            // is only a guess, and on a small stencil the
                                            // compressed form can be the larger of the two.
                                            let filter_is_jbig2 = mask_dict
                                                .get("Filter")
                                                .map(|f| match f {
                                                    Object::Name(n) => n == "JBIG2Decode",
                                                    Object::Array(a) => a.iter().any(|o| {
                                                        o.as_name() == Some("JBIG2Decode")
                                                    }),
                                                    _ => false,
                                                })
                                                .unwrap_or(false);
                                            let mask_data = if filter_is_jbig2 {
                                                // The stream decoder passes JBIG2 through
                                                // untouched, so without this the compressed
                                                // bitstream reached the stencil loop and almost
                                                // every sample fell past the end of the buffer —
                                                // the mask was ignored and a scanned page
                                                // rendered as the raw grey scan with nothing
                                                // knocked out.
                                                match crate::extractors::images::decode_jbig2_stencil(
                                                    &mask_stream,
                                                    Some(ref_obj),
                                                    mask_dict,
                                                    Some(doc),
                                                    mw,
                                                    mh,
                                                ) {
                                                    Ok(packed) => {
                                                        log::debug!(
                                                            "JBIG2 stencil mask decoded: {} → {} bytes",
                                                            raw_mask_data.len(),
                                                            packed.len()
                                                        );
                                                        packed
                                                    },
                                                    Err(e) => {
                                                        log::debug!("JBIG2 mask decode failed: {e}; leaving the base image visible");
                                                        raw_mask_data
                                                    },
                                                }
                                            } else if raw_mask_data.len() < expected_bytes / 2 {
                                                // Data is still compressed — try Group 4 CCITT decompression
                                                let k = crate::object::decode_parms_for_filter(
                                                    mask_dict,
                                                    &["CCITTFaxDecode", "CCF"],
                                                )
                                                .and_then(|d| d.get("K"))
                                                .and_then(|o| o.as_integer())
                                                .unwrap_or(0);
                                                if k == -1 {
                                                    #[allow(deprecated)]
                                                    let ccitt_result = crate::extractors::ccitt_bilevel::decompress_ccitt_group4(&raw_mask_data, mw, mh);
                                                    match ccitt_result {
                                                        Ok(mut decompressed) => {
                                                            log::debug!("CCITT Group4 decompressed mask: {} → {} bytes", raw_mask_data.len(), decompressed.len());
                                                            // The CCITT decoder emits 1 for an
                                                            // inked pixel. That is the complement
                                                            // of the sample value the stencil rule
                                                            // below is written against: Table 11
                                                            // makes `BlackIs1` false the normal
                                                            // PDF convention, in which 0 is black,
                                                            // and §8.9.6.2 gives sample 0 the
                                                            // meaning "mark the page". Normalise
                                                            // here so one polarity rule serves
                                                            // both this branch and a mask whose
                                                            // filter the stream decoder already
                                                            // applied.
                                                            for b in &mut decompressed {
                                                                *b = !*b;
                                                            }
                                                            decompressed
                                                        },
                                                        Err(e) => {
                                                            log::debug!("CCITT decompression failed: {}, using raw data", e);
                                                            raw_mask_data
                                                        },
                                                    }
                                                } else {
                                                    raw_mask_data
                                                }
                                            } else {
                                                raw_mask_data
                                            };
                                            // ISO 32000-1:2008 §8.9.6.2
                                            // (`docs/spec/pdf.md:14903`), verbatim:
                                            //
                                            //   "…(the default for an image mask), a
                                            //   sample value of 0 shall mark the page
                                            //   with the current colour, and a 1 shall
                                            //   leave the previous contents unchanged.
                                            //   If the Decode array is [ 1 0 ], these
                                            //   meanings shall be reversed."
                                            //
                                            // For an explicit /Mask "mark the page" means
                                            // the base image shows through, so under the
                                            // default /Decode [0 1] a sample of **0 is
                                            // opaque** and 1 masks out.
                                            //
                                            // This painted the complement: it took bit 1
                                            // as opaque, under a comment citing the very
                                            // clause that refutes it — which is why a
                                            // reader checking the citation against the
                                            // code saw two things agree and both be
                                            // wrong.
                                            //
                                            // /Decode is read here rather than fixed
                                            // separately because the two compose: a
                                            // /Decode [1 0] mask rendered correctly
                                            // *by accident*, two errors cancelling, so
                                            // correcting the polarity alone would have
                                            // broken those files.
                                            let decode_reverses = mask_dict
                                                .get("Decode")
                                                .and_then(|o| o.as_array())
                                                .map(|a| {
                                                    a.first()
                                                        .map(|o| {
                                                            o.as_real()
                                                                .or_else(|| {
                                                                    o.as_integer().map(|i| i as f64)
                                                                })
                                                                .unwrap_or(0.0)
                                                                >= 0.5
                                                        })
                                                        .unwrap_or(false)
                                                })
                                                .unwrap_or(false);
                                            // Unpack the stencil into a mask image and hand it
                                            // to the one function that knows how to apply one.
                                            //
                                            // This loop used to walk the BASE image's pixels and
                                            // point-sample the stencil, which is the bug
                                            // `fold_mask_into_alpha` was given the defect's
                                            // finer-grid composite to fix — and this path never
                                            // got it. A 32x32 stencil of alternating columns
                                            // applied to an 8x8 base sampled every fourth column,
                                            // locking onto one phase and marking everywhere:
                                            // measured 0.0 (solid) where MuPDF and pdfium both
                                            // give 127.5 (half). §8.9.6.3 says the two "need not
                                            // have the same resolution … their boundaries on the
                                            // page will coincide", so the stencil's detail is
                                            // real and belongs in the output.
                                            let row_bytes = (mw as usize + 7) / 8;
                                            let mut mask_gray = image::GrayImage::new(mw, mh);
                                            for my in 0..mh {
                                                for mx in 0..mw {
                                                    let byte_idx =
                                                        my as usize * row_bytes + mx as usize / 8;
                                                    let bit_idx = 7 - (mx % 8);
                                                    let mask_val = if byte_idx < mask_data.len() {
                                                        let bit =
                                                            (mask_data[byte_idx] >> bit_idx) & 1;
                                                        let opaque = if decode_reverses {
                                                            bit == 1
                                                        } else {
                                                            bit == 0
                                                        };
                                                        if opaque {
                                                            255u8
                                                        } else {
                                                            0u8
                                                        }
                                                    } else {
                                                        // Past the end of the stream there is no
                                                        // sample to test, so the mask cannot be
                                                        // honoured here. Leave the base image
                                                        // visible — the same result an absent
                                                        // /Mask gives. Resolving the other way
                                                        // looks conservative and is not: alpha 0
                                                        // *hides* the base image, so an
                                                        // undecodable mask would erase the very
                                                        // content it was only meant to refine.
                                                        //
                                                        // This is load-bearing for JBIG2 masks,
                                                        // which reach here still compressed (the
                                                        // decode happens on the other branch),
                                                        // so almost every pixel is past the end:
                                                        // a scanned book renders as blank pages.
                                                        255u8
                                                    };
                                                    mask_gray.put_pixel(
                                                        mx,
                                                        my,
                                                        image::Luma([mask_val]),
                                                    );
                                                }
                                            }
                                            let (iw, ih) =
                                                (rgba_image.width(), rgba_image.height());
                                            if fold_mask_into_alpha(
                                                &mut rgba_image,
                                                &mask_gray,
                                                target,
                                            ) {
                                                log::debug!("Applied stencil ImageMask ({}x{}) to image ({}x{})", mw, mh, iw, ih);
                                            } else {
                                                // Same reading as the primary
                                                // branch: a mask with no sample
                                                // to test leaves the base image
                                                // visible rather than erasing
                                                // it.
                                                log::warn!(
                                                    "Ignoring stencil ImageMask: it is {mw}x{mh} \
                                                     and carries no sample to test"
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    }
                }
            } else if let Object::Array(mask_array) = &mask_ref {
                // Colour-key masking (ISO 32000-1 §8.9.6.4): the /Mask is an
                // array of 2 × ncomp integers [min1 max1 min2 max2 ...] in the
                // image's pre-Decode colour-component space. A source pixel whose
                // raw component samples all fall within their [min,max] range is
                // made fully transparent.
                let ncomp = pdf_image.color_space().components();
                let parsed = parse_color_key_mask(mask_array, ncomp);
                // The key is a range test on the image's raw samples, so it
                // is run on the stream's samples themselves — an Indexed
                // image's indices, 16-bit values, a JPEG's decoded samples —
                // whatever the stored buffer has since become.
                let from_stream = parsed.as_ref().and_then(|ranges| {
                    color_key_mask_from_stream(xobject, obj_ref, doc, ranges)
                        .filter(|(_, w, h)| (*w, *h) == (rgba_image.width(), rgba_image.height()))
                });
                if let Some((masked, w, _)) = &from_stream {
                    let w = *w;
                    for (i, _) in masked.iter().enumerate().filter(|(_, m)| **m) {
                        let (x, y) = (i as u32 % w, i as u32 / w);
                        rgba_image.get_pixel_mut(x, y)[3] = 0;
                    }
                }
                match parsed.filter(|_| from_stream.is_none()) {
                    Some(ranges) if pdf_image.samples_are_raw() => {
                        apply_color_key_mask(&pdf_image, &ranges, &mut rgba_image);
                    },
                    Some(ranges) => {
                        // The extractor moved the stored samples out of the
                        // raw space — a non-default /Decode folded in, or a
                        // sub-byte sample rescaled to a byte — so the ranges
                        // no longer address them. Skipping the mask painted
                        // over what the file made transparent, and
                        // testing the raw ranges against decoded samples
                        // would hide the wrong pixels. The fold is monotone
                        // per component, so the ranges are carried through
                        // the same table that produced the samples and the
                        // mask is applied in the stored space, exactly. An
                        // Indexed image's stored samples are palette colours,
                        // not indices, and stay the one case that is skipped.
                        let dict = xobject.as_dict();
                        let carried = dict.and_then(|d| {
                            color_key_ranges_in_stored_space(
                                &ranges,
                                pdf_image.color_space(),
                                d.get("BitsPerComponent").and_then(|o| o.as_integer()),
                                d.get("Decode"),
                            )
                        });
                        match carried {
                            Some(stored_ranges) => {
                                apply_color_key_mask(&pdf_image, &stored_ranges, &mut rgba_image);
                            },
                            None => log::warn!(
                                "Skipping colour-key /Mask: the stored samples are no longer in \
                                 the raw sample space the mask ranges are expressed in, and the \
                                 ranges cannot be carried into it"
                            ),
                        }
                    },
                    None => {
                        log::debug!("Ignoring malformed color-key /Mask array (ncomp={})", ncomp);
                    },
                }
            }
        }

        // Table 89 /SMaskInData 1 or 2: a JPX image's own opacity channel
        // is its soft mask when no /SMask is given; with 2 the colours were
        // premultiplied by it, so they are un-premultiplied over black first.
        if smask_obj.is_none() {
            if let Some(alpha) = pdf_image.jpx_alpha() {
                let (w, h) = rgba_image.dimensions();
                match image::GrayImage::from_raw(w, h, alpha.to_vec()) {
                    Some(mask) => {
                        let premultiplied = xobject
                            .as_dict()
                            .and_then(|d| d.get("SMaskInData"))
                            .and_then(|o| o.as_integer())
                            == Some(2);
                        if premultiplied {
                            unpremultiply_matte(&mut rgba_image, &mask, (0.0, 0.0, 0.0));
                        }
                        for (px, a) in rgba_image.pixels_mut().zip(mask.pixels()) {
                            px[3] = ((u16::from(px[3]) * u16::from(a[0])) / 255) as u8;
                        }
                    },
                    None => log::warn!(
                        "JPX opacity channel not applied: {} bytes for a {w}x{h} image",
                        alpha.len()
                    ),
                }
            }
        }

        // Handle SMask if present
        if let Some(smask_ref) = &smask_obj {
            if let Some(resolved_smask) = &resolved_smask {
                let smask_gray = match smask_gray.take() {
                    Some(gray) => Some(gray),
                    None => extract_image_from_xobject_at(
                        Some(doc),
                        resolved_smask,
                        smask_ref.as_reference(),
                        Some(&color_space_map),
                        // As for /Mask above: an /SMask shares the base
                        // image's unit square, so it shares its footprint.
                        target,
                    )
                    .and_then(|m| m.to_dynamic_image())
                    .ok()
                    .map(|m| m.to_luma8()),
                };
                if let Some(smask_gray) = smask_gray {
                    // Table 146: with /Matte the image's colours were
                    // premultiplied by the mask over the matte colour. The
                    // extractor undid that on the samples when it could;
                    // otherwise, for a Gray or RGB image, it is undone here.
                    if matte_undone_in_rgb {
                        if let Some(matte) = matte.as_deref().and_then(matte_rgb) {
                            unpremultiply_matte(&mut rgba_image, &smask_gray, matte);
                        }
                    }
                    if !fold_mask_into_alpha(&mut rgba_image, &smask_gray, target) {
                        log::warn!(
                            "Ignoring image SMask: it is {}x{} and carries no sample \
                             to test",
                            smask_gray.width(),
                            smask_gray.height()
                        );
                    }
                }
            }
        }

        let (src_w, src_h) = if pre_scaled.is_some() {
            (dynamic_image.width(), dynamic_image.height())
        } else {
            (rgba_image.width(), rgba_image.height())
        };

        let image_transform = image_unit_square_transform(transform, src_w, src_h);
        let interpolate = xobject
            .as_dict()
            .map(|d| Self::image_interpolate(d, doc))
            .unwrap_or(false);
        let mut paint = pixmap_paint_for_image_blit(
            image_transform,
            gs.fill_alpha,
            &gs.blend_mode,
            interpolate,
        );

        // Fast path: SIMD pre-resize when the transform is a pure scale+translate and
        // the image is being downscaled.  fast_image_resize (AVX2/SSE4.1/NEON) resizes
        // to exact output dimensions; we then blit the already-correct pixels at the
        // right position with a translate-only transform and Nearest quality (no second
        // resampling pass).  For rotated/sheared transforms or upscaling, fall through
        // to the tiny-skia bilinear/bicubic path (already selected by the helper above).
        // Not gated on /Interpolate. `resize_rgba` is a Bilinear convolution,
        // but it runs only on a downscale, and §8.9.5.3 (`pdf.md:14716`) scopes
        // /Interpolate to the case where "the resolution of a source image is
        // significantly lower than that of the output device". Gating this on
        // the flag made a bilevel CCITT scan point-sampled and unreadable —
        // caught by `tests/test_scanned_page_multiply_overlay.rs`.
        let use_fast = upright_downscale(image_transform);

        // `tiny_skia::Pixmap` stores **premultiplied** RGBA and
        // `Pixmap::from_vec` takes the bytes verbatim, while the `image` crate
        // produces **straight** alpha. Handing straight bytes over means a
        // fully transparent pixel keeps its full colour, and the compositor
        // then *adds* that colour where nothing should paint: a masked-out
        // region came out as the base colour blended over the backdrop instead
        // of the backdrop alone.
        //
        // Premultiplying here also puts the conversion *before* the resample,
        // which is the correct order — resampling straight alpha bleeds colour
        // across an alpha edge from pixels that contribute none.
        let (blit_w, blit_h, blit_data, blit_transform) = if let Some(pre) = pre_scaled {
            let (dst_w, dst_h, pixels, fast) = pre;
            if fast {
                // As the upright branch below: the samples are at the exact
                // output size, so the blit is 1:1.
                paint.quality = tiny_skia::FilterQuality::Nearest;
                let t = Transform::from_translate(image_transform.tx, image_transform.ty);
                (dst_w, dst_h, pixels, t)
            } else {
                #[cfg(test)]
                BLIT_SOURCE_PIXELS.with(|n| n.set(n.get() + u64::from(dst_w) * u64::from(dst_h)));
                let t = image_unit_square_transform(transform, dst_w, dst_h);
                paint.quality = image_blit_quality(t, interpolate);
                (dst_w, dst_h, pixels, t)
            }
        } else {
            let mut rgba_raw = rgba_image.into_raw();
            premultiply_rgba_in_place(&mut rgba_raw);
            if use_fast {
                let dst_w = ((image_transform.sx * src_w as f32).round() as u32).max(1);
                let dst_h = ((image_transform.sy * src_h as f32).round() as u32).max(1);
                let resized = resize_rgba(&rgba_raw, src_w, src_h, dst_w, dst_h);
                if let Some(pixels) = resized {
                    // SIMD pre-resize produced the exact output dimensions —
                    // the subsequent blit is 1:1, so override to Nearest to
                    // skip a second resampling pass.
                    paint.quality = tiny_skia::FilterQuality::Nearest;
                    let t = Transform::from_translate(image_transform.tx, image_transform.ty);
                    (dst_w, dst_h, pixels, t)
                } else {
                    // fast_image_resize failed; fall back to tiny_skia
                    // resampling with the helper's chosen quality.
                    (src_w, src_h, rgba_raw, image_transform)
                }
            } else if let Some((dst_w, dst_h)) = turned_downscale_target(transform, src_w, src_h) {
                // A turned, sheared or mirrored image drawn at fewer device
                // pixels than it has samples: the rasteriser would sample it once
                // per pixel and alias its detail away. Averaged down first to the
                // extent its unit square covers (§8.9.5.2: the image is mapped to
                // the unit square), never enlarged, it is blitted at about one
                // sample per pixel — the area average the upright path above
                // takes.
                match resize_rgba(&rgba_raw, src_w, src_h, dst_w, dst_h) {
                    Some(pixels) => {
                        #[cfg(test)]
                        BLIT_SOURCE_PIXELS
                            .with(|n| n.set(n.get() + u64::from(dst_w) * u64::from(dst_h)));
                        let t = image_unit_square_transform(transform, dst_w, dst_h);
                        paint.quality = image_blit_quality(t, interpolate);
                        (dst_w, dst_h, pixels, t)
                    },
                    None => (src_w, src_h, rgba_raw, image_transform),
                }
            } else {
                // Rotated / sheared / upscaling path: let tiny_skia resample
                // with the helper's chosen quality.
                (src_w, src_h, rgba_raw, image_transform)
            }
        };

        if let Some(img_pixmap) = tiny_skia::IntSize::from_wh(blit_w, blit_h)
            .and_then(|size| Pixmap::from_vec(blit_data, size))
        {
            // Table 137's non-separable modes go through the in-tree
            // compositor, as path paints do; tiny-skia's own versions of the
            // four do not clip as the table's SetLum does.
            if let Some(mode) = crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
                paint.blend_mode = tiny_skia::BlendMode::SourceOver;
                crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                    scratch.draw_pixmap(
                        0,
                        0,
                        img_pixmap.as_ref(),
                        &paint,
                        blit_transform,
                        clip_mask,
                    );
                });
            } else {
                pixmap.draw_pixmap(0, 0, img_pixmap.as_ref(), &paint, blit_transform, clip_mask);
            }
        }

        Ok(())
    }

    /// Return CCITT parameters for an ImageMask stream, if present.
    ///
    /// `/DecodeParms` arrays are positionally aligned with `/Filter`
    /// arrays. CCITT must be the final filter: earlier ASCII/Flate wrappers
    /// have already been removed by `decode_stream_with_encryption`, while a
    /// later filter would incorrectly receive still-compressed fax data from
    /// the stream decoder's intentional CCITT pass-through.
    fn image_mask_ccitt_params(
        dict: &HashMap<String, Object>,
        width: u32,
        height: u32,
        doc: &PdfDocument,
    ) -> Result<Option<crate::decoders::CcittParams>> {
        let (ccitt_index, filter_count) = match dict.get("Filter") {
            Some(Object::Name(name)) if Self::is_ccitt_filter(name) => (0, 1),
            Some(Object::Array(filters)) => {
                let Some(index) = filters
                    .iter()
                    .position(|filter| filter.as_name().is_some_and(Self::is_ccitt_filter))
                else {
                    return Ok(None);
                };
                (index, filters.len())
            },
            _ => return Ok(None),
        };

        if ccitt_index + 1 != filter_count {
            return Err(Error::Image(
                "CCITTFaxDecode must be the final ImageMask filter".to_string(),
            ));
        }
        if width > u16::MAX as u32 {
            return Err(Error::Image(format!(
                "CCITT ImageMask width {width} exceeds decoder limit {}",
                u16::MAX
            )));
        }

        let resolved_params = dict
            .get("DecodeParms")
            .map(|params| {
                let resolved = doc.resolve_object(params).map_err(|error| {
                    Error::Image(format!("Unable to resolve CCITT ImageMask /DecodeParms: {error}"))
                })?;
                if params.as_reference().is_some() && matches!(&resolved, Object::Null) {
                    return Err(Error::Image(
                        "Unable to resolve CCITT ImageMask /DecodeParms: reference resolved to null"
                            .to_string(),
                    ));
                }
                Ok(resolved)
            })
            .transpose()?;
        let selected_params = match resolved_params {
            Some(Object::Array(params)) => params
                .get(ccitt_index)
                .map(|params| {
                    let resolved = doc.resolve_object(params).map_err(|error| {
                        Error::Image(format!(
                            "Unable to resolve CCITT ImageMask /DecodeParms array entry: {error}"
                        ))
                    })?;
                    if params.as_reference().is_some() && matches!(&resolved, Object::Null) {
                        return Err(Error::Image(
                            "Unable to resolve CCITT ImageMask /DecodeParms array entry: reference resolved to null"
                                .to_string(),
                        ));
                    }
                    Ok(resolved)
                })
                .transpose()?,
            other => other,
        };
        let params_obj = selected_params.as_ref();
        let params_dict = match params_obj {
            None | Some(Object::Null) => None,
            Some(params) => Some(params.as_dict().ok_or_else(|| {
                Error::Image("CCITT ImageMask /DecodeParms must be a dictionary".to_string())
            })?),
        };
        if params_dict
            .and_then(|decode_params| decode_params.get("K"))
            .is_some_and(|value| value.as_integer().is_none())
        {
            return Err(Error::Image(
                "CCITT ImageMask /DecodeParms /K must be an integer".to_string(),
            ));
        }
        Self::validate_ccitt_mask_dimension(params_dict, "Columns", width)?;
        Self::validate_ccitt_mask_dimension(params_dict, "Rows", height)?;

        let mut params = crate::object::extract_ccitt_params_with_width(params_obj, Some(width))
            .unwrap_or_else(|| crate::decoders::CcittParams {
                // ISO 32000-1 Table 11: absent /K defaults to Group 3 1-D.
                k: 0,
                columns: width,
                rows: Some(height),
                ..Default::default()
            });
        let has_explicit_k = params_obj
            .and_then(Object::as_dict)
            .is_some_and(|decode_params| decode_params.contains_key("K"));
        if !has_explicit_k {
            // The shared parser currently carries a historical Group 4
            // default; enforce the PDF filter default at this renderer
            // boundary without changing other image-extraction behaviour.
            params.k = 0;
        }
        // Width and Height are authoritative for an Image XObject. Explicit
        // mismatches were rejected above; normalise omitted values here.
        params.columns = width;
        params.rows = Some(height);
        Ok(Some(params))
    }

    /// One line, because the rule is shared now.
    ///
    /// This function *was* the rule, and it protected only the surface that
    /// called it: CCITT `/ImageMask`s reached through the renderer. The
    /// extraction path built `CcittParams` from the same `/DecodeParms` with no
    /// cross-check at all, which is the shape an earlier defect exploited.
    /// `crate::object::validate_ccitt_dimension` is the same code, in one
    /// place, called from both.
    fn validate_ccitt_mask_dimension(
        params: Option<&HashMap<String, Object>>,
        key: &str,
        expected: u32,
    ) -> Result<()> {
        crate::object::validate_ccitt_dimension(params, key, expected, "ImageMask")
    }

    fn is_ccitt_filter(name: &str) -> bool {
        name.eq_ignore_ascii_case("CCITTFaxDecode") || name.eq_ignore_ascii_case("CCF")
    }

    /// `(width, height, row_bytes, packed_len, rgba_len)` for a 1-bpc stencil,
    /// rejecting geometry that does not fit or that no stream could back —
    /// before anything is allocated from it.
    pub(crate) fn image_mask_layout(
        dict: &HashMap<String, Object>,
    ) -> Result<(u32, u32, usize, usize, usize)> {
        let dimension = |key: &str| -> Result<u32> {
            let value = dict
                .get(key)
                .and_then(Object::as_integer)
                .ok_or_else(|| Error::Image(format!("ImageMask missing /{key}")))?;
            let dimension = u32::try_from(value)
                .map_err(|_| Error::Image(format!("ImageMask /{key} must be positive")))?;
            if dimension == 0 {
                return Err(Error::Image(format!("ImageMask /{key} must be positive")));
            }
            Ok(dimension)
        };

        let width = dimension("Width")?;
        let height = dimension("Height")?;
        let width_usize = usize::try_from(width)
            .map_err(|_| Error::Image("ImageMask /Width exceeds platform limits".to_string()))?;
        let height_usize = usize::try_from(height)
            .map_err(|_| Error::Image("ImageMask /Height exceeds platform limits".to_string()))?;
        let pixel_count = width_usize
            .checked_mul(height_usize)
            .ok_or_else(|| Error::Image("ImageMask pixel count overflow".to_string()))?;
        let rgba_len = pixel_count
            .checked_mul(4)
            .ok_or_else(|| Error::Image("ImageMask RGBA size overflow".to_string()))?;
        let row_bytes = width_usize
            .checked_add(7)
            .ok_or_else(|| Error::Image("ImageMask row size overflow".to_string()))?
            / 8;
        let expected = row_bytes
            .checked_mul(height_usize)
            .ok_or_else(|| Error::Image("ImageMask packed size overflow".to_string()))?;
        Ok((width, height, row_bytes, expected, rgba_len))
    }

    /// Render an Image XObject with `/ImageMask true` — a 1-bit stencil
    /// painted with the current fill colour.
    ///
    /// Per ISO 32000-1 §8.9.6.4, under the default `/Decode [0 1]` a
    /// sample value of `0` paints the destination with the current
    /// nonstroking colour and `1` leaves it unaffected; `/Decode [1 0]`
    /// reverses the polarity. There is no `/ColorSpace`; the colour
    /// comes from `gs.fill_color_rgb` / `gs.fill_alpha`. The caller (the
    /// `Do` arm in `render_page_with_options`) is responsible for
    /// routing that fill through the resolution pipeline, so this
    /// helper consumes whatever `gs` it is handed without re-resolving.
    ///
    /// Supports raw 1-bit samples and CCITT Group 3/4 streams, default
    /// and inverted `/Decode` polarities, and bilinear/bicubic resampling
    /// chosen by the image-space-to-user-space scale (matches
    /// `render_image`).
    /// Paint a shading or tiling pattern through an image mask's stencil.
    ///
    /// Returns `Some(true)` when the pattern was painted, `Some(false)` when
    /// the named pattern cannot be painted here (so the caller falls back to
    /// its flat-colour path), and `None` when the mask cannot be built.
    fn image_mask_pattern(
        &mut self,
        pixmap: &mut Pixmap,
        dict: &std::collections::HashMap<String, Object>,
        raw: &[u8],
        width: u32,
        height: u32,
        row_bytes: usize,
        transform: Transform,
        clip_mask: Option<&tiny_skia::Mask>,
        gs: &GraphicsState,
        base_transform: Transform,
        resources: &Object,
        doc: &PdfDocument,
        page_num: usize,
    ) -> Result<Option<bool>> {
        // Resolve the pattern first; without one there is nothing to paint.
        let Some(pattern_name) = gs.fill_pattern_name.as_deref() else {
            return Ok(Some(false));
        };
        let Some(res_dict) = resources.as_dict() else {
            return Ok(Some(false));
        };
        let Some(group) = res_dict.get("Pattern") else {
            return Ok(Some(false));
        };
        let group = doc.resolve_object(group)?;
        let Some(map) = group.as_dict() else {
            return Ok(Some(false));
        };
        let Some(entry) = map.get(pattern_name) else {
            return Ok(Some(false));
        };
        let pattern_obj = doc.resolve_object(entry)?;

        // §8.9.6.4: sample 0 paints under the default /Decode; [1 0] inverts.
        let invert = match dict.get("Decode") {
            Some(Object::Array(arr)) => match arr.first() {
                Some(Object::Integer(1)) => true,
                Some(Object::Real(v)) => (*v - 1.0).abs() < 1e-6,
                _ => false,
            },
            _ => false,
        };

        // Rasterise the stencil into a full-opacity pixmap, then let the
        // existing blit put it into device space so the mask lands exactly
        // where the flat-colour path would have painted.
        let mut stencil =
            vec![
                0u8;
                crate::limits::sample_buffer_len(width, height, 4, "shading-pattern stencil")?
            ];
        for y in 0..height as usize {
            let row = y * row_bytes;
            for x in 0..width as usize {
                let byte = raw.get(row + x / 8).copied().unwrap_or(0);
                let bit = (byte >> (7 - (x % 8))) & 1;
                let paints = if invert { bit == 1 } else { bit == 0 };
                if paints {
                    let o = (y * width as usize + x) * 4;
                    stencil[o] = 255;
                    stencil[o + 1] = 255;
                    stencil[o + 2] = 255;
                    stencil[o + 3] = 255;
                }
            }
        }
        let Some(stencil_pixmap) = Pixmap::from_vec(
            stencil,
            tiny_skia::IntSize::from_wh(width, height).ok_or_else(|| {
                Error::Image(format!("ImageMask has an unusable size {width}x{height}"))
            })?,
        ) else {
            return Ok(None);
        };

        let Some(mut coverage) = Pixmap::new(pixmap.width(), pixmap.height()) else {
            return Ok(None);
        };
        let image_transform = image_unit_square_transform(transform, width, height);
        coverage.draw_pixmap(
            0,
            0,
            stencil_pixmap.as_ref(),
            &pixmap_paint_for_image_blit(
                image_transform,
                1.0,
                "Normal",
                Self::image_interpolate(dict, doc),
            ),
            image_transform,
            clip_mask,
        );

        let Some(mut mask) = tiny_skia::Mask::new(pixmap.width(), pixmap.height()) else {
            return Ok(None);
        };
        // The coverage buffer is RGBA, so it divides exactly into pixels and
        // the remainder `as_chunks` returns is empty by construction.
        let (pixels, _) = coverage.data().as_chunks::<4>();
        for (m, px) in mask.data_mut().iter_mut().zip(pixels) {
            *m = px[3];
        }

        if self.paint_shading_pattern_through_mask(
            pixmap,
            &pattern_obj,
            base_transform,
            &mask,
            gs,
            PaintSide::Fill,
            doc,
        )? {
            return Ok(Some(true));
        }
        // §8.7.3.2 and §8.7.3.3: a tiling pattern as the current colour tiles
        // the areas a `Do` of an image mask paints. The clip is already baked
        // into `mask` through the coverage draw above.
        self.fill_with_tiling_pattern(
            pixmap,
            PatternShape::Mask(&mask),
            base_transform,
            None,
            gs,
            PaintSide::Fill,
            doc,
            page_num,
            resources,
        )
        .map(Some)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_image_mask(
        &mut self,
        pixmap: &mut Pixmap,
        xobject: &Object,
        obj_ref: Option<ObjectRef>,
        transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
        clip_mask: Option<&tiny_skia::Mask>,
        gs: &GraphicsState,
        base_transform: Transform,
        resources: &Object,
    ) -> Result<()> {
        let dict = xobject
            .as_dict()
            .ok_or_else(|| Error::Image("ImageMask XObject is not a stream".to_string()))?;

        let (width, height, row_bytes, expected, rgba_len) = Self::image_mask_layout(dict)?;

        // PDF §8.9.6.4: ImageMask BitsPerComponent must be 1 when present.
        // Some producers omit it; default to 1.
        let bpc = dict
            .get("BitsPerComponent")
            .and_then(|o| o.as_integer())
            .unwrap_or(1);
        if bpc != 1 {
            return Err(Error::Image(format!("ImageMask requires BitsPerComponent 1, got {bpc}")));
        }

        // /Decode array: [0 1] means sample 0 paints (default); [1 0]
        // means sample 1 paints. Other forms are spec-illegal for ImageMask.
        let invert = match dict.get("Decode") {
            Some(Object::Array(arr)) if arr.len() >= 2 => {
                let first = match &arr[0] {
                    Object::Real(v) => *v as f32,
                    Object::Integer(v) => *v as f32,
                    _ => 0.0,
                };
                first > 0.5
            },
            _ => false,
        };

        let mut raw = if let Some(r) = obj_ref {
            doc.decode_stream_with_encryption(xobject, r)?
        } else {
            xobject.decode_stream_data()?
        };
        // §7.4.1 Table 6: JBIG2Decode restores the samples, and the stream
        // decoder passes the bitstream through for the image path to decode.
        // The stencil reads samples, so decode it here, into packed rows in
        // the PDF convention (a black pixel is sample 0), as the `/Mask` path
        // does.
        let is_jbig2 = match dict.get("Filter") {
            Some(Object::Name(n)) => n == "JBIG2Decode",
            Some(Object::Array(fs)) => fs.iter().any(|f| f.as_name() == Some("JBIG2Decode")),
            _ => false,
        };
        if is_jbig2 {
            raw = crate::extractors::images::decode_jbig2_stencil(
                xobject,
                obj_ref,
                dict,
                Some(doc),
                width,
                height,
            )?;
        }
        // §7.4.9: a JPEG 2000 image mask carries one 1-bit channel; the
        // stream decoder passes the codestream through, so decode it here.
        let is_jpx = match dict.get("Filter") {
            Some(Object::Name(n)) => n == "JPXDecode",
            Some(Object::Array(fs)) => fs.iter().any(|f| f.as_name() == Some("JPXDecode")),
            _ => false,
        };
        if is_jpx {
            raw = crate::extractors::images::decode_jpx_stencil(&raw, width, height)?;
        }
        if let Some(params) = Self::image_mask_ccitt_params(dict, width, height, doc)? {
            let (decoded, rows_valid) =
                crate::extractors::ccitt_bilevel::decompress_ccitt_reporting(&raw, &params)?;
            raw = decoded;

            // The shared CCITT image decoder normalises packed rows to
            // 0=white, 1=black. An ImageMask needs the actual PDF sample
            // values instead: with the CCITT default `/BlackIs1 false`,
            // 0 means black and 1 means white; `/BlackIs1 true` reverses
            // that mapping. `decompress_ccitt` already applies BlackIs1
            // while normalising, so one final inversion recovers the sample
            // values consumed by the independent `/Decode` mapping below.
            for byte in &mut raw {
                *byte = !*byte;
            }

            // Rows the decoder could not read are padding, not content — a
            // truncated stream is padded white and a wholly undecodable one is
            // replaced by a blank buffer. Neither is neutral: an ImageMask
            // paints where the sample is 0 under the default /Decode and where
            // it is 1 under [1 0], so one of the two reads the padding as
            // "paint every pixel" and an unreadable stencil covers its whole
            // footprint in the fill colour.
            //
            // Overwrite only the padded tail — the rows that *did* decode are
            // real content and this crate deliberately keeps them rather than
            // blanking the page — with the value that draws nothing under this
            // mask's own /Decode. The result is the page as it would look with
            // the stencil absent, which is the honest degradation.
            let row_bytes = (width as usize).div_ceil(8);
            if rows_valid < height as usize && row_bytes > 0 {
                let blank = if invert { 0x00 } else { 0xFF };
                let from = rows_valid.saturating_mul(row_bytes).min(raw.len());
                raw[from..].fill(blank);
            }
        }

        // When the fill colour is a shading pattern the stencil is not painted
        // with a colour at all — it becomes the coverage the gradient is
        // painted through. §8.7.4.1 (`docs/spec/pdf.md`:12899-12902) names this
        // case directly: a shading pattern set as the current colour may be
        // used "with painting operators such as f (fill), S (stroke), Tj (show
        // text), or Do (paint external object) **with an image mask**".
        //
        // Only `f` was handled. Here the stencil was painted in
        // `gs.fill_color_rgb`, which a coloured pattern never sets — `/R9 scn`
        // carries no operands — so the whole image came out in whatever flat
        // colour happened to be current. On the file that surfaced this we
        // rendered a mean tone of 180.75 where the panel agrees on 230.01.
        let fill_is_pattern =
            gs.fill_pattern_name.is_some() && self.is_pattern_space(&gs.fill_color_space);
        if fill_is_pattern {
            if let Some(painted) = self.image_mask_pattern(
                pixmap,
                dict,
                &raw,
                width,
                height,
                row_bytes,
                transform,
                clip_mask,
                gs,
                base_transform,
                resources,
                doc,
                page_num,
            )? {
                if painted {
                    return Ok(());
                }
            }
        }

        // Stencil pixels → premultiplied RGBA, applying the fill colour
        // to each opaque sample. Rows are packed MSB-first; each row is
        // padded to the next byte boundary.
        let (fr, fg, fb) = gs.fill_color_rgb;
        let fa = gs.fill_alpha.clamp(0.0, 1.0);
        let pa = (fa * 255.0).round().clamp(0.0, 255.0) as u8;
        // Premultiplied opaque sample: tiny-skia's Pixmap is
        // premultiplied; build the channels accordingly so blends and
        // SMask composition stay correct.
        let pr = ((fr.clamp(0.0, 1.0) * fa) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        let pg = ((fg.clamp(0.0, 1.0) * fa) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;
        let pb = ((fb.clamp(0.0, 1.0) * fa) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8;

        if raw.len() < expected {
            return Err(Error::Image(format!(
                "ImageMask stream too short: {} bytes for {}x{} (expected {})",
                raw.len(),
                width,
                height,
                expected
            )));
        }

        let mut rgba = Vec::new();
        rgba.try_reserve_exact(rgba_len)
            .map_err(|_| Error::Image(format!("Unable to allocate {rgba_len} ImageMask bytes")))?;
        rgba.resize(rgba_len, 0);
        for y in 0..height {
            let row_off = (y as usize) * row_bytes;
            for x in 0..width {
                let byte_idx = row_off + (x / 8) as usize;
                let bit_idx = 7 - (x % 8);
                let bit = (raw[byte_idx] >> bit_idx) & 1 == 1;
                let opaque = if invert { bit } else { !bit };
                if opaque {
                    let off = ((y as usize * width as usize) + x as usize) * 4;
                    rgba[off] = pr;
                    rgba[off + 1] = pg;
                    rgba[off + 2] = pb;
                    rgba[off + 3] = pa;
                }
            }
        }

        let image_transform = image_unit_square_transform(transform, width, height);
        // Opacity is 1.0 because fill_alpha is already baked into the
        // stencil pixels by the loop above; blend mode + scale-driven
        // quality come from the shared helper.
        let paint = pixmap_paint_for_image_blit(
            image_transform,
            1.0,
            &gs.blend_mode,
            Self::image_interpolate(dict, doc),
        );

        if let Some(stencil_pixmap) = Pixmap::from_vec(
            rgba,
            tiny_skia::IntSize::from_wh(width, height)
                .ok_or_else(|| Error::Image("ImageMask invalid dimensions".to_string()))?,
        ) {
            pixmap.draw_pixmap(0, 0, stencil_pixmap.as_ref(), &paint, image_transform, clip_mask);
        }

        Ok(())
    }

    /// Render a Form XObject by parsing its content stream recursively.
    ///
    /// Per PDF spec §8.10, a Form XObject contains its own content stream,
    /// optional /Matrix transform, and optional /Resources dictionary.
    /// The decoded content stream of form XObject `obj`, decoded once a page.
    fn form_stream(
        &mut self,
        doc: &PdfDocument,
        xobj: &Object,
        obj: ObjectRef,
    ) -> Result<Arc<Vec<u8>>> {
        if let Some(seen) = self.forms_seen.get(&obj) {
            return Ok(Arc::clone(&seen.data));
        }
        let data = Arc::new(doc.decode_stream_with_encryption(xobj, obj)?);
        // Only within the page's bound: a form not kept is decoded, and its
        // operators parsed, each time it is drawn.
        if self.form_bytes_held + data.len() <= MAX_CACHED_FORM_BYTES {
            self.form_bytes_held += data.len();
            self.forms_seen.insert(
                obj,
                FormContent {
                    data: Arc::clone(&data),
                    parsed: Vec::new(),
                },
            );
        }
        Ok(data)
    }

    /// The operators of a form's content `data`, parsed once a page for each
    /// set of inline-image colour spaces its resources give (an inline image
    /// names its space from them, §8.9.7, and the parse reads it). A form
    /// with no object number of its own is parsed each time.
    fn form_operators(
        &mut self,
        doc: &PdfDocument,
        form_ref: Option<ObjectRef>,
        form_resources: &Object,
        data: &[u8],
    ) -> Result<Arc<Vec<Operator>>> {
        let components = doc.inline_image_colour_space_components(Some(form_resources));
        let mut key: Vec<(String, u64)> = components.iter().map(|(k, v)| (k.clone(), *v)).collect();
        key.sort();
        if let Some(seen) = form_ref.and_then(|r| self.forms_seen.get(&r)) {
            if let Some((_, ops)) = seen.parsed.iter().find(|(k, _)| *k == key) {
                return Ok(Arc::clone(ops));
            }
        }
        crate::work::add(crate::work::Work::FormContentParses, 1);
        let operators =
            Arc::new(crate::content::with_inline_image_colour_spaces(&components, || {
                parse_content_stream(data)
            })?);
        if let Some(r) = form_ref {
            if self.form_operators_held + operators.len() <= MAX_CACHED_FORM_OPERATORS {
                if let Some(seen) = self.forms_seen.get_mut(&r) {
                    self.form_operators_held += operators.len();
                    seen.parsed.push((key, Arc::clone(&operators)));
                }
            }
        }
        Ok(operators)
    }

    fn render_form_xobject(
        &mut self,
        pixmap: &mut Pixmap,
        dict: &std::collections::HashMap<String, Object>,
        data: &[u8],
        form_ref: Option<ObjectRef>,
        parent_transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
        parent_resources: &Object,
        caller_clip: Option<&tiny_skia::Mask>,
        inherited: Option<&GraphicsState>,
    ) -> Result<()> {
        self.render_form_xobject_scoped(
            pixmap,
            dict,
            data,
            form_ref,
            parent_transform,
            doc,
            page_num,
            parent_resources,
            true,
            0.0,
            caller_clip,
            inherited,
        )
    }

    /// `render_form_xobject` with control over whether the form's `/BBox`
    /// clips its content.
    ///
    /// The clip is only meaningful when `parent_transform` places the form's
    /// own space exactly, which is true wherever a content stream invokes the
    /// form with `Do`, and — since `appearance_fit_matrix` landed — for an
    /// annotation appearance too: ISO 32000-1:2008 §12.5.5 fits the
    /// `/Matrix`-mapped bounding box to `/Rect`, and that fit places the box
    /// exactly.
    ///
    /// `bbox_clip_pad` widens the box, in the form's own space, on every side.
    /// A `Do` passes 0; the appearance path passes half the widest line width
    /// its stream sets, because §12.5.5's scaling puts a stroke centred on the
    /// boundary half outside the box by construction. See
    /// [`appearance_bbox_clip_pad`].
    fn render_form_xobject_scoped(
        &mut self,
        pixmap: &mut Pixmap,
        dict: &std::collections::HashMap<String, Object>,
        data: &[u8],
        form_ref: Option<ObjectRef>,
        parent_transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
        parent_resources: &Object,
        clip_to_bbox: bool,
        bbox_clip_pad: f32,
        caller_clip: Option<&tiny_skia::Mask>,
        inherited: Option<&GraphicsState>,
    ) -> Result<()> {
        // A form's own /Resources /XObject may name the form itself, directly
        // or through a cycle. Guarded the same way Type 3 glyphs and soft-mask
        // chains already are — see MAX_FORM_DEPTH.
        if self.form_depth >= MAX_FORM_DEPTH {
            report_skipped(format!("Form XObject nesting reached MAX_FORM_DEPTH={MAX_FORM_DEPTH};                  skipping this form (the file may be self-referential)"));
            return Ok(());
        }
        self.form_depth += 1;
        let result = self.render_form_xobject_inner(
            pixmap,
            dict,
            data,
            form_ref,
            parent_transform,
            doc,
            page_num,
            parent_resources,
            clip_to_bbox,
            bbox_clip_pad,
            caller_clip,
            inherited,
        );
        self.form_depth -= 1;
        result
    }

    fn render_form_xobject_inner(
        &mut self,
        pixmap: &mut Pixmap,
        dict: &std::collections::HashMap<String, Object>,
        data: &[u8],
        form_ref: Option<ObjectRef>,
        parent_transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
        parent_resources: &Object,
        clip_to_bbox: bool,
        bbox_clip_pad: f32,
        caller_clip: Option<&tiny_skia::Mask>,
        inherited: Option<&GraphicsState>,
    ) -> Result<()> {
        // §7.3.10: /Matrix and /BBox may be indirect (Table 95); every read
        // below expects direct arrays.
        let resolved = with_direct_geometry(dict, doc);
        let dict = &resolved;
        // Parse /Matrix from form dict (default: identity)
        let form_matrix = if let Some(Object::Array(arr)) = dict.get("Matrix") {
            let get_f32 = |i: usize| -> f32 {
                match arr.get(i) {
                    Some(Object::Real(v)) => *v as f32,
                    Some(Object::Integer(v)) => *v as f32,
                    _ => {
                        if i == 0 || i == 3 {
                            1.0
                        } else {
                            0.0
                        }
                    },
                }
            };
            Transform::from_row(
                get_f32(0),
                get_f32(1),
                get_f32(2),
                get_f32(3),
                get_f32(4),
                get_f32(5),
            )
        } else {
            Transform::identity()
        };

        // Combine parent transform with form matrix
        let combined_transform = parent_transform.pre_concat(form_matrix);

        // Check for transparency group (PDF spec section 11.6.6).
        //
        // §7.3.10 (`docs/spec/pdf.md`:2032): "Except were documented to the
        // contrary any object value may be a direct or an indirect reference."
        // `/Group` is one such value, and every Illustrator-produced file
        // measured here writes it as one. Matching `as_dict()` against the
        // unresolved entry saw no group at all, so a group's blend mode,
        // alpha, isolation and knockout flags were all read off nothing.
        let group_dict = dict
            .get("Group")
            .and_then(|g| doc.resolve_object(g).ok())
            .and_then(|g| g.as_dict().cloned());
        let is_transparency_group = group_dict
            .as_ref()
            .map(|gd| gd.get("S").and_then(|s| s.as_name()) == Some("Transparency"))
            .unwrap_or(false);

        // Get form's /Resources (or fall back to parent resources)
        let form_resources = if let Some(res) = dict.get("Resources") {
            doc.resolve_object(res)?
        } else {
            parent_resources.clone()
        };

        // Parse form content stream
        let operators = self.form_operators(doc, form_ref, &form_resources, data)?;
        let operators = &*operators;

        if is_transparency_group {
            // Per PDF spec 11.6.6: Render transparency group to a separate pixmap,
            // then composite onto the parent. For isolated groups (I=true), the
            // initial backdrop is fully transparent.
            let is_isolated = group_dict
                .as_ref()
                .and_then(|gd| gd.get("I"))
                .map(|i| match i {
                    Object::Boolean(b) => *b,
                    _ => false,
                })
                .unwrap_or(false);

            // ISO 32000-1:2008 §11.4.6 — knockout flag. A knockout group
            // composites each element against the group's initial backdrop
            // rather than against the accumulated paint from earlier
            // elements. Later elements override earlier ones in regions
            // where both contribute.
            let is_knockout = group_dict
                .as_ref()
                .and_then(|gd| gd.get("K"))
                .map(|k| match k {
                    Object::Boolean(b) => *b,
                    _ => false,
                })
                .unwrap_or(false);

            log::debug!(
                "Rendering transparency group (isolated={}, knockout={})",
                is_isolated,
                is_knockout
            );

            // §11.6.6 / §11.3.4: a group with a /CS blends in that space,
            // complementing subtractive components around the blend function.
            //
            // An isolated group in a CMYK space is blended there: its paints
            // composite into a CMYK sidecar of its own (whose compositing
            // complements around the blend function, §11.3.4), and the result
            // is converted to the page's colour at the group's end.
            // Only a group with transparency inside it (a blend mode, an alpha
            // or a soft mask in its resources) composites differently in CMYK;
            // an opaque one is the same either way and keeps the RGB path.
            let group_cs = group_dict.as_ref().and_then(|gd| gd.get("CS"));
            // A group with no /CS of its own takes its parent's (§11.6.6),
            // so an isolated one inside a CMYK group is a CMYK group too.
            let cmyk_group = is_isolated
                && match group_cs {
                    Some(cs) => cmyk_blending_space(doc, cs),
                    None => group_dict.is_some() && self.cmyk_group_depth > 0,
                }
                && sidecar_mod::page_declares_transparency(doc, &form_resources);
            // An isolated group in another space is not blended in CMYK, even
            // inside a CMYK group.
            let outer_cmyk_depth = (is_isolated && group_cs.is_some() && !cmyk_group)
                .then(|| std::mem::replace(&mut self.cmyk_group_depth, 0));
            let page_sidecar = if cmyk_group {
                let page_sidecar = self.cmyk_sidecar.take();
                let spot_names = page_sidecar
                    .as_ref()
                    .map(|s| s.spot_names().to_vec())
                    .unwrap_or_default();
                self.cmyk_sidecar =
                    Some(CmykSidecar::new(pixmap.width(), pixmap.height(), spot_names));
                self.cmyk_group_depth += 1;
                Some(page_sidecar)
            } else {
                None
            };
            // Another non-RGB blending space is composited in RGB, which
            // approximates it; say so, once per page.
            if !cmyk_group && !self.group_space_warning_emitted {
                if let Some(space) = group_dict
                    .as_ref()
                    .and_then(|gd| gd.get("CS"))
                    .and_then(|cs| non_rgb_blending_space(doc, cs))
                {
                    self.group_space_warning_emitted = true;
                    report_skipped(format!(
                        "a transparency group's blending space /CS {space} is approximated: \
                         the group is composited in RGB (§11.6.6)"
                    ));
                }
            }

            // The group is rendered into its own pixmap and composited back.
            // That pixmap covers the group's device footprint — the form's
            // /BBox under the combined transform, intersected with the page
            // and padded by a pixel — rather than the whole page: the
            // composite is a per-pixel blend over every pixel of the group
            // pixmap, and on a page with eight small groups the eight
            // full-page composites were 112 ms of a 200 ms render.
            // The page-sized pixmap remains for a group with no usable /BBox,
            // for one that covers most of the page anyway, and while the CMYK
            // sidecar is live, whose planes are indexed by page pixel.
            let bounds = if self.cmyk_sidecar.is_none() {
                group_device_bounds(dict, combined_transform, pixmap.width(), pixmap.height())
            } else {
                None
            };
            let (gx, gy, gw, gh) = bounds.unwrap_or((0, 0, pixmap.width(), pixmap.height()));
            // Images inside the group measure their footprint against the
            // surface the group pixmap stood in for, not against the box; a
            // group nested in a bounded group keeps the outermost cap.
            let outer_footprint_cap = self.footprint_cap;
            if bounds.is_some() && outer_footprint_cap.is_none() {
                self.footprint_cap = Some((pixmap.width(), pixmap.height()));
            }
            // Content and clips are drawn in the group pixmap's own frame.
            let group_transform = Transform::from_translate(-(gx as f32), -(gy as f32))
                .pre_concat(combined_transform);
            let Some(mut group_pixmap) = Pixmap::new(gw, gh) else {
                // Put back what this group took before failing.
                if let Some(depth) = outer_cmyk_depth {
                    self.cmyk_group_depth = depth;
                }
                if let Some(page_sidecar) = page_sidecar {
                    self.cmyk_group_depth = self.cmyk_group_depth.saturating_sub(1);
                    self.cmyk_sidecar = page_sidecar;
                }
                self.footprint_cap = outer_footprint_cap;
                return Err(crate::error::Error::InvalidPdf(
                    "Failed to create group pixmap".into(),
                ));
            };
            let group_caller_clip = caller_clip.map(|c| crop_mask(c, gx, gy, gw, gh));

            // §11.6.6 (`docs/spec/pdf.md`:24096): "the group's shape … shall
            // then be painted into the parent group or page, using the group's
            // accumulated colour and opacity at each point" — under the alpha
            // constant and blend mode that were in effect at the `Do`. The
            // same clause resets both inside the group so they "are not
            // applied twice"; applying them at the composite is the other
            // half of that sentence, and it was missing.
            let (composite_alpha, composite_blend) = match inherited {
                Some(g) => (g.fill_alpha, g.blend_mode.clone()),
                None => (1.0, "Normal".to_string()),
            };
            let trivial_composite = composite_alpha >= 1.0 && composite_blend == "Normal";

            // A non-isolated group takes the parent's accumulated colour as
            // its initial backdrop (§11.6.6), which this renderer models by
            // seeding the group pixmap with the parent. That seed cannot be
            // undone once the group has to be composited under an alpha or a
            // blend mode of its own: §11.4.5 removes the backdrop with
            // `C = (Cn - φb·C0) / (1 - φb)`, and φb needs the group's own
            // accumulated alpha αgn, which a single seeded pixmap does not
            // carry — `αgn = (αn - α0) / (1 - α0)` is indeterminate wherever
            // the backdrop is opaque, and a page backdrop is opaque
            // everywhere. So when the composite is non-trivial the group is
            // rendered twice, below.
            let seed_from_parent = !is_isolated && trivial_composite;
            // Under an alpha or a blend mode of its own the group is rendered
            // twice: against the parent, for the colours its members blend
            // with the backdrop (Cn), and alone, for its own accumulated alpha
            // (αgn); §11.4.4 then removes the backdrop and the composite below
            // applies the group's alpha and blend mode. This holds at every
            // nesting depth (§11.6.6: a non-isolated group's initial backdrop
            // is its parent's accumulated colour, whatever the parent is) —
            // a nested group rendered against transparency left a blend mode
            // inside it with nothing to blend with. Only inside a group's
            // alone pass, which keeps nothing but alpha, is a nested group
            // rendered once, against transparency. A knockout group is
            // rendered against transparency as before.
            //
            // Each level of nesting renders the levels inside it once more,
            // so the backdrop is kept to [`MAX_TWO_PASS_GROUP_DEPTH`] levels;
            // a group nested deeper is rendered against transparency, and
            // the page says so once.
            let wants_two_pass =
                !is_isolated && !trivial_composite && !is_knockout && self.alone_pass_depth == 0;
            let two_pass = wants_two_pass && self.two_pass_depth < MAX_TWO_PASS_GROUP_DEPTH;
            if wants_two_pass && !two_pass && !self.deep_group_reported {
                self.deep_group_reported = true;
                report_skipped(format!(
                    "a non-isolated transparency group is nested more than \
                     {MAX_TWO_PASS_GROUP_DEPTH} deep under an alpha or blend mode; it is \
                     composited without its backdrop (§11.4.4, §11.6.6)"
                ));
            }
            if seed_from_parent || two_pass {
                copy_rect_from_page(pixmap, gx, gy, &mut group_pixmap);
            }
            let parent_backdrop = two_pass.then(|| group_pixmap.clone());

            // The group's content is clipped to the form's /BBox and to the
            // clip in force at Do. A transparency group is a form XObject
            // like any other, so §8.10.2 step (c) applies to it too, knockout
            // or not (§11.4.6 lifts nothing); without the clip the group's
            // content bleeds past its own box before the group is composited
            // onto the parent.
            let bbox_clip = intersect_clips(
                clip_to_bbox
                    .then(|| {
                        form_bbox_clip_padded(dict, &group_pixmap, group_transform, bbox_clip_pad)
                    })
                    .flatten(),
                group_caller_clip.as_ref(),
            );
            // A transparency group does NOT inherit the alpha constant or
            // the blend mode. Table 58 says of each, in the same words:
            // "A conforming reader shall implicitly reset this parameter to
            // its initial value at the beginning of execution of a
            // transparency group XObject" — alpha constant at
            // `docs/spec/pdf.md`:8805 (initial value 1.0), blend mode just
            // above it (initial value Normal).
            //
            // The reason is the same one that already excludes the soft
            // mask from the seed: they apply to the group's *result* when
            // it is composited into its parent (§11.6.6), not to each
            // painting operation inside it. Inheriting them applied the
            // value twice — a group drawn under `/ca 0.5` had every fill
            // inside it painted at half alpha and was then composited at
            // half alpha again, so it came out lighter than any reference
            // renderer draws it.
            //
            // A plain (non-group) form is different and keeps inheriting
            // both: §8.10.1 gives it the invoking state, and there is no
            // separate composite step to apply them at.
            let group_seed = inherited.map(|parent| {
                let mut g = parent.clone();
                g.fill_alpha = 1.0;
                g.stroke_alpha = 1.0;
                g.blend_mode = "Normal".to_string();
                g
            });
            let executed = if is_knockout {
                // §11.4.6: snapshot the initial backdrop, then composite
                // each element separately against it. The accumulator
                // starts as the backdrop; each paint operator's result is
                // merged in so later paints override earlier ones in
                // overlap regions.
                self.execute_knockout_group(
                    &mut group_pixmap,
                    group_transform,
                    &operators,
                    doc,
                    page_num,
                    &form_resources,
                    bbox_clip.as_ref(),
                    group_seed.as_ref(),
                )
            } else {
                if two_pass {
                    self.two_pass_depth += 1;
                }
                let run = self.execute_operators_clipped(
                    &mut group_pixmap,
                    group_transform,
                    &operators,
                    doc,
                    page_num,
                    &form_resources,
                    bbox_clip,
                    group_seed.as_ref(),
                );
                if two_pass {
                    self.two_pass_depth -= 1;
                }
                run
            };
            let group_cap = self.footprint_cap;
            self.footprint_cap = outer_footprint_cap;
            // The group's run, kept until the CMYK group state below is put
            // back: an error inside the group leaves no sidecar or depth of
            // the group's behind it.
            let ran: Result<()> = if let Some(backdrop) = parent_backdrop {
                let removed = match executed {
                    Ok(()) => (|| -> Result<()> {
                        let mut alone = Pixmap::new(gw, gh).ok_or_else(|| {
                            crate::error::Error::InvalidPdf("Failed to create group pixmap".into())
                        })?;
                        let bbox_clip = intersect_clips(
                            clip_to_bbox
                                .then(|| {
                                    form_bbox_clip_padded(
                                        dict,
                                        &alone,
                                        group_transform,
                                        bbox_clip_pad,
                                    )
                                })
                                .flatten(),
                            group_caller_clip.as_ref(),
                        );
                        let group_seed = inherited.map(|parent| {
                            let mut g = parent.clone();
                            g.fill_alpha = 1.0;
                            g.stroke_alpha = 1.0;
                            g.blend_mode = "Normal".to_string();
                            g
                        });
                        self.footprint_cap = group_cap;
                        // The alone pass repeats paints the first pass has
                        // already made: only their alpha is kept. It writes
                        // nothing to the CMYK sidecar, whose planes the first
                        // pass has already composited, and the warnings it
                        // raises repeat the first pass's, so they are dropped.
                        self.alone_pass_depth += 1;
                        let sidecar = self.cmyk_sidecar.take();
                        let warnings = crate::extractors::warnings::global_warning_mark();
                        let run = self.execute_operators_clipped(
                            &mut alone,
                            group_transform,
                            &operators,
                            doc,
                            page_num,
                            &form_resources,
                            bbox_clip,
                            group_seed.as_ref(),
                        );
                        crate::extractors::warnings::discard_global_warnings_since(warnings);
                        self.cmyk_sidecar = sidecar;
                        self.alone_pass_depth -= 1;
                        self.footprint_cap = outer_footprint_cap;
                        run?;
                        remove_group_backdrop(&mut group_pixmap, &backdrop, &alone);
                        Ok(())
                    })(),
                    Err(e) => Err(e),
                };
                removed
            } else {
                executed
            };

            if let Some(depth) = outer_cmyk_depth {
                self.cmyk_group_depth = depth;
            }
            // A CMYK group's paints have been composited in CMYK as they were
            // painted (their RGB is already in the group pixmap); its ink is
            // folded into the page's sidecar, so separations see it.
            // Inside a CMYK group the parent's colour is its ink: where this
            // group lands, the parent shows the ink folded into it.
            let mut shown_in_parent: Option<InkTransform> = None;
            if let Some(page_sidecar) = page_sidecar {
                self.cmyk_group_depth = self.cmyk_group_depth.saturating_sub(1);
                let group_sidecar = std::mem::replace(&mut self.cmyk_sidecar, page_sidecar);
                if let Some(group_sidecar) = group_sidecar.filter(|_| ran.is_ok()) {
                    let intent = crate::color::RenderingIntent::from_pdf_name(
                        inherited.map_or("RelativeColorimetric", |g| g.rendering_intent.as_str()),
                    );
                    let transform =
                        InkTransform(doc.output_intent_cmyk_profile().map(|profile| {
                            self.icc_transform_cache.get_or_build(&profile, intent)
                        }));
                    fold_cmyk_group_ink(
                        &group_sidecar,
                        &group_pixmap,
                        pixmap,
                        self.cmyk_sidecar.as_mut(),
                        &transform,
                        composite_alpha,
                        &composite_blend,
                    );
                    if self.cmyk_group_depth > 0 {
                        shown_in_parent = Some(transform);
                    }
                }
            }
            ran?;

            if seed_from_parent {
                // The group pixmap IS the result: it started with the parent's
                // content and the composite adds nothing on top of Source-over
                // at full opacity.
                copy_rect_to_page(&group_pixmap, pixmap, gx, gy);
            } else {
                let paint = tiny_skia::PixmapPaint {
                    opacity: composite_alpha.clamp(0.0, 1.0),
                    blend_mode: crate::rendering::pdf_blend_mode_to_skia(&composite_blend),
                    ..Default::default()
                };
                // The group's box is not its ink: a shape under a group alpha
                // fills a fraction of the rectangle around it, and the
                // composite is a per-pixel blend over every pixel it is
                // handed. Blend only the rows and columns the group painted.
                if let Some((cx, cy, cw, ch)) = painted_bounds(&group_pixmap) {
                    let mut window = Pixmap::new(cw, ch).ok_or_else(|| {
                        crate::error::Error::InvalidPdf("Failed to create group window".into())
                    })?;
                    copy_rect_from_page(&group_pixmap, cx, cy, &mut window);
                    // Table 137's non-separable modes through the in-tree
                    // compositor, as for paths and images.
                    if let Some(mode) =
                        crate::rendering::pdf_blend_mode_is_nonseparable(&composite_blend)
                    {
                        let mut over = paint;
                        over.blend_mode = tiny_skia::BlendMode::SourceOver;
                        crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                            scratch.draw_pixmap(
                                (gx + cx) as i32,
                                (gy + cy) as i32,
                                window.as_ref(),
                                &over,
                                Transform::identity(),
                                None,
                            );
                        });
                    } else {
                        pixmap.draw_pixmap(
                            (gx + cx) as i32,
                            (gy + cy) as i32,
                            window.as_ref(),
                            &paint,
                            Transform::identity(),
                            None,
                        );
                    }
                }
            }
            if let (Some(transform), Some(parent)) = (shown_in_parent, self.cmyk_sidecar.as_ref()) {
                show_cmyk_ink(pixmap, parent, &group_pixmap, &transform);
            }
        } else {
            // Non-group form XObject: render directly, clipped to its /BBox.
            let bbox_clip = intersect_clips(
                clip_to_bbox
                    .then(|| form_bbox_clip_padded(dict, pixmap, combined_transform, bbox_clip_pad))
                    .flatten(),
                caller_clip,
            );
            self.execute_operators_clipped(
                pixmap,
                combined_transform,
                &operators,
                doc,
                page_num,
                &form_resources,
                bbox_clip,
                inherited,
            )?;
        }

        Ok(())
    }

    /// Rasterise a `/PatternType 1` tiling pattern into the current fill
    /// region (ISO 32000-1:2008 §8.7.3).
    ///
    /// A tiling pattern paints a small cell — its own content stream
    /// clipped to `/BBox` — repeated on a lattice spaced by `/XStep` ×
    /// `/YStep` in pattern space. The pattern `/Matrix` maps pattern
    /// space to the default (initial) coordinate system of the pattern's
    /// parent content stream, here taken as `base_transform` (the device
    /// transform in effect before the current CTM), NOT the CTM active at
    /// fill time.
    ///
    /// `/PaintType 1` (coloured) cells supply their own colour; `/PaintType 2`
    /// (uncoloured) cells are painted in the current fill colour
    /// (`gs.fill_color_rgb`).
    ///
    /// Returns `Ok(true)` when the region was painted — either tiled, or
    /// (on a perf/geometry guard) flooded with the cell's average colour —
    /// and `Ok(false)` when the referenced pattern is not a usable tiling
    /// pattern (`/PatternType 2` shading, missing/malformed dict, or an
    /// over-large cell), so the caller paints its normal solid fill.
    /// Never panics and never loops unboundedly.
    #[allow(clippy::too_many_arguments)]
    /// True iff the named fill colour space is a Pattern space (§8.7.3).
    ///
    /// `gs.fill_color_space` holds the *resource name* the content stream used,
    /// which equals `Pattern` only when the stream wrote `/Pattern cs`
    /// literally. A file reaching the space through a resource — `/R8 cs` where
    /// `/R8` resolves to `/Pattern` or `[/Pattern /DeviceRGB]` — was not
    /// recognised as a pattern at all, so `scn` never recorded the pattern name
    /// and every such fill fell through to the solid-colour path.
    fn is_pattern_space(&self, name: &str) -> bool {
        if name == "Pattern" {
            return true;
        }
        match self.color_spaces.get(name) {
            Some(Object::Name(n)) => n == "Pattern",
            Some(Object::Array(a)) => a.first().and_then(|o| o.as_name()) == Some("Pattern"),
            _ => false,
        }
    }

    /// Build a glyph-outline coverage mask for a text show.
    ///
    /// The glyphs are re-run into a scratch pixmap with
    /// [`Self::coverage_only_gs`] — opaque black on a transparent backdrop —
    /// so the alpha channel is per-pixel coverage including antialiased edges.
    fn glyph_coverage_mask(
        &self,
        width: u32,
        height: u32,
        gs: &GraphicsState,
        draw: impl FnOnce(&TextRasterizer, &mut Pixmap, &GraphicsState, &HashMap<String, Arc<FontInfo>>),
    ) -> Option<tiny_skia::Mask> {
        let mut scratch = Pixmap::new(width, height)?;
        let cov_gs = Self::coverage_only_gs(gs);
        draw(&self.text_rasterizer, &mut scratch, &cov_gs, &self.fonts);
        Some(tiny_skia::Mask::from_pixmap(scratch.as_ref(), tiny_skia::MaskType::Alpha))
    }

    /// Resolve the current fill pattern from `resources` and paint it through
    /// `mask`.
    ///
    /// §8.7.4.1 (`docs/spec/pdf.md`:12899-12902) names `Tj` (show text)
    /// alongside `f` and `S` among the operators a shading pattern may paint
    /// with, so a glyph under a pattern fill is required to take the gradient
    /// rather than a solid colour. Table 77 (:12929) puts a type 2 pattern's
    /// coordinates in *pattern* space, and §8.7.2 (:12338-12342) defines that
    /// against the parent content stream's **default** space — so the pattern
    /// matrix rides on `base_transform`, never on the CTM in force at the show,
    /// and never on the text matrix, whose geometry lives inside the mask.
    ///
    /// Returns `false` when there is no pattern to paint, so the caller falls
    /// through to its ordinary paint.
    ///
    /// Both pattern types are served, by different routes. A shading pattern
    /// is a per-pixel colour function and paints *through* the mask. A tiling
    /// pattern is a repeated content stream, so it cannot; it tiles its cell
    /// *under* the mask instead, which is the same thing
    /// [`Self::fill_with_tiling_pattern`] already does for a path fill — the
    /// mask is simply supplied rather than rasterised from a path.
    fn paint_pattern_through_mask_from_resources(
        &mut self,
        pixmap: &mut Pixmap,
        mask: &tiny_skia::Mask,
        base_transform: Transform,
        gs: &GraphicsState,
        side: PaintSide,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
    ) -> Result<bool> {
        let Some(name) = side.pattern_name(gs) else {
            return Ok(false);
        };
        // The pattern lives in the resources the show was given, which inside a
        // form XObject is the form's own dictionary (§8.7.2 NOTE 1, :12349).
        let Some(res_dict) = resources.as_dict() else {
            return Ok(false);
        };
        let Some(group) = res_dict.get("Pattern") else {
            return Ok(false);
        };
        let group = doc.resolve_object(group)?;
        let Some(map) = group.as_dict() else {
            return Ok(false);
        };
        let Some(entry) = map.get(name) else {
            return Ok(false);
        };
        let pattern_obj = doc.resolve_object(entry)?;
        if self.paint_shading_pattern_through_mask(
            pixmap,
            &pattern_obj,
            base_transform,
            mask,
            gs,
            side,
            doc,
        )? {
            return Ok(true);
        }
        // The clip is already baked into `mask`: it is built by
        // `glyph_coverage_mask`, whose draw is handed the active clip.
        self.fill_with_tiling_pattern(
            pixmap,
            PatternShape::Mask(mask),
            base_transform,
            None,
            gs,
            side,
            doc,
            page_num,
            resources,
        )
    }

    /// Whether this show should paint through a fill pattern rather than a
    /// solid colour.
    ///
    /// Modes 3 and 7 paint nothing (§9.3.6) and [`Self::coverage_only_gs`]
    /// deliberately forces mode 0, so they have to be excluded here — without
    /// that, every invisible OCR layer under a pattern fill would paint a
    /// visible gradient across the page.
    fn text_takes_a_fill_pattern(&self, gs: &GraphicsState) -> bool {
        gs.fill_pattern_name.is_some()
            && self.is_pattern_space(&gs.fill_color_space)
            && matches!(gs.render_mode, 0 | 2 | 4 | 6)
    }

    /// Paint a `PatternType 2` (shading) pattern through an arbitrary
    /// coverage mask.
    ///
    /// §8.7.4.1 (`docs/spec/pdf.md`:12899-12902) lists what a shading pattern
    /// set as the current colour may be used with: "painting operators such as
    /// **f** (fill), **S** (stroke), **Tj** (show text), or **Do** (paint
    /// external object) **with an image mask**". The shape differs each time;
    /// what the shading needs is only the coverage, so every one of those
    /// callers reduces to a mask plus this.
    ///
    /// Returns `false` when the object is not a type 2 pattern, so the caller
    /// can fall through to its own handling.
    fn paint_shading_pattern_through_mask(
        &mut self,
        pixmap: &mut Pixmap,
        pattern_obj: &Object,
        base_transform: Transform,
        mask: &tiny_skia::Mask,
        gs: &GraphicsState,
        side: PaintSide,
        doc: &PdfDocument,
    ) -> Result<bool> {
        let Some(pdict) = pattern_obj.as_dict() else {
            return Ok(false);
        };
        let pdict = &with_direct_geometry(pdict, doc);
        if pdict
            .get("PatternType")
            .and_then(|o| o.as_integer())
            .unwrap_or(1)
            != 2
        {
            return Ok(false);
        }
        let Some(shading_entry) = pdict.get("Shading") else {
            return Ok(false);
        };
        let shading_obj = doc.resolve_object(shading_entry)?;

        // Table 76: the pattern's /ExtGState is "put into effect temporarily
        // while the shading pattern is painted". It applies to a copy, so the
        // state in force after the paint is unchanged. A pattern asking for
        // half opacity painted fully opaque while this was ignored.
        let pattern_gs;
        let gs = match pdict
            .get("ExtGState")
            .and_then(|o| doc.resolve_object(o).ok())
            .and_then(|o| crate::rendering::ext_gstate::parse_ext_g_state_inner(&o, doc).ok())
        {
            Some(parsed) => {
                let mut own = gs.clone();
                parsed.apply(&mut own);
                pattern_gs = own;
                &pattern_gs
            },
            None => gs,
        };
        // Table 58: a stroke paints at the stroking alpha CA. The shading is
        // drawn at the state's fill alpha, so for a stroke that is CA.
        let stroke_gs;
        let gs = if matches!(side, PaintSide::Stroke) {
            let mut own = gs.clone();
            own.fill_alpha = gs.stroke_alpha;
            stroke_gs = own;
            &stroke_gs
        } else {
            gs
        };

        // Table 77 (:12929): in a type 2 pattern the shading's coordinates are
        // in pattern space, so the pattern's own matrix rides on the base
        // transform rather than the CTM in force at the paint.
        let m: Vec<f32> = pdict
            .get("Matrix")
            .and_then(|o| o.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|o| {
                        o.as_integer()
                            .map(|i| i as f32)
                            .or_else(|| o.as_real().map(|r| r as f32))
                    })
                    .collect()
            })
            .filter(|v: &Vec<f32>| v.len() == 6)
            .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let pattern_matrix = Transform::from_row(m[0], m[1], m[2], m[3], m[4], m[5]);
        let shading_transform = base_transform.pre_concat(pattern_matrix);

        // Table 78 (`docs/spec/pdf.md`:12996), /Background: "this colour
        // shall be used, before any painting operation involving the
        // shading, to fill those portions of the area to be painted that lie
        // outside the bounds of the shading object" — and "only when the
        // shading is used as part of a shading pattern, not when it is
        // painted directly with the sh operator", which is why it is here
        // and not in `render_shading_object`. The shading's own /BBox
        // (Table 78) clips the whole painting operation, background
        // included. An unextended radial pattern over a dark background
        // left its corners white and a hole at its centre.
        if let Some(shading) = shading_obj.as_dict() {
            let background: Option<Vec<f32>> = shading
                .get("Background")
                .and_then(|o| doc.resolve_object(o).ok())
                .and_then(|o| o.as_array().map(|a| a.to_vec()))
                .map(|a| {
                    a.iter()
                        .filter_map(|o| {
                            o.as_real()
                                .map(|r| r as f32)
                                .or_else(|| o.as_integer().map(|i| i as f32))
                        })
                        .collect()
                });
            // Resolved opaque: the painting operation's alpha is applied once,
            // to the whole of it, below.
            let rgba = background.and_then(|comps| {
                let cs = shading
                    .get("ColorSpace")
                    .and_then(|o| doc.resolve_object(o).ok())?;
                self.pipeline_resolve_components(doc, &self.color_spaces, &cs, &comps, 1.0)
                    .map(|c| with_transfer(gs, c))
            });
            // Background and shading are one painting operation, so they are
            // composited together and the result goes through the coverage
            // mask once. Painted one after the other through the mask, each
            // partially covered pixel took the background under the shading:
            // a scaled image mask filled with a red shading came out a weaker
            // red with a grid of the background colour along its sample edges.
            if let (Some((r, g, b, _)), Some(mut layer)) =
                (rgba, Pixmap::new(pixmap.width(), pixmap.height()))
            {
                let bbox_clip = Self::shading_bbox_mask(shading, &layer, shading_transform, None);
                let mut paint = tiny_skia::Paint::default();
                paint.set_color(Color::from_rgba(r, g, b, 1.0).unwrap_or(Color::BLACK));
                paint.anti_alias = false;
                if let Some(rect) = tiny_skia::Rect::from_xywh(
                    0.0,
                    0.0,
                    layer.width() as f32,
                    layer.height() as f32,
                ) {
                    layer.fill_rect(rect, &paint, Transform::identity(), bbox_clip.as_ref());
                }
                let mut opaque = gs.clone();
                opaque.fill_alpha = 1.0;
                opaque.blend_mode = "Normal".to_string();
                self.render_shading_object(
                    &mut layer,
                    &shading_obj,
                    shading_transform,
                    &opaque,
                    doc,
                    None,
                )?;
                let mut blit = PixmapPaint {
                    opacity: side.alpha(gs).clamp(0.0, 1.0),
                    blend_mode: crate::rendering::pdf_blend_mode_to_skia(&gs.blend_mode),
                    ..Default::default()
                };
                // Table 137's non-separable modes compose from a scratch.
                match crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
                    Some(mode) => {
                        blit.blend_mode = tiny_skia::BlendMode::SourceOver;
                        crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                            scratch.draw_pixmap(
                                0,
                                0,
                                layer.as_ref(),
                                &blit,
                                Transform::identity(),
                                Some(mask),
                            );
                        });
                    },
                    None => pixmap.draw_pixmap(
                        0,
                        0,
                        layer.as_ref(),
                        &blit,
                        Transform::identity(),
                        Some(mask),
                    ),
                }
                return Ok(true);
            }
        }

        if let Some(mode) = crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            let mut normal = gs.clone();
            normal.blend_mode = "Normal".to_string();
            let mut result = Ok(());
            crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                result = self.render_shading_object(
                    scratch,
                    &shading_obj,
                    shading_transform,
                    &normal,
                    doc,
                    Some(mask),
                );
            });
            result?;
            return Ok(true);
        }
        self.render_shading_object(pixmap, &shading_obj, shading_transform, gs, doc, Some(mask))?;
        Ok(true)
    }

    fn fill_with_tiling_pattern(
        &mut self,
        pixmap: &mut Pixmap,
        shape: PatternShape<'_>,
        base_transform: Transform,
        clip: Option<&tiny_skia::Mask>,
        gs: &GraphicsState,
        side: PaintSide,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
    ) -> Result<bool> {
        // A tiling pattern's own content stream may set the very pattern it is
        // painting, directly or through a cycle. The existing caps below bound
        // *size*; this one bounds *depth*, which they cannot — see
        // MAX_PATTERN_DEPTH. Declining returns Ok(false) so the caller paints
        // its normal solid fill rather than nothing.
        if self.pattern_depth >= MAX_PATTERN_DEPTH {
            report_skipped(format!("Tiling pattern nesting reached MAX_PATTERN_DEPTH={MAX_PATTERN_DEPTH};                  falling back to a solid fill (the file may be self-referential)"));
            return Ok(false);
        }

        // Cap the offscreen cell raster and the tile count so a pathological
        // pattern cannot exhaust memory or spin. Beyond these limits we fall
        // back to a solid flood (average colour) or defer to the caller.
        const MAX_CELL_PX: u32 = 4096;
        const MAX_TILES: i64 = 1_000_000;

        let Some(pattern_name) = side.pattern_name(gs) else {
            return Ok(false);
        };

        // Resources/Pattern/<name> -> pattern object (a stream for tiling).
        let Some(res_dict) = resources.as_dict() else {
            return Ok(false);
        };
        let Some(pattern_group) = res_dict.get("Pattern") else {
            return Ok(false);
        };
        let pattern_group = doc.resolve_object(pattern_group)?;
        let Some(pattern_map) = pattern_group.as_dict() else {
            return Ok(false);
        };
        let Some(pattern_entry) = pattern_map.get(pattern_name) else {
            return Ok(false);
        };
        let pattern_ref = pattern_entry.as_reference();
        let pattern_obj = doc.resolve_object(pattern_entry)?;
        let Some(pdict) = pattern_obj.as_dict() else {
            return Ok(false);
        };
        // §7.3.10: an indirect /Matrix or /BBox is the same value.
        let pdict = &with_direct_geometry(pdict, doc);

        let pattern_type = pdict
            .get("PatternType")
            .and_then(|o| o.as_integer())
            .unwrap_or(1);

        // A shading pattern paints its gradient through the shape being
        // filled. ISO 32000-1:2008 §8.7.4.1 (`docs/spec/pdf.md`:12899-12902):
        //
        //   By setting a shading pattern as the current colour in the graphics
        //   state, a PDF content stream may use it with painting operators
        //   such as f (fill), S (stroke), Tj (show text) ... to paint a path,
        //   character glyph, or mask with a smooth colour transition. When a
        //   shading is used in this way, the geometry of the gradient fill is
        //   independent of that of the object being painted.
        //
        // So the gradient is required, not optional: painting a solid colour
        // instead is a wrong result, not an approximation. It was also a
        // silently bad one — the fallback paints `fill_color_components`, and
        // a coloured pattern is selected by `/P0 scn` with *no* operands, so
        // there are no components and the stale fill colour is used. In a
        // stream whose first colour operator is that `scn`, the stale colour
        // is the initial black, and a pale gradient rendered as a black flood.
        //
        // Table 77 (pdf.md:12929) fixes the coordinate frame: unlike `sh`,
        // whose coordinates are in current user space, "when a shading
        // dictionary is used in a type 2 pattern, the coordinates are
        // expressed in pattern space" — hence `base_transform` composed with
        // the pattern's own matrix, not the CTM at the fill.
        // The area being painted, as coverage: a path fill rasterises its
        // path, a glyph run arrives already rasterised. Both pattern types
        // need it — a shading pattern uses it as the clip its gradient paints
        // through, a tiling pattern as the stencil it blits tiles under — so
        // it is built once, here, before the two diverge.
        let Some(mut coverage) = tiny_skia::Mask::new(pixmap.width(), pixmap.height()) else {
            return Ok(false);
        };
        match shape {
            PatternShape::Path {
                path,
                transform,
                fill_rule,
            } => guarded_mask_fill_path(&mut coverage, path, fill_rule, true, transform),
            PatternShape::Mask(m) => coverage.data_mut().copy_from_slice(m.data()),
        }
        if let Some(c) = clip {
            for (mv, cv) in coverage.data_mut().iter_mut().zip(c.data().iter()) {
                *mv = (*mv).min(*cv);
            }
        }

        if pattern_type == 2 {
            // The shape being filled becomes the clip, since the gradient's
            // own geometry is independent of it.
            return self.paint_shading_pattern_through_mask(
                pixmap,
                &pattern_obj,
                base_transform,
                &coverage,
                gs,
                side,
                doc,
            );
        }

        // Only tiling patterns (PatternType 1) go through the tiling path below.
        if pattern_type != 1 {
            return Ok(false);
        }
        let paint_type = pdict
            .get("PaintType")
            .and_then(|o| o.as_integer())
            .unwrap_or(1);

        let num = |o: &Object| -> Option<f32> {
            o.as_integer()
                .map(|i| i as f32)
                .or_else(|| o.as_real().map(|r| r as f32))
        };
        let read_array = |key: &str, n: usize| -> Option<Vec<f32>> {
            let arr = pdict.get(key)?.as_array()?;
            if arr.len() < n {
                return None;
            }
            arr.iter().take(n).map(&num).collect()
        };

        let Some(bbox) = read_array("BBox", 4) else {
            return Ok(false);
        };
        // Table 75: both steps are required non-zero numbers (§7.3.10: either
        // may be indirect). Without one the pattern cannot be laid out, and
        // the caller fills the shape solid, as poppler does with a pattern it
        // rejects.
        let step = |key: &str| {
            pdict
                .get(key)
                .and_then(|o| doc.resolve_object(o).ok())
                .as_ref()
                .and_then(&num)
                .filter(|v| v.is_finite() && *v != 0.0)
        };
        let (Some(x_step), Some(y_step)) = (step("XStep"), step("YStep")) else {
            log::warn!("tiling pattern '{pattern_name}' has no usable /XStep or /YStep");
            return Ok(false);
        };
        let m = read_array("Matrix", 6).unwrap_or_else(|| vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let pattern_matrix = Transform::from_row(m[0], m[1], m[2], m[3], m[4], m[5]);

        // Own the pattern's resource dict before releasing the borrow on
        // `pattern_obj` (needed again to decode the stream).
        let pattern_resources = match pdict.get("Resources") {
            Some(r) => doc.resolve_object(r)?,
            None => resources.clone(),
        };

        // Pattern space -> device.
        let t = base_transform.pre_concat(pattern_matrix);
        let map = |x: f32, y: f32| -> (f32, f32) {
            (x * t.sx + y * t.kx + t.tx, x * t.ky + y * t.sy + t.ty)
        };

        // Device bounding box of the /BBox cell rectangle.
        let corners = [
            map(bbox[0], bbox[1]),
            map(bbox[2], bbox[1]),
            map(bbox[2], bbox[3]),
            map(bbox[0], bbox[3]),
        ];
        let (mut cminx, mut cminy, mut cmaxx, mut cmaxy) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for (x, y) in corners {
            cminx = cminx.min(x);
            cminy = cminy.min(y);
            cmaxx = cmaxx.max(x);
            cmaxy = cmaxy.max(y);
        }
        if ![cminx, cminy, cmaxx, cmaxy].iter().all(|v| v.is_finite()) {
            return Ok(false);
        }
        let cw = (cmaxx - cminx).ceil();
        let ch = (cmaxy - cminy).ceil();
        if !(1.0..=MAX_CELL_PX as f32).contains(&cw) || !(1.0..=MAX_CELL_PX as f32).contains(&ch) {
            return Ok(false);
        }
        let (cw, ch) = (cw as u32, ch as u32);

        // Device step vectors (linear part of `t` applied to the pattern-space
        // step vectors). For an axis-aligned matrix the cross terms are ~0.
        let step_x = (x_step * t.sx, x_step * t.ky);
        let step_y = (y_step * t.kx, y_step * t.sy);
        let scale =
            t.sx.abs()
                .max(t.sy.abs())
                .max(t.kx.abs())
                .max(t.ky.abs())
                .max(1e-6);
        let axis_aligned = t.kx.abs() <= 1e-3 * scale && t.ky.abs() <= 1e-3 * scale;
        let step_x_len = step_x.0.hypot(step_x.1);
        let step_y_len = step_y.0.hypot(step_y.1);

        // Render one cell into an offscreen pixmap sized to the device /BBox.
        let stream_data = if let Some(r) = pattern_ref {
            doc.decode_stream_with_encryption(&pattern_obj, r)?
        } else {
            pattern_obj.decode_stream_data()?
        };
        let cell_ops = match crate::content::with_inline_image_colour_spaces(
            &doc.inline_image_colour_space_components(Some(&pattern_resources)),
            || parse_content_stream(&stream_data),
        ) {
            Ok(ops) => ops,
            Err(_) => return Ok(false),
        };
        let mut cell = match Pixmap::new(cw, ch) {
            Some(p) => p,
            None => return Ok(false),
        };
        // Map pattern space into the cell pixmap: `t`, shifted so the cell's
        // device min-corner lands at the pixmap origin.
        let cell_transform = Transform::from_translate(-cminx, -cminy).pre_concat(t);
        // Render the cell with a fresh resource scope and no CMYK sidecar
        // (the sidecar is sized to the page pixmap, not this cell).
        let saved_sidecar = self.cmyk_sidecar.take();
        let saved_fonts = self.fonts.clone();
        let saved_cs = self.color_spaces.clone();
        let _ = self.load_resources(doc, &pattern_resources);
        // §8.7.3.1: the cell's content is clipped to its /BBox. An
        // axis-aligned cell's pixmap *is* its box, but a rotated box sits
        // inside its device bounding rectangle, and content the pattern
        // draws past the box — a halftone screen's dots run to the cell
        // edge and over — would otherwise be painted into the corners and
        // double up under the neighbouring tiles, darkening the fill.
        let bbox_clip = if axis_aligned {
            None
        } else {
            tiny_skia::Mask::new(cw, ch).and_then(|mut m| {
                let rect = tiny_skia::Rect::from_ltrb(bbox[0], bbox[1], bbox[2], bbox[3])?;
                let path = tiny_skia::PathBuilder::from_rect(rect);
                crate::rendering::guarded_mask_fill_path(
                    &mut m,
                    &path,
                    tiny_skia::FillRule::Winding,
                    true,
                    cell_transform,
                );
                Some(m)
            })
        };
        self.pattern_depth += 1;
        let render_res = self.execute_operators_clipped(
            &mut cell,
            cell_transform,
            &cell_ops,
            doc,
            page_num,
            &pattern_resources,
            bbox_clip,
            None,
        );
        self.pattern_depth -= 1;
        self.fonts = saved_fonts;
        self.color_spaces = saved_cs;
        self.cmyk_sidecar = saved_sidecar;
        if render_res.is_err() {
            return Ok(false);
        }

        // /PaintType 2 (uncoloured): recolour the cell coverage with the
        // current fill colour, preserving the rendered alpha.
        if paint_type == 2 {
            let (fr, fg, fb) = side.color_rgb(gs);
            let (fr, fg, fb) = (
                (fr.clamp(0.0, 1.0) * 255.0) as u32,
                (fg.clamp(0.0, 1.0) * 255.0) as u32,
                (fb.clamp(0.0, 1.0) * 255.0) as u32,
            );
            for px in cell.data_mut().as_chunks_mut::<4>().0 {
                let a = px[3] as u32;
                px[0] = (fr * a / 255) as u8;
                px[1] = (fg * a / 255) as u8;
                px[2] = (fb * a / 255) as u8;
            }
        }

        // Average (premultiplied) cell colour, used both for the geometry
        // fallback and to skip fully-transparent cells.
        let (mut sr, mut sg, mut sb, mut sa) = (0u64, 0u64, 0u64, 0u64);
        for px in cell.data().as_chunks::<4>().0 {
            sr += px[0] as u64;
            sg += px[1] as u64;
            sb += px[2] as u64;
            sa += px[3] as u64;
        }
        let npix = (cw as u64) * (ch as u64);
        let avg_a = (sa / npix) as u8;
        if avg_a == 0 && paint_type == 1 {
            // Nothing visible in the cell — region stays as the backdrop.
            return Ok(true);
        }
        // Un-premultiply the average to a straight colour for the flood path.
        let unpremul = |sum: u64| -> u8 {
            if avg_a == 0 {
                0
            } else {
                (((sum / npix) as f32) * 255.0 / avg_a as f32).min(255.0) as u8
            }
        };
        let avg_color =
            tiny_skia::Color::from_rgba8(unpremul(sr), unpremul(sg), unpremul(sb), avg_a);

        // Device-space region to cover: the bounding box of the coverage
        // itself. Taken from the path's own bounds before, which a glyph run
        // has no equivalent of; the coverage bbox is what both shapes have,
        // and it is never larger — every tile outside it was masked away.
        let Some((rx0, ry0, rx1, ry1)) = mask_coverage_bounds(&coverage, pixmap.width()) else {
            return Ok(true); // nothing covered — nothing to paint
        };

        // Geometry guards: rotated/sheared matrix, degenerate or too-dense
        // steps, or an unusable tile count -> flood the path with the cell's
        // average colour instead of tiling.
        let mut base_paint = tiny_skia::Paint::default();
        base_paint.anti_alias = true;
        let flood = |pixmap: &mut Pixmap| {
            let mut p = base_paint.clone();
            p.set_color(avg_color);
            match shape {
                PatternShape::Path {
                    path,
                    transform,
                    fill_rule,
                } => guarded_fill_path(pixmap, path, &p, fill_rule, transform, clip),
                PatternShape::Mask(_) => {
                    // No path to fill: flood the whole canvas through the
                    // coverage, which is the same region the path arm's fill
                    // would have covered.
                    if let Some(r) = tiny_skia::Rect::from_ltrb(
                        0.0,
                        0.0,
                        pixmap.width() as f32,
                        pixmap.height() as f32,
                    ) {
                        pixmap.fill_rect(r, &p, Transform::identity(), Some(&coverage));
                    }
                },
            }
        };
        if x_step.abs() <= f32::EPSILON
            || y_step.abs() <= f32::EPSILON
            || step_x_len < 0.5
            || step_y_len < 0.5
        {
            flood(pixmap);
            return Ok(true);
        }

        // The cell pixmap holds the cell as the matrix draws it — rotated or
        // sheared included — and tile (i, j) is that cell moved by
        // i·step_x + j·step_y (§8.7.3.1: the cell replicated at multiples of
        // /XStep and /YStep in pattern space, carried through the matrix's
        // linear part). Only the index range differs by shape: an
        // axis-aligned lattice is read off each axis; a rotated one is the
        // preimage of the covered region under the two step vectors. A
        // rotated matrix used to flood the shape with the cell's average
        // colour instead.
        let ranges = if axis_aligned {
            let (i_lo, i_hi) = axis_tile_range(rx0, rx1, cminx, cw as f32, step_x.0);
            let (j_lo, j_hi) = axis_tile_range(ry0, ry1, cminy, ch as f32, step_y.1);
            Some((i_lo, i_hi, j_lo, j_hi))
        } else {
            lattice_tile_range(
                (rx0, ry0, rx1, ry1),
                (cminx, cminy),
                (cw as f32, ch as f32),
                step_x,
                step_y,
            )
        };
        let Some((i_lo, i_hi, j_lo, j_hi)) = ranges else {
            flood(pixmap);
            return Ok(true);
        };
        let tile_count = (i_hi as i64 - i_lo as i64 + 1) * (j_hi as i64 - j_lo as i64 + 1);
        if tile_count <= 0 || tile_count > MAX_TILES {
            flood(pixmap);
            return Ok(true);
        }

        // §11.6.7: the cell is an implicit non-isolated group, so what it
        // paints under a blend mode blends with the page where the pattern
        // lands. A cell rendered on its own has nothing to blend with; when
        // its resources name a blend mode other than Normal, each tile's
        // content is run on the page itself, clipped to the tile's /BBox and
        // the area being painted. Bounded, since that is a full content run
        // per tile; past the bound the isolated cell is tiled, as before.
        // Only the outermost pattern does this: a cell that paints with a
        // blending pattern of its own would otherwise repeat the per-tile run
        // at every level, the work multiplying by the tile count per level.
        const MAX_BLENDING_TILES: i64 = 256;
        let cell_blends = self.pattern_depth == 0
            && paint_type == 1
            && gs.blend_mode == "Normal"
            && side.alpha(gs) >= 1.0
            && resources_set_a_blend_mode(&pattern_resources, doc);
        if cell_blends && tile_count <= MAX_BLENDING_TILES {
            let saved_fonts = self.fonts.clone();
            let saved_cs = self.color_spaces.clone();
            let _ = self.load_resources(doc, &pattern_resources);
            self.pattern_depth += 1;
            let mut result = Ok(());
            for j in j_lo..=j_hi {
                for i in i_lo..=i_hi {
                    let px = cminx + i as f32 * step_x.0 + j as f32 * step_y.0;
                    let py = cminy + i as f32 * step_x.1 + j as f32 * step_y.1;
                    let tile_transform =
                        Transform::from_translate(px, py).pre_concat(cell_transform);
                    let Some(mut tile_clip) = tiny_skia::Mask::new(pixmap.width(), pixmap.height())
                    else {
                        continue;
                    };
                    if let Some(rect) =
                        tiny_skia::Rect::from_ltrb(bbox[0], bbox[1], bbox[2], bbox[3])
                    {
                        guarded_mask_fill_path(
                            &mut tile_clip,
                            &PathBuilder::from_rect(rect),
                            tiny_skia::FillRule::Winding,
                            true,
                            tile_transform,
                        );
                    }
                    for (t, c) in tile_clip.data_mut().iter_mut().zip(coverage.data()) {
                        *t = ((u16::from(*t) * u16::from(*c)) / 255) as u8;
                    }
                    if let Err(e) = self.execute_operators_clipped(
                        pixmap,
                        tile_transform,
                        &cell_ops,
                        doc,
                        page_num,
                        &pattern_resources,
                        Some(tile_clip),
                        None,
                    ) {
                        result = Err(e);
                    }
                }
            }
            self.pattern_depth -= 1;
            self.fonts = saved_fonts;
            self.color_spaces = saved_cs;
            result?;
            return Ok(true);
        }
        if cell_blends {
            log::warn!(
                "tiling pattern: {tile_count} tiles of a blending cell exceed {MAX_BLENDING_TILES}; \
                 its cell is composited as an isolated group"
            );
        }

        let blit = PixmapPaint {
            opacity: side.alpha(gs).clamp(0.0, 1.0),
            // Nearest keeps tile seams crisp for axis-aligned integer-ish
            // steps; a rotated lattice lands on fractional offsets, where
            // bilinear hides the seams.
            quality: if axis_aligned {
                tiny_skia::FilterQuality::Nearest
            } else {
                tiny_skia::FilterQuality::Bilinear
            },
            // §11.3.5: the pattern paint composites with the blend mode.
            blend_mode: crate::rendering::pdf_blend_mode_to_skia(&gs.blend_mode),
        };
        let tile = |target: &mut Pixmap, blit: &PixmapPaint| {
            for j in j_lo..=j_hi {
                for i in i_lo..=i_hi {
                    let px = cminx + i as f32 * step_x.0 + j as f32 * step_y.0;
                    let py = cminy + i as f32 * step_x.1 + j as f32 * step_y.1;
                    target.draw_pixmap(
                        0,
                        0,
                        cell.as_ref(),
                        blit,
                        Transform::from_translate(px, py),
                        Some(&coverage),
                    );
                }
            }
        };
        // Table 137's non-separable modes: the tiles are laid in Normal into a
        // scratch and the whole fill composed per pixel.
        match crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            Some(mode) => {
                let mut normal = blit;
                normal.blend_mode = tiny_skia::BlendMode::SourceOver;
                crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                    tile(scratch, &normal)
                });
            },
            None => tile(pixmap, &blit),
        }
        Ok(true)
    }

    /// Take a snapshot of `pixmap` if the graphics state has an active
    /// `/SMask`. The caller paints normally, then calls
    /// [`Self::apply_smask_after_paint`] with the snapshot to modulate
    /// the painted contribution by the soft mask. Returns `None` when
    /// the gs has no soft mask, so the caller takes the no-op branch.
    fn smask_snapshot(&self, pixmap: &Pixmap, gs: &GraphicsState) -> Option<Vec<u8>> {
        if gs.smask.is_some() {
            Some(paint_snapshot(pixmap))
        } else {
            None
        }
    }

    /// Companion to [`Self::smask_snapshot`] for the spot-lane sidecar.
    /// When the graphics state has an active `/SMask` AND the sidecar
    /// is allocated, return a flat snapshot of every spot plane so the
    /// SMask attenuation path can blend `m·post_mirror + (1-m)·pre`
    /// per pixel per lane.
    ///
    /// ISO 32000-1 §11.3.3 + §11.7.3: "Only a single shape value and
    /// opacity value shall be maintained at each point in the computed
    /// group results; they shall apply to both process and spot colour
    /// components." The pixmap's RGB lanes receive the SMask alpha
    /// attenuation via [`Self::apply_smask_after_paint`]; the spot
    /// lanes need the same attenuation against their pre-paint state so
    /// the lane composes at the spec-correct effective alpha.
    fn smask_spot_snapshot(&self, gs: &GraphicsState) -> Option<Vec<u8>> {
        gs.smask.as_ref()?;
        let sidecar = self.cmyk_sidecar.as_ref()?;
        Some(sidecar.spots_all().to_vec())
    }

    /// Predicate: should the CMYK compose-before-convert path fire for
    /// the current paint operator? Per ISO 32000-1:2008 §11.4 + Annex G,
    /// transparency compositing happens in the source colour space and
    /// the OutputIntent ICC conversion happens at display. When all of
    /// the following hold, the spec-correct rendering requires composing
    /// in CMYK before converting through the ICC profile:
    ///
    /// * The active colour on the relevant side is genuine CMYK
    ///   (`gs.fill_color_cmyk` / `gs.stroke_color_cmyk` populated).
    /// * The graphics state declares non-trivial transparency: alpha
    ///   below 1.0, a non-Normal blend mode, or an active soft mask.
    /// * A CMYK OutputIntent ICC profile is available (otherwise the
    ///   additive-clamp fallback is linear, so convert-first and
    ///   compose-first are byte-identical and we save the work).
    ///
    /// Returns `true` only when every condition is met so the no-op
    /// branch is the cheapest possible test: a single ICC-profile
    /// lookup + a few `gs` field reads.
    fn cmyk_compose_active(&self, gs: &GraphicsState, doc: &PdfDocument, fill_side: bool) -> bool {
        let has_cmyk = if fill_side {
            gs.fill_color_cmyk.is_some()
        } else {
            gs.stroke_color_cmyk.is_some()
        };
        if !has_cmyk {
            return false;
        }
        // ISO 32000-1 §11.7.4.3: when overprint is active the
        // CompatibleOverprint blend function takes over the per-channel
        // composition (`α · B(c_b, c_s) + (1 - α) · c_b`). Running the
        // compose-first helper additionally would double-touch the
        // sidecar and corrupt the OPM=1 preserve-on-zero rule (compose
        // would write `(1-α)·c_b`, then overprint would read that as
        // the new backdrop). The overprint helper handles compose
        // itself for overprint paints.
        let overprint = if fill_side {
            gs.fill_overprint
        } else {
            gs.stroke_overprint
        };
        if overprint {
            return false;
        }
        let alpha = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let non_trivial = alpha < 1.0 || gs.blend_mode != "Normal" || gs.smask.is_some();
        if !non_trivial {
            return false;
        }
        // Inside a CMYK blending group the paint composites in CMYK whatever
        // profile (or none) converts it for the page.
        self.cmyk_group_depth > 0 || doc.output_intent_cmyk_profile().is_some()
    }

    /// Snapshot the pixmap when [`Self::cmyk_compose_active`] returns
    /// true. The caller paints normally with the tiny_skia rasteriser
    /// (which renders CMYK→RGB-via-ICC then alpha-blends in RGB — the
    /// convert-first path), then hands the snapshot to
    /// [`Self::apply_cmyk_compose_after_paint`] to overwrite the
    /// painted region with the compose-first result.
    fn cmyk_compose_snapshot(
        &self,
        pixmap: &Pixmap,
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) -> Option<Vec<u8>> {
        if self.cmyk_compose_active(gs, doc, fill_side) {
            Some(paint_snapshot(pixmap))
        } else {
            None
        }
    }

    /// Snapshot the pixmap when the spot-lane mirror is about to fire.
    /// Returns `Some(pixmap_bytes)` when the sidecar is allocated AND
    /// the active side has at least one spot ink in the sidecar's
    /// discovered spot set; `None` otherwise. The mirror helper
    /// (`mirror_spot_paint_into_sidecar_with_coverage`) uses the
    /// snapshot to recover painted-pixel positions via a snapshot-vs-
    /// post-paint diff when the caller has no pre-rasterised coverage
    /// mask. Path-paint callers pass the pre-rasterised coverage
    /// directly and ignore the snapshot's diff role.
    fn spot_paint_snapshot(
        &self,
        pixmap: &Pixmap,
        gs: &GraphicsState,
        fill_side: bool,
    ) -> Option<Vec<u8>> {
        if !self.spot_paint_active(gs, fill_side) {
            return None;
        }
        Some(paint_snapshot(pixmap))
    }

    /// Fill-side spot snapshot for a text show, additionally gated on the
    /// fill-producing text render modes (`Tr` 0/2/4/6). ISO 32000-1 §9.3.6
    /// Table 106: modes 1/3/5/7 lay down no visible *fill* mark — mode 3 is
    /// fully invisible, 1/5 stroke only, 7 clip only. The spot mirror derives
    /// its coverage from [`Self::coverage_only_gs`], which force-overrides the
    /// render mode to 0 so the coverage scratch always paints; without this
    /// gate an invisible (`3 Tr`) or stroke-only show would still write the
    /// spot/InkA lane where nothing was painted. `spot_paint_active` cannot
    /// carry this check because it is shared with path paints, for which the
    /// text render mode is meaningless.
    fn text_fill_spot_snapshot(&self, pixmap: &Pixmap, gs: &GraphicsState) -> Option<Vec<u8>> {
        if !matches!(gs.render_mode, 0 | 2 | 4 | 6) {
            return None;
        }
        self.spot_paint_snapshot(pixmap, gs, true)
    }

    /// Snapshot the pixmap when the CMYK sidecar plane is present and
    /// the paint side carries a CMYK colour. The plane mirror runs at
    /// every CMYK paint (opaque or transparent) so the sidecar stays
    /// in sync with the page's plate state. The mirror helper
    /// `mirror_cmyk_paint_into_sidecar` consumes the snapshot + post-
    /// paint pixmap to identify the painted region and writes updated
    /// CMYK quadruples at those pixels.
    fn cmyk_sidecar_snapshot(
        &self,
        pixmap: &Pixmap,
        gs: &GraphicsState,
        fill_side: bool,
    ) -> Option<Vec<u8>> {
        self.cmyk_sidecar.as_ref()?;
        let has_cmyk = if fill_side {
            gs.fill_color_cmyk.is_some()
        } else {
            gs.stroke_color_cmyk.is_some()
        };
        if !has_cmyk {
            return None;
        }
        Some(paint_snapshot(pixmap))
    }

    /// After a CMYK paint (opaque or transparent), write updated CMYK
    /// quadruples to the sidecar plane at painted pixels. The
    /// effective coverage is recovered from the snapshot vs post-paint
    /// pixmap diff so AA-edge pixels carry the correct partial CMYK.
    /// Skipped silently when the sidecar is None (detection-OFF) or
    /// when the painted-pixel-recovery cannot proceed (e.g. the
    /// rasteriser produced no observable diff).
    ///
    /// Called only when the paint is OPAQUE (no transparency
    /// composition needed). For transparent paints, the compose-first
    /// path is the source of truth for sidecar updates — it already
    /// mirrors the composed quadruple after compositing.
    ///
    /// For overprint paints, sidecar update happens inside
    /// [`Self::apply_overprint_after_paint`] which handles plate
    /// merging.
    fn mirror_cmyk_paint_into_sidecar(
        &mut self,
        pixmap: &Pixmap,
        snapshot: &[u8],
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        let (sc, sm, sy, sk) = if fill_side {
            match gs.fill_color_cmyk {
                Some(v) => v,
                None => return,
            }
        } else {
            match gs.stroke_color_cmyk {
                Some(v) => v,
                None => return,
            }
        };

        // Skip when compose-first or overprint paths handle the
        // sidecar update themselves. Those paths run within their
        // own `apply_*_after_paint` helpers and write composed /
        // merged CMYK directly.
        let alpha = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let overprint = if fill_side {
            gs.fill_overprint
        } else {
            gs.stroke_overprint
        };
        let transparent = alpha < 1.0 || gs.blend_mode != "Normal" || gs.smask.is_some();
        if transparent || overprint {
            return;
        }

        // For opaque CMYK paints the post-paint RGB came through the
        // ICC convert-first (or additive-clamp fallback) path. To
        // detect painted pixels we look at the snapshot vs post-paint
        // diff; for AA-edge pixels we need to recover the effective
        // coverage so the sidecar carries the right partial-coverage
        // CMYK.
        let src_rgb_ic = {
            let c_u8 = (sc.clamp(0.0, 1.0) * 255.0).round() as u8;
            let m_u8 = (sm.clamp(0.0, 1.0) * 255.0).round() as u8;
            let y_u8 = (sy.clamp(0.0, 1.0) * 255.0).round() as u8;
            let k_u8 = (sk.clamp(0.0, 1.0) * 255.0).round() as u8;
            if let Some(profile) = doc.output_intent_cmyk_profile() {
                let intent = crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent);
                let transform = self.icc_transform_cache.get_or_build(&profile, intent);
                let rgb = transform.convert_cmyk_pixel(c_u8, m_u8, y_u8, k_u8);
                [
                    rgb[0] as f32 / 255.0,
                    rgb[1] as f32 / 255.0,
                    rgb[2] as f32 / 255.0,
                ]
            } else {
                let (r, g, b) = cmyk_to_rgb(sc, sm, sy, sk);
                [r, g, b]
            }
        };

        let post = pixmap.data();
        let plane = match self.cmyk_sidecar.as_mut() {
            Some(s) => s.cmyk_mut(),
            None => return,
        };
        debug_assert_eq!(post.len(), snapshot.len());
        debug_assert_eq!(post.len(), plane.len());

        for px in 0..(post.len() / 4) {
            let off = px * 4;
            let painted = post[off] != snapshot[off]
                || post[off + 1] != snapshot[off + 1]
                || post[off + 2] != snapshot[off + 2]
                || post[off + 3] != snapshot[off + 3];
            if !painted {
                continue;
            }

            // Recover effective coverage c from the source-over blend
            // on the channel with maximum |snap - src|.
            let snap_r = snapshot[off] as f32 / 255.0;
            let snap_g = snapshot[off + 1] as f32 / 255.0;
            let snap_b = snapshot[off + 2] as f32 / 255.0;
            let post_r = post[off] as f32 / 255.0;
            let post_g = post[off + 1] as f32 / 255.0;
            let post_b = post[off + 2] as f32 / 255.0;

            let diffs = [
                (snap_r - src_rgb_ic[0]).abs(),
                (snap_g - src_rgb_ic[1]).abs(),
                (snap_b - src_rgb_ic[2]).abs(),
            ];
            let (max_idx, max_diff) = diffs
                .iter()
                .enumerate()
                .fold((0usize, 0.0_f32), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
            let coverage = if max_diff > 1.0 / 255.0 {
                let (snap_ch, post_ch, src_ch) = match max_idx {
                    0 => (snap_r, post_r, src_rgb_ic[0]),
                    1 => (snap_g, post_g, src_rgb_ic[1]),
                    _ => (snap_b, post_b, src_rgb_ic[2]),
                };
                ((snap_ch - post_ch) / (snap_ch - src_ch)).clamp(0.0, 1.0)
            } else {
                1.0
            };

            // Sidecar backdrop CMYK.
            let dc = plane[off] as f32 / 255.0;
            let dm = plane[off + 1] as f32 / 255.0;
            let dy = plane[off + 2] as f32 / 255.0;
            let dk = plane[off + 3] as f32 / 255.0;

            // Source-over CMYK blend at effective coverage.
            let mc = coverage * sc + (1.0 - coverage) * dc;
            let mm = coverage * sm + (1.0 - coverage) * dm;
            let my = coverage * sy + (1.0 - coverage) * dy;
            let mk = coverage * sk + (1.0 - coverage) * dk;

            plane[off] = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 1] = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 2] = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 3] = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    /// Recompute every painted pixel through the §11.4 compose-first
    /// rule. The naive paint path converted CMYK→RGB through the
    /// OutputIntent ICC before alpha-blending; under a non-linear ICC
    /// (input curves != identity), `ICC(α·A + (1-α)·B) ≠ α·ICC(A) +
    /// (1-α)·ICC(B)`, so the convert-first result diverges from the
    /// spec-correct compose-first value. This helper recovers the
    /// effective coverage from the post-paint RGB (using the convert-
    /// first source RGB the rasteriser actually wrote) and replaces the
    /// pixel with `ICC(α·source_cmyk + (1-α)·snapshot_cmyk)`, where
    /// `snapshot_cmyk` comes from inverting the snapshot RGB through
    /// the additive-clamp formula. The inversion is exact when the
    /// snapshot was produced by an additive-clamp paint (the
    /// no-transparency baseline) and is the same lossy approximation
    /// the composite overprint path admits when the backdrop went
    /// through a non-trivial ICC.
    ///
    /// Alpha channel is preserved from the post-paint pixmap because
    /// the alpha composition rule is the same in either ordering
    /// (`α_out = c·α_src + (1-c·α_src)·α_dst`).
    /// Rasterise a fill path to a coverage byte buffer when the CMYK
    /// sidecar is active. Returns `None` when the sidecar is
    /// detection-OFF — the diff-driven compose-first path is the
    /// only one used in that case and a coverage mask would be
    /// unused work.
    fn rasterise_fill_coverage(
        &self,
        path: &tiny_skia::Path,
        transform: Transform,
        fill_rule: tiny_skia::FillRule,
        clip: Option<&tiny_skia::Mask>,
    ) -> Option<Vec<u8>> {
        let sidecar = self.cmyk_sidecar.as_ref()?;
        let (w, h) = sidecar.dims();
        let mut mask = tiny_skia::Mask::new(w, h)?;
        guarded_mask_fill_path(&mut mask, path, fill_rule, true, transform);
        let mut buf = mask.data().to_vec();
        // Intersect with the active clip mask. tiny_skia's clip mask
        // is per-pixel coverage; pixel-wise min gives the
        // intersection.
        if let Some(c) = clip {
            for (b, cv) in buf.iter_mut().zip(c.data().iter()) {
                *b = (*b).min(*cv);
            }
        }
        Some(buf)
    }

    /// Rasterise a stroke path to a coverage byte buffer. Mirror of
    /// [`Self::rasterise_fill_coverage`] for the stroke-side compose-
    /// first / overprint paths. tiny_skia's `Mask` does not expose
    /// `stroke_path` directly, so this routes through a scratch
    /// alpha-only `Pixmap`: paint the stroke with full-alpha black,
    /// then extract the alpha channel as the coverage buffer.
    fn rasterise_stroke_coverage(
        &self,
        path: &tiny_skia::Path,
        transform: Transform,
        gs: &GraphicsState,
        clip: Option<&tiny_skia::Mask>,
    ) -> Option<Vec<u8>> {
        let sidecar = self.cmyk_sidecar.as_ref()?;
        let (w, h) = sidecar.dims();
        let scratch = Self::rasterise_stroke_alpha(
            w,
            h,
            path,
            transform,
            gs,
            clip,
            self.options.thin_lines_at_least_one_pixel,
        )?;
        let buf: Vec<u8> = scratch
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[3])
            .collect();
        Some(buf)
    }

    /// The clip a fill-and-stroke's fill takes so the two parts form one
    /// object (§11.7.4.4): when transparency is in play, the stroke knocks out
    /// the fill beneath it, so the fill is clipped to everywhere the stroke
    /// does not cover and each part composites with the backdrop alone.
    /// `None` when the paint is opaque and Normal, where stacking the two is
    /// the same result.
    fn fill_knockout_clip(
        pixmap: &Pixmap,
        path: &tiny_skia::Path,
        transform: Transform,
        gs: &GraphicsState,
        clip: Option<&tiny_skia::Mask>,
        thin_line_floor: bool,
    ) -> Option<tiny_skia::Mask> {
        let transparent = gs.fill_alpha < 1.0
            || gs.stroke_alpha < 1.0
            || gs.blend_mode != "Normal"
            || gs.smask.is_some();
        if !transparent {
            return None;
        }
        let (w, h) = (pixmap.width(), pixmap.height());
        let stroke =
            Self::rasterise_stroke_alpha(w, h, path, transform, gs, None, thin_line_floor)?;
        let mut mask = tiny_skia::Mask::new(w, h)?;
        let stroke_alpha = stroke.data();
        for (i, d) in mask.data_mut().iter_mut().enumerate() {
            let outside_stroke = 255 - u16::from(stroke_alpha[i * 4 + 3]);
            let clip_cov = clip.map_or(255, |c| u16::from(c.data()[i]));
            *d = (clip_cov * outside_stroke / 255) as u8;
        }
        Some(mask)
    }

    /// Paint `path`'s stroke as opaque black into a fresh `w` x `h` pixmap, so
    /// its alpha channel is the stroke's coverage. tiny_skia's `Mask` has no
    /// `stroke_path`, so every stroke-shaped coverage in this file goes through
    /// a scratch pixmap; this is that step, shared rather than repeated.
    fn rasterise_stroke_alpha(
        w: u32,
        h: u32,
        path: &tiny_skia::Path,
        transform: Transform,
        gs: &GraphicsState,
        clip: Option<&tiny_skia::Mask>,
        thin_line_floor: bool,
    ) -> Option<Pixmap> {
        let mut scratch = Pixmap::new(w, h)?;
        // The same stroke the visible paint draws (§10.6.5 under /SA true).
        let adjusted = super::path_rasterizer::adjusted_stroke(path, transform, gs);
        let (path, transform, width, dash) = match &adjusted {
            Some((p, w, scale)) => {
                (p, Transform::identity(), *w, super::path_rasterizer::stroke_dash(gs, *scale))
            },
            None => (path, transform, gs.line_width, super::path_rasterizer::stroke_dash(gs, 1.0)),
        };
        let stroke = tiny_skia::Stroke {
            width,
            line_cap: match gs.line_cap {
                1 => tiny_skia::LineCap::Round,
                2 => tiny_skia::LineCap::Square,
                _ => tiny_skia::LineCap::Butt,
            },
            line_join: match gs.line_join {
                1 => tiny_skia::LineJoin::Round,
                2 => tiny_skia::LineJoin::Bevel,
                _ => tiny_skia::LineJoin::Miter,
            },
            miter_limit: gs.miter_limit,
            dash,
        };
        let mut paint = tiny_skia::Paint::default();
        paint.set_color(tiny_skia::Color::from_rgba8(0, 0, 0, 255));
        paint.anti_alias = true;
        guarded_stroke_path(&mut scratch, path, &paint, &stroke, transform, clip, thin_line_floor);
        Some(scratch)
    }

    /// Paint the stroke's pattern, if its colour is one, and report whether it
    /// painted.
    ///
    /// §8.7.4.1 (`docs/spec/pdf.md`:12899-12902) names **S** (stroke) beside
    /// **f** and **Tj** among the operators a pattern may paint with. The
    /// stroke arms had no pattern awareness at all — `create_stroke_paint`
    /// reads `gs.stroke_color_rgb` unconditionally — so a patterned stroke
    /// painted whatever solid colour happened to be current, which for a `SCN`
    /// carrying no numeric operands is a stale one.
    ///
    /// The shape is the stroke's own coverage, which is exactly what
    /// [`PatternShape::Mask`] exists for, so both pattern types are served by
    /// the same painter the fill side and the text side already use.
    #[allow(clippy::too_many_arguments)]
    fn stroke_with_pattern(
        &mut self,
        pixmap: &mut Pixmap,
        path: &tiny_skia::Path,
        base_transform: Transform,
        transform: Transform,
        gs: &GraphicsState,
        clip: Option<&tiny_skia::Mask>,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
    ) -> Result<bool> {
        if gs.stroke_pattern_name.is_none() || !self.is_pattern_space(&gs.stroke_color_space) {
            return Ok(false);
        }
        let Some(scratch) = Self::rasterise_stroke_alpha(
            pixmap.width(),
            pixmap.height(),
            path,
            transform,
            gs,
            clip,
            self.options.thin_lines_at_least_one_pixel,
        ) else {
            return Ok(false);
        };
        let mask = tiny_skia::Mask::from_pixmap(scratch.as_ref(), tiny_skia::MaskType::Alpha);
        self.paint_pattern_through_mask_from_resources(
            pixmap,
            &mask,
            base_transform,
            gs,
            PaintSide::Stroke,
            doc,
            page_num,
            resources,
        )
    }

    /// Build a coverage-only `GraphicsState` clone from `gs`. The clone
    /// forces full opacity (`fill_alpha` / `stroke_alpha` = 1.0),
    /// `/Normal` blend, and opaque-black fill colour. Re-running a paint
    /// with this gs into a fresh transparent scratch pixmap produces an
    /// alpha channel that equals geometry coverage at every pixel — the
    /// same per-pixel coverage `tiny_skia::Mask::fill_path` and the
    /// stroke-side scratch-Pixmap helper produce for path-side coverage.
    /// The caller extracts the alpha channel via
    /// [`Self::extract_alpha_as_coverage`].
    ///
    /// `gs.render_mode` is preserved verbatim. ISO 32000-1 §9.3.6 text
    /// rendering mode 3 ("neither fill nor stroke; add to path for
    /// clipping") produces no visible mark, and under the §11.3.3
    /// single shape/opacity per pixel rule the spot lane must see no
    /// mark either (§11.7.3 composes the spot lane with the same shape
    /// / opacity as the page). The text rasteriser already collapses
    /// the paint to fully transparent for `render_mode == 3` (see
    /// `text_rasterizer.rs` — `paint.set_color(rgba 0,0,0,0)`), so the
    /// scratch alpha channel correctly resolves to zero coverage and no
    /// spot lane write fires. Overriding `render_mode` to 0 here would
    /// paint visible glyphs into the coverage scratch while the visible
    /// pixmap shows nothing, leaking a spurious spot-lane write.
    fn coverage_only_gs(gs: &GraphicsState) -> GraphicsState {
        let mut cov = gs.clone();
        cov.fill_alpha = 1.0;
        cov.stroke_alpha = 1.0;
        cov.blend_mode = "Normal".to_string();
        cov.fill_color_rgb = (0.0, 0.0, 0.0);
        cov.stroke_color_rgb = (0.0, 0.0, 0.0);
        // Strip SMask so the scratch render doesn't kick off a
        // recursive SMask compose with a different geometry.
        cov.smask = None;
        // Force a fill-producing render mode. The visible mode may be 7
        // (clip-only) or 3 (invisible), both of which the text rasteriser
        // deliberately paints with transparent paint (WS1.5) — routing the
        // coverage render through those modes would yield an empty silhouette
        // and silently drop the clip. Mode 0 fills the glyph body opaquely,
        // which is exactly the coverage the clip accumulation needs.
        cov.render_mode = 0;
        cov
    }

    /// Extract the alpha channel from a pixmap as a byte buffer. The
    /// alpha encodes per-pixel coverage when the pixmap was painted
    /// with opaque-black paint and `BlendMode::SourceOver` on a fresh
    /// transparent backdrop — both glyph fills, image blits, and
    /// shading paints obey that contract through the existing
    /// rasterisers when the gs has `fill_alpha = 1.0` and
    /// `blend_mode = "Normal"`. Per pixel: `alpha == 255` is fully
    /// covered, `alpha == 0` is uncovered, intermediate values carry
    /// AA-edge partial coverage. The buffer is then handed to the
    /// spot-mirror's coverage-aware path verbatim.
    fn extract_alpha_as_coverage(pixmap: &Pixmap) -> Vec<u8> {
        pixmap
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[3])
            .collect()
    }

    /// WS1.5b — union a clip-mode (`Tr` 4–7) `Tj` / `'` / `"` show's glyph
    /// outlines into the text-clip accumulator.
    ///
    /// `accum` is a page-sized scratch pixmap whose alpha channel holds the
    /// accumulated glyph silhouette for the enclosing `BT`…`ET` block; it is
    /// created lazily on the first clip-mode show so modes 0–3 never allocate
    /// it. Glyphs are laid down with [`Self::coverage_only_gs`] (opaque black,
    /// `SourceOver`), so each show's outlines union with the previous ones in
    /// place — exactly the "add to the current clip path" semantics of ISO
    /// 32000-1 §9.4.1. [`Self::coverage_only_gs`] forces fill mode 0 so the
    /// glyph bodies rasterise opaquely even when the visible mode is 7
    /// (clip-only) or 3 (invisible), which the rasteriser paints transparent.
    /// The inherited clip is intentionally *not* applied here; the final `ET`
    /// intersection folds the silhouette into the live clip.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_text_clip_tj(
        &self,
        accum: &mut Option<Pixmap>,
        width: u32,
        height: u32,
        text: &[u8],
        transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
    ) {
        if accum.is_none() {
            *accum = Pixmap::new(width, height);
        }
        let Some(scratch) = accum.as_mut() else {
            return;
        };
        let cov_gs = Self::coverage_only_gs(gs);
        // Coverage raster is permitted to fail silently — the visible-paint
        // call for the same show already surfaces any real error, and a
        // missing silhouette simply means no clip contribution.
        let _ = self.text_rasterizer.render_text(
            scratch,
            text,
            transform,
            &cov_gs,
            None,
            resources,
            doc,
            None,
            &self.fonts,
        );
    }

    /// WS1.5b — `TJ` positioning-array counterpart of
    /// [`Self::accumulate_text_clip_tj`]. Same contract.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_text_clip_tj_array(
        &self,
        accum: &mut Option<Pixmap>,
        width: u32,
        height: u32,
        array: &[crate::content::operators::TextElement],
        transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
    ) {
        if accum.is_none() {
            *accum = Pixmap::new(width, height);
        }
        let Some(scratch) = accum.as_mut() else {
            return;
        };
        let cov_gs = Self::coverage_only_gs(gs);
        let _ = self.text_rasterizer.render_tj_array(
            scratch,
            array,
            transform,
            &cov_gs,
            None,
            resources,
            doc,
            None,
            &self.fonts,
        );
    }

    /// Rasterise the text-show coverage for a single `Tj` / `'` / `"`
    /// string by running the same `text_rasterizer.render_text` path
    /// the visible paint uses, but with [`Self::coverage_only_gs`] so
    /// the alpha channel encodes per-glyph AA-edge coverage exactly.
    /// Returns `None` when the sidecar is detection-OFF (coverage
    /// would be unused work).
    ///
    /// Per ISO 32000-1 §9.4 text-showing operators + §9.6 simple-font
    /// glyph rasterisation: every glyph in the run is laid into the
    /// scratch pixmap via the same tt-parser / harfrust / ttf-outline
    /// path the visible paint uses, so the coverage mask is geometry-
    /// identical (including font-fallback substitutions) to the
    /// visible glyph bodies.
    fn rasterise_text_coverage_render_text(
        &self,
        text: &[u8],
        base_transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Option<Vec<u8>> {
        let sidecar = self.cmyk_sidecar.as_ref()?;
        let (w, h) = sidecar.dims();
        let mut scratch = Pixmap::new(w, h)?;
        let cov_gs = Self::coverage_only_gs(gs);
        // Suppress error logs — the coverage scratch path is permitted
        // to fail silently because the visible-paint call will have
        // already surfaced the same error.
        let _ = self.text_rasterizer.render_text(
            &mut scratch,
            text,
            base_transform,
            &cov_gs,
            None,
            resources,
            doc,
            clip_mask,
            &self.fonts,
        );
        Some(Self::extract_alpha_as_coverage(&scratch))
    }

    /// Rasterise the text-show coverage for a `TJ` array. Mirror of
    /// [`Self::rasterise_text_coverage_render_text`] for the
    /// positioning-adjustment form. Same §9.4 + §9.6 contract.
    fn rasterise_text_coverage_render_tj_array(
        &self,
        array: &[crate::content::operators::TextElement],
        base_transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Option<Vec<u8>> {
        let sidecar = self.cmyk_sidecar.as_ref()?;
        let (w, h) = sidecar.dims();
        let mut scratch = Pixmap::new(w, h)?;
        let cov_gs = Self::coverage_only_gs(gs);
        let _ = self.text_rasterizer.render_tj_array(
            &mut scratch,
            array,
            base_transform,
            &cov_gs,
            None,
            resources,
            doc,
            clip_mask,
            &self.fonts,
        );
        Some(Self::extract_alpha_as_coverage(&scratch))
    }

    /// Rasterise the coverage for an Image / ImageMask Do by re-running
    /// the same image / stencil paint path into a fresh transparent
    /// scratch pixmap with [`Self::coverage_only_gs`] (fill_alpha = 1,
    /// /Normal BM). The resulting alpha channel folds the unit-square
    /// device-space footprint (§8.9.5) with the per-pixel stencil bit
    /// (§8.9.6.2 /Decode default) for ImageMasks AND with the per-
    /// pixel alpha of the source image for sampled images.
    ///
    /// Returns `None` when the sidecar is detection-OFF or when the
    /// XObject is a Form (Form Do is handled by the per-paint mirror
    /// inside the form's recursive content stream — the post-Do mirror
    /// for Form XObjects is suppressed by round 3's P0 fix).
    fn rasterise_image_xobject_coverage(
        &mut self,
        name: &str,
        transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Option<Vec<u8>> {
        let sidecar = self.cmyk_sidecar.as_ref()?;
        let (w, h) = sidecar.dims();
        let mut scratch = Pixmap::new(w, h)?;
        let cov_gs = Self::coverage_only_gs(gs);
        // Resolve the XObject reference + subtype dispatch the same
        // way the visible-paint Do arm does, but only for Image and
        // ImageMask subtypes. Form XObjects are excluded because
        // their post-Do mirror is suppressed (round 3 P0 fix), and
        // because re-running a Form Do here would invoke its own
        // nested content stream recursively — work that has nothing
        // to do with coverage extraction on the OUTER Do site.
        let xobj_dict_resources = resources;
        if let Object::Dictionary(res_dict) = xobj_dict_resources {
            if let Some(xobj_entry) = res_dict.get("XObject") {
                let xobjects_obj = doc.resolve_shared(xobj_entry).ok()?;
                if let Some(xobjects) = xobjects_obj.as_dict() {
                    if let Some(xobj_ref_obj) = xobjects.get(name) {
                        let xobj = doc.resolve_object(xobj_ref_obj).ok()?;
                        let xobj_ref = xobj_ref_obj.as_reference();
                        if let Object::Stream { ref dict, .. } = xobj {
                            if let Some(subtype) = dict.get("Subtype").and_then(|o| o.as_name()) {
                                if subtype == "Image" {
                                    let is_image_mask = dict
                                        .get("ImageMask")
                                        .map(|o| matches!(o, Object::Boolean(true)))
                                        .unwrap_or(false);
                                    if is_image_mask {
                                        let _ = self.render_image_mask(
                                            &mut scratch,
                                            &xobj,
                                            xobj_ref,
                                            transform,
                                            doc,
                                            0,
                                            clip_mask,
                                            &cov_gs,
                                            // Coverage rasterisation only —
                                            // this path measures the stencil's
                                            // ink, so a pattern fill would be
                                            // irrelevant to it.
                                            Transform::identity(),
                                            &Object::Dictionary(Default::default()),
                                        );
                                    } else {
                                        let smask = dict.get("SMask").cloned();
                                        let mask = dict.get("Mask").cloned();
                                        let _ = self.render_image(
                                            &mut scratch,
                                            &xobj,
                                            xobj_ref,
                                            transform,
                                            doc,
                                            clip_mask,
                                            smask,
                                            mask,
                                            &cov_gs,
                                        );
                                    }
                                } else {
                                    // Form XObject (or other): no
                                    // coverage from this site —
                                    // returning all-zero coverage
                                    // would over-suppress the spot
                                    // mirror's diff fallback. Instead
                                    // signal "no coverage produced"
                                    // by returning None; the spot
                                    // mirror falls back to the diff
                                    // branch.
                                    return None;
                                }
                            }
                        }
                    }
                }
            }
        }
        Some(Self::extract_alpha_as_coverage(&scratch))
    }

    /// Resolve the shading dict's spot-ink list. Returns
    /// `Some(non_empty)` when the shading's `/ColorSpace` is
    /// `/Separation` or a non-process `/DeviceN`, with the tints taken
    /// from the function's `/C0` endpoint (correct for constant
    /// gradients; for varying gradients the C0 tint is the LANE write
    /// the §11.3.3 compose will see — a single tint per ink is the
    /// most the current spot-mirror representation supports).
    ///
    /// Returns `None` when the shading isn't found, has no
    /// `/ColorSpace`, or its CS is a process colour space.
    fn resolve_shading_spot_inks(
        &self,
        name: &str,
        resources: &Object,
        doc: &PdfDocument,
    ) -> Option<Vec<(String, f32)>> {
        // Walk Resources/Shading/<name> the same way render_shading
        // does.
        let res_dict = resources.as_dict()?;
        let shadings_obj = res_dict.get("Shading")?;
        let shadings = doc.resolve_object(shadings_obj).ok()?;
        let shadings_dict = shadings.as_dict()?;
        let sh_obj = shadings_dict.get(name)?;
        let shading = doc.resolve_object(sh_obj).ok()?;
        let shading_dict = shading.as_dict()?;

        // Get /ColorSpace (Name | Array).
        let cs_obj = shading_dict.get("ColorSpace")?;
        let cs_resolved = doc.resolve_object(cs_obj).ok()?;

        // The CS might be a Name pointing into the page Resources
        // ColorSpace dict. Walk it to its array form so
        // `extract_paint_spot_inks` can match against the
        // `/Separation` / `/DeviceN` head.
        let cs_array_object: Object = if let Some(cs_name) = cs_resolved.as_name() {
            let cs_dict_obj = res_dict.get("ColorSpace")?;
            let cs_dict_resolved = doc.resolve_object(cs_dict_obj).ok()?;
            let cs_dict = cs_dict_resolved.as_dict()?;
            let named = cs_dict.get(cs_name)?;
            doc.resolve_object(named).ok()?
        } else {
            cs_resolved
        };

        // Extract the function's /C0 endpoint (used for constant
        // gradients; for Type 2 functions this is the value at
        // /Domain[0]).
        let func_obj = shading_dict.get("Function")?;
        let func_resolved = doc.resolve_object(func_obj).ok()?;
        let func_dict = func_resolved.as_dict()?;
        // Table 39: /C0 defaults to [0.0].
        let c0_components: Vec<f32> = match func_dict.get("C0") {
            Some(c0_obj) => c0_obj
                .as_array()?
                .iter()
                .map(|o| match o {
                    Object::Real(v) => *v as f32,
                    Object::Integer(v) => *v as f32,
                    _ => 0.0,
                })
                .collect(),
            None => vec![0.0],
        };

        // Dispatch through the existing spot-extractor.
        let inks = crate::rendering::sidecar::extract_paint_spot_inks(
            &cs_array_object,
            &c0_components,
            doc,
        );
        if inks.is_empty() {
            None
        } else {
            Some(inks)
        }
    }

    /// Rasterise the coverage for a shading paint (`sh` operator) by
    /// re-running `render_shading` into a fresh transparent scratch
    /// pixmap with [`Self::coverage_only_gs`] (fill_alpha = 1, /Normal
    /// BM). The shading interpolator paints its gradient colour into
    /// the scratch, and the alpha channel records per-pixel coverage
    /// of the gradient geometry intersected with the active clip
    /// (§8.7.4).
    ///
    /// Returns `None` when the sidecar is detection-OFF.
    fn rasterise_shading_coverage(
        &self,
        name: &str,
        transform: Transform,
        gs: &GraphicsState,
        resources: &Object,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Option<Vec<u8>> {
        let sidecar = self.cmyk_sidecar.as_ref()?;
        let (w, h) = sidecar.dims();
        let mut scratch = Pixmap::new(w, h)?;
        let cov_gs = Self::coverage_only_gs(gs);
        let _ =
            self.render_shading(&mut scratch, name, transform, &cov_gs, resources, doc, clip_mask);
        Some(Self::extract_alpha_as_coverage(&scratch))
    }

    /// Coverage-aware compose-first that takes a pre-rasterised path
    /// coverage mask. Used when the CMYK sidecar is allocated so the
    /// "painted region" is identified independent of the snap-vs-dest
    /// diff (which fails when source and backdrop ICC-RGB collide,
    /// producing painted=false at pixels that the path actually
    /// covered). Falls through to the standard
    /// [`Self::apply_cmyk_compose_after_paint`] when the sidecar is
    /// None.
    fn apply_cmyk_compose_after_paint_with_coverage(
        &mut self,
        pixmap: &mut Pixmap,
        snapshot: &[u8],
        coverage: Option<&[u8]>,
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        if self.cmyk_sidecar.is_none() || coverage.is_none() {
            // Fall back to the diff-driven path. Detection-OFF
            // byte-identical behaviour.
            self.apply_cmyk_compose_after_paint(pixmap, snapshot, gs, doc, fill_side);
            return;
        }

        let (sc, sm, sy, sk) = if fill_side {
            match gs.fill_color_cmyk {
                Some(v) => v,
                None => return,
            }
        } else {
            match gs.stroke_color_cmyk {
                Some(v) => v,
                None => return,
            }
        };
        let alpha_g = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let intent = crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent);
        // The output intent's profile, else (in a CMYK blending group with no
        // output intent) the ink model the rasteriser painted with.
        let transform = InkTransform(
            doc.output_intent_cmyk_profile()
                .map(|profile| self.icc_transform_cache.get_or_build(&profile, intent)),
        );
        if transform.0.is_none() && self.cmyk_group_depth == 0 {
            return;
        }
        let coverage = coverage.expect("checked above");
        // The transform above is looked up once per call, not per pixel: the
        // cache key hashes every byte of the ICC profile, and a per-pixel
        // lookup on a full-page transparency fill ran tens of GB of hash work.
        // The diff-driven sibling (`apply_cmyk_compose_after_paint`) does the
        // same.

        // Rows with no coverage are skipped whole (see the diff-driven
        // sibling): the per-pixel scan of the full page after every
        // painting operator is what made an overprinting page slow.
        let row_bytes = (pixmap.width() as usize * 4).max(4);
        let dest = pixmap.data_mut();
        for row in 0..dest.len().div_ceil(row_bytes) {
            let r0 = row * row_bytes;
            let r1 = (r0 + row_bytes).min(dest.len());
            if coverage[r0 / 4..r1 / 4].iter().all(|&c| c == 0) {
                continue;
            }
            for px in (r0 / 4)..(r1 / 4) {
                let off = px * 4;
                let cov = coverage[px];
                if cov == 0 {
                    continue;
                }
                let coverage_frac = cov as f32 / 255.0;
                let c_alpha = (coverage_frac * alpha_g).clamp(0.0, 1.0);

                // Backdrop CMYK from sidecar.
                let plane = self.cmyk_sidecar.as_ref().expect("checked above").cmyk();
                let [dc, dm, dy, dk] =
                    backdrop_ink(&transform, &plane[off..off + 4], &snapshot[off..off + 4]);

                // §11.3.4: the source's colour is the blend of backdrop and
                // source (on their complements), composited at its alpha.
                // Where nothing lies under the paint (an isolated group's
                // clear backdrop), the source shows as it is: the blend is
                // weighted by the backdrop's alpha, (1 - αb)·Cs + αb·B.
                let backdrop_alpha = snapshot.get(off + 3).map_or(1.0, |&a| a as f32 / 255.0);
                let [bc, bm, by, bk] = {
                    // B(Cb, Cs) takes the backdrop's colour, not its ink
                    // premultiplied by its alpha.
                    let blended = crate::rendering::sidecar::blend_cmyk(
                        &gs.blend_mode,
                        unpremultiply_ink([dc, dm, dy, dk], snapshot[off + 3]),
                        [sc, sm, sy, sk],
                    );
                    let source = [sc, sm, sy, sk];
                    let mut out = [0.0f32; 4];
                    for i in 0..4 {
                        out[i] = (1.0 - backdrop_alpha) * source[i] + backdrop_alpha * blended[i];
                    }
                    out
                };
                let mc = c_alpha * bc + (1.0 - c_alpha) * dc;
                let mm = c_alpha * bm + (1.0 - c_alpha) * dm;
                let my = c_alpha * by + (1.0 - c_alpha) * dy;
                let mk = c_alpha * bk + (1.0 - c_alpha) * dk;

                let mc_u8 = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
                let mm_u8 = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
                let my_u8 = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
                let mk_u8 = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;

                // The sidecar holds ink over the paper; the pixel holds
                // colour over what the page has under it (nothing, on a
                // page group painted onto transparency).
                let shown = unpremultiply_ink([mc, mm, my, mk], dest[off + 3]);
                let rgb = transform.convert_cmyk_pixel(
                    (shown[0] * 255.0).round() as u8,
                    (shown[1] * 255.0).round() as u8,
                    (shown[2] * 255.0).round() as u8,
                    (shown[3] * 255.0).round() as u8,
                );

                store_premultiplied_rgb(&mut dest[off..off + 4], rgb);

                // Mirror composed CMYK back to sidecar.
                let plane = self.cmyk_sidecar.as_mut().expect("re-borrow").cmyk_mut();
                plane[off] = mc_u8;
                plane[off + 1] = mm_u8;
                plane[off + 2] = my_u8;
                plane[off + 3] = mk_u8;
            }
        }
    }

    fn apply_cmyk_compose_after_paint(
        &mut self,
        pixmap: &mut Pixmap,
        snapshot: &[u8],
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        let (sc, sm, sy, sk) = if fill_side {
            match gs.fill_color_cmyk {
                Some(v) => v,
                None => return,
            }
        } else {
            match gs.stroke_color_cmyk {
                Some(v) => v,
                None => return,
            }
        };
        let alpha_g = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        // The colour the rasteriser painted the CMYK source in: the output
        // intent's profile when the document has one, else the ink model (a
        // CMYK blending group with no output intent).
        let intent = crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent);
        let transform = doc
            .output_intent_cmyk_profile()
            .map(|profile| self.icc_transform_cache.get_or_build(&profile, intent));
        if transform.is_none() && self.cmyk_group_depth == 0 {
            return;
        }
        let transform = InkTransform(transform);

        // Compute the convert-first source RGB the rasteriser actually
        // wrote into the pixmap. We need this to recover the effective
        // coverage `c·α` from the post-paint pixel:
        //   post = (c·α)·src_rgb_ic + (1 - c·α)·snap_rgb
        // The recovery picks the channel with maximum |snap - src| for
        // numerical stability and skips channels where the difference
        // is below a threshold.
        let src_rgb_ic = {
            let c_u8 = (sc.clamp(0.0, 1.0) * 255.0).round() as u8;
            let m_u8 = (sm.clamp(0.0, 1.0) * 255.0).round() as u8;
            let y_u8 = (sy.clamp(0.0, 1.0) * 255.0).round() as u8;
            let k_u8 = (sk.clamp(0.0, 1.0) * 255.0).round() as u8;
            let rgb = transform.convert_cmyk_pixel(c_u8, m_u8, y_u8, k_u8);
            [
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
            ]
        };

        // Whole rows the paint did not touch are skipped by one slice
        // comparison each — a memcmp — instead of four byte compares per
        // pixel. Under /OP the page is snapshotted and rescanned after
        // every painting operator, so on a 2363x3721 page with a few
        // hundred operators the per-pixel scan alone took seconds.
        let row_bytes = (pixmap.width() as usize * 4).max(4);
        let dest = pixmap.data_mut();
        debug_assert_eq!(dest.len(), snapshot.len());
        for row in 0..dest.len().div_ceil(row_bytes) {
            let r0 = row * row_bytes;
            let r1 = (r0 + row_bytes).min(dest.len());
            if dest[r0..r1] == snapshot[r0..r1] {
                continue;
            }
            for px in (r0 / 4)..(r1 / 4) {
                let off = px * 4;

                // Detect "this pixel was painted": any RGBA byte differs
                // between snapshot and current pixmap.
                let painted = dest[off] != snapshot[off]
                    || dest[off + 1] != snapshot[off + 1]
                    || dest[off + 2] != snapshot[off + 2]
                    || dest[off + 3] != snapshot[off + 3];
                if !painted {
                    continue;
                }

                let snap_r = snapshot[off] as f32 / 255.0;
                let snap_g = snapshot[off + 1] as f32 / 255.0;
                let snap_b = snapshot[off + 2] as f32 / 255.0;
                let post_r = dest[off] as f32 / 255.0;
                let post_g = dest[off + 1] as f32 / 255.0;
                let post_b = dest[off + 2] as f32 / 255.0;

                // Recover effective coverage c·α by inverting the source-
                // over alpha-blend on the channel with maximum |snap -
                // src_rgb_ic| (most numerically stable). Default to the
                // graphics-state alpha when the source RGB matches the
                // snapshot exactly on every channel — in that case the
                // pixel's RGB contribution is zero so any coverage value
                // produces the same result.
                let diffs = [
                    (snap_r - src_rgb_ic[0]).abs(),
                    (snap_g - src_rgb_ic[1]).abs(),
                    (snap_b - src_rgb_ic[2]).abs(),
                ];
                let (max_idx, max_diff) = diffs
                    .iter()
                    .enumerate()
                    .fold((0usize, 0.0_f32), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });

                // Over a backdrop that is not opaque (a page group painted
                // onto transparency, §11.4.7) the colour channels no longer
                // say how much was painted; the change in alpha does.
                let snap_a = snapshot[off + 3] as f32 / 255.0;
                let c_alpha = if snap_a < 1.0 {
                    paint_alpha_over_translucent(snap_a, dest[off + 3] as f32 / 255.0, alpha_g)
                } else if max_diff > 1.0 / 255.0 {
                    let (snap_ch, post_ch, src_ch) = match max_idx {
                        0 => (snap_r, post_r, src_rgb_ic[0]),
                        1 => (snap_g, post_g, src_rgb_ic[1]),
                        _ => (snap_b, post_b, src_rgb_ic[2]),
                    };
                    ((snap_ch - post_ch) / (snap_ch - src_ch)).clamp(0.0, 1.0)
                } else {
                    // Source RGB ≈ snapshot RGB — coverage is moot, but use
                    // the graphics-state alpha as a sensible fallback so a
                    // non-Normal blend mode still gets the right magnitude.
                    alpha_g
                };

                // Backdrop CMYK source. Two paths:
                //
                //  (a) Sidecar plane present — read CMYK quadruple directly
                //      from the page-resident plate buffer. This is the
                //      press-accurate path; under a non-linear ICC the
                //      additive-clamp inversion below is lossy.
                //  (b) No sidecar — fall back to §10.3.4 additive-clamp
                //      inversion of the snapshot RGB. Exact for the
                //      baseline-white backdrop and the additive-clamp
                //      fallback OutputIntent path; bounded-loss when the
                //      backdrop went through a non-linear ICC. Documented
                //      gap, kept for the detection-OFF path.
                let (dc, dm, dy, dk) =
                    if let Some(plane) = self.cmyk_sidecar.as_ref().map(CmykSidecar::cmyk) {
                        let [c, m, y, k] =
                            backdrop_ink(&transform, &plane[off..off + 4], &snapshot[off..off + 4]);
                        (c, m, y, k)
                    } else {
                        // Ink over the paper: a pixel's colour is
                        // premultiplied by its alpha, and the paper shows
                        // through what the pixel leaves clear.
                        (
                            (snap_a - snap_r).max(0.0),
                            (snap_a - snap_g).max(0.0),
                            (snap_a - snap_b).max(0.0),
                            0.0_f32,
                        )
                    };

                // Compose in CMYK source space at effective coverage·alpha.
                // §11.3.4: the source's colour is the blend of backdrop and
                // source (on their complements), composited at its alpha.
                // Where nothing lies under the paint (an isolated group's
                // clear backdrop), the source shows as it is: the blend is
                // weighted by the backdrop's alpha, (1 - αb)·Cs + αb·B.
                let backdrop_alpha = snapshot.get(off + 3).map_or(1.0, |&a| a as f32 / 255.0);
                let [bc, bm, by, bk] = {
                    // B(Cb, Cs) takes the backdrop's colour, not its ink
                    // premultiplied by its alpha.
                    let blended = crate::rendering::sidecar::blend_cmyk(
                        &gs.blend_mode,
                        unpremultiply_ink([dc, dm, dy, dk], snapshot[off + 3]),
                        [sc, sm, sy, sk],
                    );
                    let source = [sc, sm, sy, sk];
                    let mut out = [0.0f32; 4];
                    for i in 0..4 {
                        out[i] = (1.0 - backdrop_alpha) * source[i] + backdrop_alpha * blended[i];
                    }
                    out
                };
                let mc = c_alpha * bc + (1.0 - c_alpha) * dc;
                let mm = c_alpha * bm + (1.0 - c_alpha) * dm;
                let my = c_alpha * by + (1.0 - c_alpha) * dy;
                let mk = c_alpha * bk + (1.0 - c_alpha) * dk;

                // Convert the composed CMYK through the OutputIntent ICC,
                // reusing the loop-hoisted `transform`.
                let mc_u8 = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
                let mm_u8 = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
                let my_u8 = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
                let mk_u8 = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
                let shown = unpremultiply_ink([mc, mm, my, mk], dest[off + 3]);
                let rgb = transform.convert_cmyk_pixel(
                    (shown[0] * 255.0).round() as u8,
                    (shown[1] * 255.0).round() as u8,
                    (shown[2] * 255.0).round() as u8,
                    (shown[3] * 255.0).round() as u8,
                );

                store_premultiplied_rgb(&mut dest[off..off + 4], rgb);
                // Alpha unchanged — the source-over alpha rule is identical
                // in convert-first vs compose-first, so the tiny_skia
                // rasteriser's alpha output is correct as-is.

                // Mirror the composed CMYK into the sidecar so subsequent
                // paints see the press-accurate backdrop. The mirror is
                // bypassed when the sidecar is None (detection-OFF
                // byte-identical path).
                if let Some(plane) = self.cmyk_sidecar.as_mut().map(CmykSidecar::cmyk_mut) {
                    plane[off] = mc_u8;
                    plane[off + 1] = mm_u8;
                    plane[off + 2] = my_u8;
                    plane[off + 3] = mk_u8;
                }
            }
        }
    }

    /// Take a snapshot of `pixmap` when the graphics state has the
    /// overprint parameter active for the targeted side. Used by
    /// [`Self::apply_overprint_after_paint`] to recover the pre-paint
    /// pixel state in the painted region so the §11.7.4.3
    /// CompatibleOverprint blend function can be applied.
    ///
    /// The snapshot fires for every source colour space class
    /// classified by [`source_for_overprint`] — DeviceCMYK direct,
    /// DeviceGray/RGB/CIE/ICCBased process spaces, and
    /// Separation/DeviceN. The per-channel blend function dispatches
    /// on the source class; without the snapshot the painted region
    /// could not be identified for compositing.
    fn overprint_snapshot(
        &self,
        pixmap: &Pixmap,
        gs: &GraphicsState,
        fill_side: bool,
    ) -> Option<Vec<u8>> {
        if source_for_overprint(gs, fill_side, &self.color_spaces).is_some() {
            Some(paint_snapshot(pixmap))
        } else {
            None
        }
    }

    /// Apply §11.7.4 composite overprint correction to the painted
    /// region. For each pixel where the paint contributed (snapshot
    /// differs from the post-paint pixmap), read the *snapshot's* RGB,
    /// invert to CMYK, and per-plate compose with the new paint's CMYK
    /// quadruple under the active OPM rule:
    ///
    ///   - OPM=0 (standard): non-source plates are knocked out to 0
    ///     except where overprint preserves them; for the composite
    ///     preview the simplest implementation honours "non-zero
    ///     source plate replaces dest" and "zero source plate is
    ///     transparent for that plate, dest preserved".
    ///   - OPM=1 (nonzero): zero source components are transparent for
    ///     their plate (dest preserved); non-zero replace dest plate.
    ///
    /// The merged CMYK is converted back to RGB and written to the
    /// destination pixel, replacing the naïve over-paint result.
    /// Coverage-aware overprint correction. Like
    /// [`Self::apply_cmyk_compose_after_paint_with_coverage`] but for
    /// the §11.7.4 plate merge. Reads backdrop CMYK from the sidecar
    /// instead of the additive-clamp inversion of the snapshot RGB.
    /// Falls back to [`Self::apply_overprint_after_paint`] when the
    /// sidecar is None.
    fn apply_overprint_after_paint_with_coverage(
        &mut self,
        pixmap: &mut Pixmap,
        snapshot: &[u8],
        coverage: Option<&[u8]>,
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        if self.cmyk_sidecar.is_none() || coverage.is_none() {
            self.apply_overprint_after_paint(pixmap, snapshot, gs, doc, fill_side);
            return;
        }

        let Some(source) = source_for_overprint(gs, fill_side, &self.color_spaces) else {
            return;
        };
        let opm = gs.overprint_mode;
        let alpha_g = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let (sc, sm, sy, sk) = source.cmyk;
        let coverage = coverage.expect("checked above");

        let icc_path = doc.output_intent_cmyk_profile().is_some();
        let icc_profile = if icc_path {
            doc.output_intent_cmyk_profile()
        } else {
            None
        };
        let icc_intent = if icc_path {
            Some(crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent))
        } else {
            None
        };
        // Hoist the ICC transform once per call rather than once per pixel:
        // the cache key includes `profile.content_hash()` (a SipHash over
        // every byte of the profile blob), so a per-pixel lookup on a
        // full-page overprint fill ran tens of GB of hash work for the
        // same (profile, intent). The sibling diff-driven path hoists the
        // same way.
        let icc_transform = match (icc_profile.as_ref(), icc_intent) {
            (Some(profile), Some(intent)) => {
                Some(self.icc_transform_cache.get_or_build(profile, intent))
            },
            _ => None,
        };

        // Rows with no coverage are skipped whole (see the diff-driven
        // sibling): the per-pixel scan of the full page after every
        // painting operator is what made an overprinting page slow.
        let row_bytes = (pixmap.width() as usize * 4).max(4);
        let dest = pixmap.data_mut();
        for row in 0..dest.len().div_ceil(row_bytes) {
            let r0 = row * row_bytes;
            let r1 = (r0 + row_bytes).min(dest.len());
            if coverage[r0 / 4..r1 / 4].iter().all(|&c| c == 0) {
                continue;
            }
            for px in (r0 / 4)..(r1 / 4) {
                let off = px * 4;
                let cov = coverage[px];
                if cov == 0 {
                    continue;
                }
                // Effective alpha for this pixel — §11.3.3's α'.
                let c_alpha = ((cov as f32 / 255.0) * alpha_g).clamp(0.0, 1.0);
                // How much of the pixel the page had painted before this
                // paint: less than all of it on a page group painted onto
                // transparency (§11.4.7).
                let backdrop_alpha = snapshot.get(off + 3).map_or(1.0, |&a| a as f32 / 255.0);

                // Backdrop CMYK from sidecar.
                let plane = self.cmyk_sidecar.as_ref().expect("checked above").cmyk();
                let dc = plane[off] as f32 / 255.0;
                let dm = plane[off + 1] as f32 / 255.0;
                let dy = plane[off + 2] as f32 / 255.0;
                let dk_existing = plane[off + 3] as f32 / 255.0;

                // §11.7.4.3 per-channel CompatibleOverprint composed with α.
                let a_b = backdrop_alpha;
                let mc = overprint_channel_over(source.class, sc, dc, a_b, opm, c_alpha);
                let mm = overprint_channel_over(source.class, sm, dm, a_b, opm, c_alpha);
                let my = overprint_channel_over(source.class, sy, dy, a_b, opm, c_alpha);
                let mk = overprint_channel_over(source.class, sk, dk_existing, a_b, opm, c_alpha);

                // The sidecar holds ink over the paper; the pixel holds
                // colour over what the page has under it.
                let [pc, pm, py, pk] = unpremultiply_ink([mc, mm, my, mk], dest[off + 3]);
                let (r_byte, g_byte, b_byte) = if let Some(transform) = icc_transform.as_ref() {
                    let rgb = transform.convert_cmyk_pixel(
                        (pc * 255.0).round() as u8,
                        (pm * 255.0).round() as u8,
                        (py * 255.0).round() as u8,
                        (pk * 255.0).round() as u8,
                    );
                    (rgb[0], rgb[1], rgb[2])
                } else {
                    let (rr, rg, rb) = cmyk_to_rgb(pc, pm, py, pk);
                    (
                        (rr * 255.0).round().clamp(0.0, 255.0) as u8,
                        (rg * 255.0).round().clamp(0.0, 255.0) as u8,
                        (rb * 255.0).round().clamp(0.0, 255.0) as u8,
                    )
                };

                store_premultiplied_rgb(&mut dest[off..off + 4], [r_byte, g_byte, b_byte]);

                // Mirror merged CMYK into sidecar.
                let plane = self.cmyk_sidecar.as_mut().expect("re-borrow").cmyk_mut();
                plane[off] = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
                plane[off + 1] = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
                plane[off + 2] = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
                plane[off + 3] = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        let _ = snapshot;
    }

    /// Snapshot the pixmap when the sidecar is active AND the current
    /// paint is an RGB-source paint (DeviceRGB / DeviceGray / CalGray /
    /// RGB ICCBased — i.e. `fill_color_cmyk` is None on the active
    /// side). ISO 32000-1 §11.3.4 defines the §11.3.3 blend / composite
    /// computation that operates inside a single colour space; the
    /// "ONE blend space" mandate itself is §11.4.5.1's `/Group /CS`
    /// definition. On a CMYK OutputIntents page the group blend space
    /// IS CMYK (§11.4.5.1 default for a page-level transparency group
    /// derived from the document's OutputIntent), so an RGB-source
    /// paint must be converted to CMYK at paint-resolution time and
    /// mirrored into the sidecar. The companion helper
    /// [`Self::mirror_rgb_paint_into_sidecar`] runs the conversion +
    /// per-pixel composition.
    fn cmyk_sidecar_snapshot_for_rgb_paint(
        &self,
        pixmap: &Pixmap,
        gs: &GraphicsState,
        fill_side: bool,
    ) -> Option<Vec<u8>> {
        self.cmyk_sidecar.as_ref()?;
        let has_cmyk = if fill_side {
            gs.fill_color_cmyk.is_some()
        } else {
            gs.stroke_color_cmyk.is_some()
        };
        if has_cmyk {
            // The CMYK mirror path handles this paint; the RGB mirror
            // must NOT double-touch the sidecar.
            return None;
        }
        Some(paint_snapshot(pixmap))
    }

    /// Convert the active side's RGB colour to a CMYK quadruple using
    /// the document's OutputIntent CMYK profile when available, or the
    /// §10.3.4 inverse `(C, M, Y) = (1-R, 1-G, 1-B)` with `K = 0`
    /// fallback when the active backend has no CMYK output path. The
    /// fallback loses ink-coverage information in the K plane —
    /// documented behaviour, observable only when the destination
    /// press carries non-zero K under the converted RGB region.
    fn resolve_rgb_paint_to_cmyk(
        &mut self,
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) -> (f32, f32, f32, f32) {
        // A spot colorant paints its own plate alone (§11.7.3): under a
        // Separation or DeviceN paint of spot inks the process plates are
        // knocked out, not inked with the alternate's RGB separated.
        let spots = if fill_side {
            &gs.fill_spot_inks
        } else {
            &gs.stroke_spot_inks
        };
        if !spots.is_empty() {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let (r, g, b) = if fill_side {
            gs.fill_color_rgb
        } else {
            gs.stroke_color_rgb
        };
        if let Some(cmyk) =
            device_rgb_to_process_by_state((r, g, b), gs, doc, &self.icc_transform_cache)
        {
            return cmyk;
        }
        // With no profile to separate through, §10.3.4: c, m, y are the
        // complements of r, g, b, with the nominal black generation and
        // undercolour removal on their minimum. A document that declares
        // /OutputIntents but whose profile could not be read asked for a
        // press conversion this cannot honour; that is said once.
        if doc.has_output_intents_declaration() && !self.k_zero_warning_emitted {
            log::warn!(
                "rgb→cmyk fallback (the nominal §10.3.4 separation) fired while the \
                 document declares /OutputIntents: the profile lookup returned \
                 None (likely an unparseable /DestOutputProfile stream)."
            );
            self.k_zero_warning_emitted = true;
        }
        // §10.3.4 with the nominal black generation and undercolour removal.
        crate::content::graphics_state::separate_rgb((r, g, b), None, None)
    }

    /// Mirror an RGB-source paint into the CMYK sidecar via §11.3.4 +
    /// §11.4.5.1 blend-space conversion (§11.4.5.1 defines the group's
    /// /CS as the single blend colour space; §11.3.4 is the per-pixel
    /// compositing computation that runs inside it). Diff-driven
    /// variant for paints with no pre-rasterised coverage; the
    /// with-coverage variant is the hot path under transparency.
    fn mirror_rgb_paint_into_sidecar(
        &mut self,
        pixmap: &Pixmap,
        snapshot: &[u8],
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        if self.cmyk_sidecar.is_none() {
            return;
        }
        let has_cmyk = if fill_side {
            gs.fill_color_cmyk.is_some()
        } else {
            gs.stroke_color_cmyk.is_some()
        };
        if has_cmyk {
            return;
        }
        // Skip overprint paints — overprint is meaningful only on
        // process-channel CMYK sources per §11.7.4.3 Table 149, and
        // the RGB source has no plate assignment to merge.
        let overprint = if fill_side {
            gs.fill_overprint
        } else {
            gs.stroke_overprint
        };
        if overprint {
            return;
        }

        let alpha = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let (sc, sm, sy, sk) = self.resolve_rgb_paint_to_cmyk(gs, doc, fill_side);

        let post = pixmap.data();
        let plane = match self.cmyk_sidecar.as_mut() {
            Some(s) => s.cmyk_mut(),
            None => return,
        };
        debug_assert_eq!(post.len(), snapshot.len());
        debug_assert_eq!(post.len(), plane.len());

        for px in 0..(post.len() / 4) {
            let off = px * 4;
            let painted = post[off] != snapshot[off]
                || post[off + 1] != snapshot[off + 1]
                || post[off + 2] != snapshot[off + 2]
                || post[off + 3] != snapshot[off + 3];
            if !painted {
                continue;
            }
            // Effective coverage from the alpha-channel delta. For
            // opaque RGB paints the post-alpha is 255 against any
            // backdrop, so coverage = 1. For transparent paints we
            // bound via the alpha; the visible pixmap diff carries
            // alpha edge contributions, but for the §11.3.4 +
            // §11.4.5.1 sidecar mirror the conservative choice is to
            // mirror at the paint's nominal alpha — over-mirroring at
            // an AA-edge pixel still produces a smoothly-graded CMYK
            // backdrop and the next paint's coverage mask defines the
            // final composite.
            let eff = alpha.clamp(0.0, 1.0);
            let dc = plane[off] as f32 / 255.0;
            let dm = plane[off + 1] as f32 / 255.0;
            let dy = plane[off + 2] as f32 / 255.0;
            let dk = plane[off + 3] as f32 / 255.0;
            let mc = eff * sc + (1.0 - eff) * dc;
            let mm = eff * sm + (1.0 - eff) * dm;
            let my = eff * sy + (1.0 - eff) * dy;
            let mk = eff * sk + (1.0 - eff) * dk;
            plane[off] = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 1] = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 2] = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 3] = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    /// Coverage-aware mirror of RGB-source paints into the CMYK
    /// sidecar. Pattern matches [`Self::mirror_cmyk_paint_into_sidecar_with_coverage`].
    fn mirror_rgb_paint_into_sidecar_with_coverage(
        &mut self,
        pixmap: &Pixmap,
        snapshot: &[u8],
        coverage: Option<&[u8]>,
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        if self.cmyk_sidecar.is_none() || coverage.is_none() {
            self.mirror_rgb_paint_into_sidecar(pixmap, snapshot, gs, doc, fill_side);
            return;
        }
        let has_cmyk = if fill_side {
            gs.fill_color_cmyk.is_some()
        } else {
            gs.stroke_color_cmyk.is_some()
        };
        if has_cmyk {
            return;
        }
        let overprint = if fill_side {
            gs.fill_overprint
        } else {
            gs.stroke_overprint
        };
        if overprint {
            return;
        }
        let alpha = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let (sc, sm, sy, sk) = self.resolve_rgb_paint_to_cmyk(gs, doc, fill_side);

        let coverage = coverage.expect("checked above");
        let plane = self
            .cmyk_sidecar
            .as_mut()
            .expect("checked above")
            .cmyk_mut();
        for px in 0..(plane.len() / 4) {
            let cov = coverage[px];
            if cov == 0 {
                continue;
            }
            // Effective alpha at this pixel = path coverage · paint alpha.
            let eff = (cov as f32 / 255.0) * alpha.clamp(0.0, 1.0);
            let off = px * 4;
            let dc = plane[off] as f32 / 255.0;
            let dm = plane[off + 1] as f32 / 255.0;
            let dy = plane[off + 2] as f32 / 255.0;
            let dk = plane[off + 3] as f32 / 255.0;
            let mc = eff * sc + (1.0 - eff) * dc;
            let mm = eff * sm + (1.0 - eff) * dm;
            let my = eff * sy + (1.0 - eff) * dy;
            let mk = eff * sk + (1.0 - eff) * dk;
            plane[off] = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 1] = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 2] = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 3] = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        let _ = snapshot;
    }

    /// Coverage-aware mirror of opaque CMYK paints into the sidecar.
    /// Like [`Self::mirror_cmyk_paint_into_sidecar`] but uses the
    /// pre-rasterised coverage instead of the snap-vs-dest diff.
    fn mirror_cmyk_paint_into_sidecar_with_coverage(
        &mut self,
        pixmap: &Pixmap,
        snapshot: &[u8],
        coverage: Option<&[u8]>,
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        if self.cmyk_sidecar.is_none() || coverage.is_none() {
            self.mirror_cmyk_paint_into_sidecar(pixmap, snapshot, gs, doc, fill_side);
            return;
        }

        let (sc, sm, sy, sk) = if fill_side {
            match gs.fill_color_cmyk {
                Some(v) => v,
                None => return,
            }
        } else {
            match gs.stroke_color_cmyk {
                Some(v) => v,
                None => return,
            }
        };
        // Skip when the paint is transparent or overprint — those
        // paths handle the sidecar update themselves.
        let alpha = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let overprint = if fill_side {
            gs.fill_overprint
        } else {
            gs.stroke_overprint
        };
        let transparent = alpha < 1.0 || gs.blend_mode != "Normal" || gs.smask.is_some();
        if transparent || overprint {
            return;
        }

        let coverage = coverage.expect("checked above");
        let plane = self
            .cmyk_sidecar
            .as_mut()
            .expect("checked above")
            .cmyk_mut();
        for px in 0..(plane.len() / 4) {
            let cov = coverage[px];
            if cov == 0 {
                continue;
            }
            let cov_f = cov as f32 / 255.0;
            let off = px * 4;
            let dc = plane[off] as f32 / 255.0;
            let dm = plane[off + 1] as f32 / 255.0;
            let dy = plane[off + 2] as f32 / 255.0;
            let dk = plane[off + 3] as f32 / 255.0;
            let mc = cov_f * sc + (1.0 - cov_f) * dc;
            let mm = cov_f * sm + (1.0 - cov_f) * dm;
            let my = cov_f * sy + (1.0 - cov_f) * dy;
            let mk = cov_f * sk + (1.0 - cov_f) * dk;
            plane[off] = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 1] = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 2] = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
            plane[off + 3] = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        let _ = snapshot;
        let _ = doc;
    }

    /// Predicate: should the spot-lane mirror fire for the current paint?
    ///
    /// Returns `true` when:
    /// 1. The sidecar is allocated (page declares transparency / overprint
    ///    AND a CMYK OutputIntent is present).
    /// 2. The active side declares spot inks via `gs.fill_spot_inks` /
    ///    `gs.stroke_spot_inks` (populated by SetFillColorN /
    ///    SetStrokeColorN when the colour space is /Separation or
    ///    /DeviceN per ISO 32000-1 §8.6.6.4 / §8.6.6.5).
    /// 3. At least one of those inks has a corresponding plane in
    ///    `sidecar.spot_names()`. An ink with no plane is the §8.6.6.3
    ///    "device has no plate for this colorant" branch — the
    ///    alternate colour space's CMYK decomposition lands on the
    ///    process plane via the existing CMYK mirror, so there is no
    ///    spot-lane work for this paint.
    fn spot_paint_active(&self, gs: &GraphicsState, fill_side: bool) -> bool {
        let Some(sidecar) = self.cmyk_sidecar.as_ref() else {
            return false;
        };
        let inks = if fill_side {
            &gs.fill_spot_inks
        } else {
            &gs.stroke_spot_inks
        };
        if inks.is_empty() {
            return false;
        }
        inks.iter()
            .any(|(name, _)| sidecar.spot_index(name).is_some())
    }

    /// Apply per-pixel spot lane composition for the most recent paint.
    ///
    /// Composition follows ISO 32000-1 §11.3.3 (basic compositing
    /// formula) + §11.7.4.2 (per-lane BM dispatch). For each active
    /// source spot ink whose plane exists on the page:
    ///
    /// 1. Classify the requested `gs.blend_mode` via
    ///    [`BlendModeClass::from_name`]. The §11.6.3 unknown-name
    ///    fallback keeps unrecognised modes on the /Normal path.
    /// 2. Read the spot's per-lane dispatch
    ///    ([`BlendModeClass::spot_dispatch`]) — for
    ///    [`SpotBlendDispatch::SubstituteNormal`] the §11.7.4.2 rule
    ///    forces /Normal on the spot lane regardless of the requested
    ///    mode.
    /// 3. Compose the new tint per pixel:
    ///    `t_r = (1 - α') · t_b + α' · B(t_b, t_s)` where
    ///    `α' = coverage · gs_alpha`, `t_b` is the backdrop tint,
    ///    `t_s` is the source tint, and `B(·, ·)` is the dispatched
    ///    blend function. §11.3.4: the formulas operate on additive
    ///    components, so a subtractive tint is complemented before the
    ///    function and the result complemented back (otherwise Multiply
    ///    and Screen, Darken and Lighten, ColorDodge and ColorBurn trade
    ///    places on ink).
    ///
    /// Spot inks active on the source but with no plane in the sidecar
    /// (device does not carry the colorant per §8.6.6.3) are silently
    /// skipped — the composite RGB pixmap already received the
    /// alternate-CS approximation through the rasteriser.
    ///
    /// Other spot inks (in `sidecar.spot_names()` but NOT in the
    /// source's `gs.fill_spot_inks` / `gs.stroke_spot_inks`) are NOT
    /// touched. Per §11.7.3, every paint conceptually hits every
    /// component; for unsourced components the spec assigns "additive
    /// 1.0 / subtractive 0.0". Under /Normal: result = source 0.0
    /// composed against backdrop t_b gives `(1 - α') · t_b + α' · 0 =
    /// (1 - α') · t_b` — which for opaque paints `(α' = 1)` would
    /// ERASE the backdrop. Per §11.7.4.3 CompatibleOverprint, when
    /// overprint is enabled the spec instead preserves the backdrop on
    /// unsourced channels (B(c_b, c_s) = c_b). We adopt the
    /// overprint-preserving semantics unconditionally for unsourced
    /// spot lanes: real-world PDFs that target spot inks almost always
    /// expect "paint only what I said to paint" (the CompatibleOverprint
    /// behaviour), and the erase-on-unsourced policy under /Normal
    /// without overprint produces visually wrong output that no
    /// prepress workflow desires. This is pinned as
    /// [`HONEST_GAP_SPOT_LANE_UNSOURCED_PRESERVE_BACKDROP`] in the
    /// probes.
    fn mirror_spot_paint_into_sidecar_with_coverage(
        &mut self,
        pixmap: &Pixmap,
        snapshot: &[u8],
        coverage: Option<&[u8]>,
        gs: &GraphicsState,
        fill_side: bool,
    ) {
        if !self.spot_paint_active(gs, fill_side) {
            return;
        }

        let source_inks: Vec<(String, f32)> = if fill_side {
            gs.fill_spot_inks.clone()
        } else {
            gs.stroke_spot_inks.clone()
        };
        let gs_alpha = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };

        // §11.7.4.2 dispatch: classify the requested BM once.
        let class = crate::rendering::sidecar::BlendModeClass::from_name(&gs.blend_mode);
        // Per §11.7.4.2 the spot lane either uses the requested BM
        // unchanged, or substitutes /Normal. SubstituteNormal returns
        // "Normal" so the separable_blend helper takes the c_s path
        // identically.
        let effective_bm: &str = match class.spot_dispatch() {
            crate::rendering::sidecar::SpotBlendDispatch::UseRequested => gs.blend_mode.as_str(),
            crate::rendering::sidecar::SpotBlendDispatch::SubstituteNormal => "Normal",
        };

        // Build a coverage source. Two shapes:
        // * `coverage`: pre-rasterised path coverage from the path-paint
        //   helpers (`rasterise_fill_coverage` / `rasterise_stroke_coverage`).
        //   Bytes are 0..255 effective coverage per pixel.
        // * `None`: paint sites that don't have a separate rasteriser
        //   call (FillStroke combos, text, shading, Do). Fall back to a
        //   snapshot-vs-post diff: any pixel that changed is treated as
        //   "fully painted" (coverage = 255). This loses partial-coverage
        //   fidelity at AA edges; interior pixels are byte-exact.
        let post = pixmap.data();
        let computed_coverage: Vec<u8>;
        let cov_slice: &[u8] = if let Some(c) = coverage {
            c
        } else {
            debug_assert_eq!(post.len(), snapshot.len());
            computed_coverage = (0..post.len() / 4)
                .map(|px| {
                    let off = px * 4;
                    let changed = post[off] != snapshot[off]
                        || post[off + 1] != snapshot[off + 1]
                        || post[off + 2] != snapshot[off + 2]
                        || post[off + 3] != snapshot[off + 3];
                    if changed {
                        255
                    } else {
                        0
                    }
                })
                .collect();
            &computed_coverage
        };

        let sidecar = match self.cmyk_sidecar.as_mut() {
            Some(s) => s,
            None => return,
        };

        for (name, tint) in source_inks {
            // §8.6.6.3: ink not in the device's plate set → no spot
            // lane to write. The composite RGB pixmap already carries
            // the alternate-CS approximation.
            let Some(idx) = sidecar.spot_index(&name) else {
                continue;
            };
            let Some(plane) = sidecar.spot_plane_mut(idx) else {
                continue;
            };
            // The `tint` value is the operator's component for this
            // colorant — already subtractive per §8.6.6.4 / §8.6.6.5.
            let c_s = tint.clamp(0.0, 1.0);
            debug_assert_eq!(plane.len(), cov_slice.len());

            for (px, cov) in cov_slice.iter().enumerate() {
                let cov = *cov;
                if cov == 0 {
                    continue;
                }
                // Effective coverage·alpha — §11.3.3's α_s.
                let alpha = (cov as f32 / 255.0) * gs_alpha;
                let alpha = alpha.clamp(0.0, 1.0);
                let t_b = plane[px] as f32 / 255.0;
                // §11.3.4: a subtractive component is complemented before
                // the blend function and the result complemented back.
                let blended = 1.0
                    - crate::rendering::sidecar::separable_blend(
                        effective_bm,
                        1.0 - t_b,
                        1.0 - c_s,
                    );
                let t_r = (1.0 - alpha) * t_b + alpha * blended;
                plane[px] = (t_r.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }

    /// Apply ISO 32000-1 §11.7.4.3 CompatibleOverprint to every painted
    /// pixel.
    ///
    /// The §11.7.4.3 blend function `B(c_b, c_s)` returns a subtractive
    /// tint per Table 149, dispatched on source colour space × OP × OPM:
    ///
    /// |Source CS                            |Component          |OP=true OPM=0|OP=true OPM=1                |
    /// |-------------------------------------|-------------------|-------------|-----------------------------|
    /// |DeviceCMYK direct                    |C, M, Y, K         |c_s          |c_s if c_s≠0 else c_b        |
    /// |DeviceCMYK direct                    |Process not in CMYK|c_s          |c_s                          |
    /// |DeviceCMYK direct                    |Spot               |c_b          |c_b                          |
    /// |Any other process CS (e.g. DeviceGray|Process            |c_s          |c_s                          |
    /// |  DeviceRGB, ICCBased, DeviceCMYK    |Spot               |c_b          |c_b                          |
    /// |  via sampled image)                 |                   |             |                             |
    /// |Separation / DeviceN                 |Process            |c_b          |c_b                          |
    /// |                                     |Named spot         |c_s          |c_s                          |
    /// |                                     |Unnamed spot       |c_b          |c_b                          |
    ///
    /// The OPM=1 zero-source-preserve rule is specific to row 1
    /// (DeviceCMYK directly specified). §11.7.4.5 makes this explicit:
    /// "Nonzero overprint mode shall apply only to painting operations
    /// that use the current colour in the graphics state when the
    /// current colour space is DeviceCMYK".
    ///
    /// Each painted pixel composes per §11.3.3 as
    /// `c_r = α · B(c_b, c_s) + (1 − α) · c_b`, where α is the effective
    /// shape×opacity at the pixel. This helper recovers α from the
    /// snapshot-vs-post-paint diff like the coverage-less compose path
    /// does; the coverage-aware variant
    /// ([`Self::apply_overprint_after_paint_with_coverage`]) reads α
    /// directly from the path coverage mask + `gs` alpha.
    ///
    /// The process lanes (CMYK) are written to the sidecar plane and
    /// converted to RGB via the OutputIntent ICC (falling back to the
    /// additive-clamp `cmyk_to_rgb` round-trip when no profile is
    /// available). Spot lanes are handled separately by
    /// [`Self::mirror_spot_paint_into_sidecar_with_coverage`] — for
    /// Separation / DeviceN sources the named spot lane carries c_s; for
    /// all other source classes the spot lane is preserved (no write),
    /// matching Table 149's spot row.
    fn apply_overprint_after_paint(
        &mut self,
        pixmap: &mut Pixmap,
        snapshot: &[u8],
        gs: &GraphicsState,
        doc: &PdfDocument,
        fill_side: bool,
    ) {
        let Some(source) = source_for_overprint(gs, fill_side, &self.color_spaces) else {
            return;
        };
        // §11.7.3: a Separation or DeviceN source may address the device's
        // process colorants "as if they were spot colours" only when the group
        // inherits the output device's native colour space. Otherwise "the
        // Separation or DeviceN colour space shall be converted to its
        // alternate colour space", and §11.7.4.3 NOTE 2 then reads that
        // alternate as the current colour space for Table 149 — the "any
        // process colour space" row, `B = c_s`.
        //
        // With no CMYK sidecar the composite pixmap IS the group colour space,
        // and it is RGB, so the rasteriser has already written the correct
        // alternate-space colour and there is nothing left to compose. Applying
        // Table 149 row 3 here instead preserves the backdrop on all four
        // process lanes with no spot lane in existence to receive `c_s`, which
        // erases the paint outright: two scholarly pages painting body text in
        // `[/Separation /Black <ICCBased N=3> …]` under `/OP true /op true
        // /OPM 1` rendered blank, at coverage 0.00009 and 0.00286, where MuPDF,
        // pdfium, poppler and Ghostscript all paint them.
        //
        // **`OtherProcess` bails out too, and for a stronger reason (see below.)**
        //
        // §8.6.7 (`pdf.md:12088`), one sentence: "If overprinting is not
        // supported, the value of the overprint parameter shall be ignored."
        // An RGB composite raster produces no physical separations, so it does
        // not support overprinting, so `/OP true` must change nothing on it.
        //
        // Without this, `0 g` under `/OP true` was converted to CMYK
        // (`k = 1 - g`), composed with `B = c_s`, and written back through
        // `cmyk_to_rgb` — whose corner table is a **measured ink table**, not
        // the naive complement. `src/color/mod.rs` has a doctest on it:
        // `cmyk_to_rgb(0,0,0,1) == [0x23,0x1F,0x20]`. So black became
        // `#231F20` and `0 0 0 rg` became `(54,54,57)`, for every fill, stroke
        // and glyph on any page that set `/OP` or `/op` — not merely where a
        // backdrop needed plate merging.
        //
        // `DeviceCmykDirect` is deliberately still composed: its colour has to
        // go through `cmyk_to_rgb` regardless, because that *is* its colour, so
        // there is no round-trip to avoid. The separations surface keeps every
        // class — it produces real plates, overprinting *is* supported there,
        // and `tests/test_separation_compatible_overprint.rs` pins that surface
        // byte-exact through `render_separations`.
        if self.cmyk_sidecar.is_none()
            && matches!(
                source.class,
                SourceCsClass::SeparationOrDeviceN | SourceCsClass::OtherProcess
            )
        {
            return;
        }
        let opm = gs.overprint_mode;
        let alpha_g = if fill_side {
            gs.fill_alpha
        } else {
            gs.stroke_alpha
        };
        let (sc, sm, sy, sk) = source.cmyk;
        // ICC path active when the CMYK sidecar plane is present AND an
        // OutputIntent CMYK profile is available. The merged CMYK then
        // runs through the ICC; otherwise the additive-clamp
        // `cmyk_to_rgb` round-trip stays in place.
        let icc_path = self.cmyk_sidecar.is_some() && doc.output_intent_cmyk_profile().is_some();
        let icc_profile = if icc_path {
            doc.output_intent_cmyk_profile()
        } else {
            None
        };
        let icc_intent = if icc_path {
            Some(crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent))
        } else {
            None
        };
        // Hoist the ICC transform out of the per-pixel loop. The cache
        // key includes `profile.content_hash()` (SipHash over every
        // byte of the ICC profile blob); a per-pixel lookup re-hashed
        // hundreds of KB on every painted pixel.
        let icc_transform = match (icc_profile.as_ref(), icc_intent) {
            (Some(profile), Some(intent)) => {
                Some(self.icc_transform_cache.get_or_build(profile, intent))
            },
            _ => None,
        };

        // Pre-compute the convert-first source RGB the rasteriser
        // actually wrote. Used to invert the source-over alpha blend
        // and recover effective coverage·alpha per pixel. Mirrors the
        // `apply_cmyk_compose_after_paint` recovery for byte-identity
        // with the compose-first path.
        let src_rgb_ic = if let Some(transform) = icc_transform.as_ref() {
            let c_u8 = (sc.clamp(0.0, 1.0) * 255.0).round() as u8;
            let m_u8 = (sm.clamp(0.0, 1.0) * 255.0).round() as u8;
            let y_u8 = (sy.clamp(0.0, 1.0) * 255.0).round() as u8;
            let k_u8 = (sk.clamp(0.0, 1.0) * 255.0).round() as u8;
            let rgb = transform.convert_cmyk_pixel(c_u8, m_u8, y_u8, k_u8);
            [
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
            ]
        } else {
            let (r, g, b) = cmyk_to_rgb(sc, sm, sy, sk);
            [r, g, b]
        };

        // Whole rows the paint did not touch are skipped by one slice
        // comparison each — a memcmp — instead of four byte compares per
        // pixel. Under /OP the page is snapshotted and rescanned after
        // every painting operator, so on a 2363x3721 page with a few
        // hundred operators the per-pixel scan alone took seconds.
        let row_bytes = (pixmap.width() as usize * 4).max(4);
        let dest = pixmap.data_mut();
        debug_assert_eq!(dest.len(), snapshot.len());
        for row in 0..dest.len().div_ceil(row_bytes) {
            let r0 = row * row_bytes;
            let r1 = (r0 + row_bytes).min(dest.len());
            if dest[r0..r1] == snapshot[r0..r1] {
                continue;
            }
            for px in (r0 / 4)..(r1 / 4) {
                let off = px * 4;

                // Detect "this pixel was painted": any RGBA byte differs
                // between snapshot and current pixmap. Coverage-aware AA
                // pixels are detected too.
                let painted = dest[off] != snapshot[off]
                    || dest[off + 1] != snapshot[off + 1]
                    || dest[off + 2] != snapshot[off + 2]
                    || dest[off + 3] != snapshot[off + 3];
                if !painted {
                    continue;
                }

                // Recover effective coverage·alpha from the source-over
                // alpha blend on the most-stable channel — same shape as
                // apply_cmyk_compose_after_paint.
                let snap_r = snapshot[off] as f32 / 255.0;
                let snap_g = snapshot[off + 1] as f32 / 255.0;
                let snap_b = snapshot[off + 2] as f32 / 255.0;
                let post_r = dest[off] as f32 / 255.0;
                let post_g = dest[off + 1] as f32 / 255.0;
                let post_b = dest[off + 2] as f32 / 255.0;
                let diffs = [
                    (snap_r - src_rgb_ic[0]).abs(),
                    (snap_g - src_rgb_ic[1]).abs(),
                    (snap_b - src_rgb_ic[2]).abs(),
                ];
                let (max_idx, max_diff) = diffs
                    .iter()
                    .enumerate()
                    .fold((0usize, 0.0_f32), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
                // Over a backdrop that is not opaque (a page group painted
                // onto transparency, §11.4.7) the change in alpha, not the
                // colour channels, says how much was painted.
                let backdrop_alpha = snapshot[off + 3] as f32 / 255.0;
                let c_alpha = if backdrop_alpha < 1.0 {
                    paint_alpha_over_translucent(
                        backdrop_alpha,
                        dest[off + 3] as f32 / 255.0,
                        alpha_g,
                    )
                } else if max_diff > 1.0 / 255.0 {
                    let (snap_ch, post_ch, src_ch) = match max_idx {
                        0 => (snap_r, post_r, src_rgb_ic[0]),
                        1 => (snap_g, post_g, src_rgb_ic[1]),
                        _ => (snap_b, post_b, src_rgb_ic[2]),
                    };
                    ((snap_ch - post_ch) / (snap_ch - src_ch)).clamp(0.0, 1.0)
                } else {
                    // Source RGB ≈ snapshot RGB — coverage is moot. Use the
                    // graphics-state alpha as a sensible fallback.
                    alpha_g
                };

                // Backdrop CMYK from sidecar; additive-clamp fallback when
                // the sidecar is None.
                let (dc, dm, dy, dk_existing) =
                    if let Some(plane) = self.cmyk_sidecar.as_ref().map(CmykSidecar::cmyk) {
                        (
                            plane[off] as f32 / 255.0,
                            plane[off + 1] as f32 / 255.0,
                            plane[off + 2] as f32 / 255.0,
                            plane[off + 3] as f32 / 255.0,
                        )
                    } else {
                        // Ink over the paper: a pixel's colour is
                        // premultiplied by its alpha, and the paper shows
                        // through what the pixel leaves clear.
                        (
                            (backdrop_alpha - snap_r).max(0.0),
                            (backdrop_alpha - snap_g).max(0.0),
                            (backdrop_alpha - snap_b).max(0.0),
                            0.0_f32,
                        )
                    };

                // Per-channel §11.7.4.3 CompatibleOverprint blend function,
                // then §11.3.3 composition with effective alpha.
                let a_b = backdrop_alpha;
                let mc = overprint_channel_over(source.class, sc, dc, a_b, opm, c_alpha);
                let mm = overprint_channel_over(source.class, sm, dm, a_b, opm, c_alpha);
                let my = overprint_channel_over(source.class, sy, dy, a_b, opm, c_alpha);
                let mk = overprint_channel_over(source.class, sk, dk_existing, a_b, opm, c_alpha);

                // CMYK → RGB conversion. ICC path for the press-accurate
                // case; additive-clamp `cmyk_to_rgb` for the fallback.
                let [pc, pm, py, pk] = unpremultiply_ink([mc, mm, my, mk], dest[off + 3]);
                let (r_byte, g_byte, b_byte) = if let Some(transform) = icc_transform.as_ref() {
                    let rgb = transform.convert_cmyk_pixel(
                        (pc * 255.0).round() as u8,
                        (pm * 255.0).round() as u8,
                        (py * 255.0).round() as u8,
                        (pk * 255.0).round() as u8,
                    );
                    (rgb[0], rgb[1], rgb[2])
                } else {
                    let (rr, rg, rb) = cmyk_to_rgb(pc, pm, py, pk);
                    (
                        (rr * 255.0).round().clamp(0.0, 255.0) as u8,
                        (rg * 255.0).round().clamp(0.0, 255.0) as u8,
                        (rb * 255.0).round().clamp(0.0, 255.0) as u8,
                    )
                };

                // Keep the painted pixel's alpha (post-paint alpha already
                // accounts for the paint's contribution); overwrite the
                // colour with the per-channel composed value, premultiplied.
                store_premultiplied_rgb(&mut dest[off..off + 4], [r_byte, g_byte, b_byte]);

                // Mirror the composed CMYK into the sidecar so subsequent
                // paints see the post-overprint backdrop.
                if let Some(plane) = self.cmyk_sidecar.as_mut().map(CmykSidecar::cmyk_mut) {
                    plane[off] = (mc.clamp(0.0, 1.0) * 255.0).round() as u8;
                    plane[off + 1] = (mm.clamp(0.0, 1.0) * 255.0).round() as u8;
                    plane[off + 2] = (my.clamp(0.0, 1.0) * 255.0).round() as u8;
                    plane[off + 3] = (mk.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
    }

    /// Modulate the destination pixmap's painted contribution by the
    /// soft mask declared on `gs`. The mask is rendered once per call
    /// from the referenced Form XObject; on rendering failure the
    /// snapshot is restored (the paint is suppressed entirely — safer
    /// than leaving the unmodulated paint, which would mis-render
    /// content the author intended to hide).
    ///
    /// Per ISO 32000-1:2008 §11.4.7, for each pixel:
    ///
    /// - `S=Alpha`: `mask_value = form_pixmap.alpha[px]`
    /// - `S=Luminosity`: `mask_value = 0.30 R + 0.59 G + 0.11 B` of form_pixmap
    ///
    /// Optional `/TR` transfer is evaluated on the mask value before
    /// modulation. The destination pixel is updated as a linear blend
    /// between `snapshot` and `pixmap` weighted by the mask:
    /// `dest = mask * pixmap + (1 - mask) * snapshot`.
    fn apply_smask_after_paint(
        &mut self,
        pixmap: &mut Pixmap,
        snapshot: &[u8],
        spot_snapshot: Option<&[u8]>,
        gs: &GraphicsState,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        base_transform: Transform,
    ) -> Result<()> {
        let smask = match gs.smask.as_ref() {
            Some(s) => s.clone(),
            None => return Ok(()),
        };

        // Defend against adversarial cyclic /SMask /G chains: the form
        // referenced by /G can itself declare /SMask on its own
        // content, re-entering this materialisation path. Without a
        // cap recursion is unbounded. At the cap the paint is left
        // unmodulated (the pre-paint snapshot is NOT restored — the
        // caller's paint stays visible) and the recursion unwinds.
        if self.smask_depth >= MAX_SMASK_DEPTH {
            report_skipped(format!(
                "SMask materialisation reached MAX_SMASK_DEPTH={}; \
                 likely cyclic /SMask /G chain. Skipping further \
                 modulation on this paint.",
                MAX_SMASK_DEPTH
            ));
            return Ok(());
        }
        self.smask_depth += 1;
        let result = self.apply_smask_after_paint_inner(
            pixmap,
            snapshot,
            spot_snapshot,
            &smask,
            doc,
            page_num,
            resources,
            base_transform,
        );
        self.smask_depth -= 1;
        result
    }

    fn apply_smask_after_paint_inner(
        &mut self,
        pixmap: &mut Pixmap,
        snapshot: &[u8],
        spot_snapshot: Option<&[u8]>,
        smask: &crate::content::graphics_state::SoftMaskForm,
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        base_transform: Transform,
    ) -> Result<()> {
        // Render the Form XObject into a fresh pixmap. The pixmap
        // starts fully transparent for /S /Alpha (the spec default
        // backdrop is the black point, which projects to alpha=0).
        // For /S /Luminosity the optional /BC backdrop pre-fills with
        // the declared colour; absent /BC the spec default is the
        // colour space's black point (also fills with zeros).
        let w = pixmap.width();
        let h = pixmap.height();
        let needs_spot_lanes = spot_snapshot.is_some() && self.cmyk_sidecar.is_some();
        // Where this paint landed. The pre-fill of a /BC backdrop and the
        // composite below only read those pixels.
        let paint_bounds = if needs_spot_lanes || snapshot.len() != pixmap.data().len() {
            Some([0, 0, w as usize, h as usize])
        } else {
            touched_bounds(pixmap.data(), snapshot, w as usize, h as usize)
        };
        // §11.6.5.2: the mask is fixed when `gs` sets it, by its group and the
        // CTM then, so every paint under it reads the same mask. A page keeps
        // each mask it renders; a paint inside the bounds the mask was filled
        // over reads it as it is, and a paint outside them has it rendered
        // once more over the whole page, which every later paint reads.
        let same_mask = |m: &KeptSoftMask| {
            m.form_ref == smask.form_ref
                && m.subtype == smask.subtype
                && m.backdrop == smask.backdrop
                && m.transfer == smask.transfer
                && m.ctm_at_gs == smask.ctm_at_gs
                && m.base_transform == base_transform
                && m.size == (w, h)
                && m.smask_depth == self.smask_depth
                && m.fallback_resources.as_ref().is_none_or(|f| f == resources)
                && m.color_spaces == self.color_spaces
                && m.fonts.len() == self.fonts.len()
                && self
                    .fonts
                    .iter()
                    .all(|(k, f)| m.fonts.get(k).is_some_and(|g| Arc::ptr_eq(f, g)))
        };
        let covers = |m: &KeptSoftMask| match (m.filled, paint_bounds) {
            (None, _) => true,
            (Some(_), None) => true,
            (Some([fx0, fy0, fx1, fy1]), Some([x0, y0, x1, y1])) => {
                fx0 <= x0 && fy0 <= y0 && x1 <= fx1 && y1 <= fy1
            },
        };
        // A Type 3 glyph's colours and alphas seed every stream drawn inside it,
        // the mask's group included; masks there are not kept.
        let in_glyph = self.type3_depth > 0
            || self.type3_alpha.is_some()
            || self.type3_blend.is_some()
            || self.type3_fill_lock.is_some();
        let kept = if in_glyph {
            None
        } else {
            self.soft_masks_seen.iter().position(same_mask)
        };
        let reused = kept.filter(|&k| covers(&self.soft_masks_seen[k])).map(|k| {
            let m = &self.soft_masks_seen[k];
            (Arc::clone(&m.mask), m.painted_nothing)
        });
        // A mask kept for an earlier paint that does not cover this one is
        // rendered again over the whole page.
        let fill_whole_page = kept.is_some();
        let (mask_store, painted_nothing) = if let Some(found) = reused {
            found
        } else {
            let fonts_kept = self.fonts.clone();
            crate::work::add(crate::work::Work::SoftMaskRenders, 1);
            let mut mask_pixmap = match Pixmap::new(w, h) {
                Some(p) => p,
                None => {
                    // Allocation failed — restore the snapshot to avoid
                    // emitting an unmasked paint.
                    pixmap.data_mut().copy_from_slice(snapshot);
                    return Ok(());
                },
            };

            // Resolve the Form XObject. We load it before the /BC pre-fill
            // so the pre-fill can consult the Form's /Group /CS for
            // 5+ component DeviceN backdrops (the n=1/3/4 device-family
            // cases don't need the Group CS — array length disambiguates).
            let form_obj = match doc.load_object(smask.form_ref) {
                Ok(o) => o,
                Err(_) => {
                    pixmap.data_mut().copy_from_slice(snapshot);
                    return Ok(());
                },
            };

            let (form_dict, form_data) = match &form_obj {
                Object::Stream { dict, .. } => {
                    // Decode through the encryption layer if present, the
                    // same way render_form_xobject does at the main
                    // dispatch site (page_renderer:2320).
                    let data = doc.decode_stream_with_encryption(&form_obj, smask.form_ref)?;
                    (dict.clone(), data)
                },
                _ => {
                    pixmap.data_mut().copy_from_slice(snapshot);
                    return Ok(());
                },
            };

            // Whether the modulation below will visit every pixel. Without spot
            // lanes it skips the pixels the paint did not touch (see the skip in
            // the blend loop), and the mask is never read there.

            // For /S /Luminosity, pre-fill with the /BC backdrop if
            // present. The backdrop is in the Group colour space:
            //  - n=1   → /DeviceGray
            //  - n=3   → /DeviceRGB
            //  - n=4   → /DeviceCMYK
            //  - n>=5  → /DeviceN (or /NChannel) declared on the Form's
            //           /Group /CS. Evaluating an /DeviceN backdrop
            //           requires walking the Group /CS tint transform
            //           and projecting the alternate-space colour through
            //           the same path the renderer uses for /Separation /
            //           /DeviceN paints. The helper below handles that.
            if smask.subtype == crate::content::graphics_state::SoftMaskSubtype::Luminosity {
                // Table 144: /BC defaults to the colour space's initial value,
                // black, and the backdrop is opaque either way (§11.6.5.2); an
                // empty list reads as that black below.
                let default_black: Vec<f32> = Vec::new();
                {
                    let bc = smask.backdrop.as_ref().unwrap_or(&default_black);
                    // Table 144: /BC is a colour in the group's /CS. Resolved
                    // through the colour pipeline like any fill in that space, a
                    // Lab or CalRGB backdrop is not read as RGB by its count.
                    // Without a /CS, or with a /BC whose arity is not that
                    // space's, the count names the device space as before.
                    let group_cs = form_dict
                        .get("Group")
                        .and_then(|g| doc.resolve_object(g).ok())
                        .and_then(|g| g.as_dict().and_then(|d| d.get("CS")).cloned())
                        .map(|cs| doc.resolve_object(&cs).unwrap_or(cs));
                    let in_group_space = group_cs
                        .filter(|cs| colour_space_arity(cs, doc) == Some(bc.len()))
                        .and_then(|cs| {
                            self.pipeline_resolve_components(doc, &self.color_spaces, &cs, bc, 1.0)
                        });
                    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let (r, g, b) = match in_group_space {
                        Some((r, g, b, _)) => (byte(r), byte(g), byte(b)),
                        None => match bc.len() {
                            1 => {
                                let v = (bc[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                                (v, v, v)
                            },
                            3 => (
                                (bc[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (bc[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                                (bc[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                            ),
                            4 => {
                                let (rf, gf, bf) = cmyk_to_rgb(bc[0], bc[1], bc[2], bc[3]);
                                (
                                    (rf * 255.0).round() as u8,
                                    (gf * 255.0).round() as u8,
                                    (bf * 255.0).round() as u8,
                                )
                            },
                            n if n >= 5 => {
                                // §11.6.5.2 Table 144 + §8.6.6.5: when the
                                // Form group declares DeviceN / NChannel as
                                // its /CS, /BC carries n tints. Evaluate the
                                // group's tint transform on the BC tints and
                                // project the resulting alternate-space colour
                                // to RGB. Falls to (0, 0, 0) (the spec's
                                // black-point default) if the group's CS is
                                // not a recognised DeviceN.
                                evaluate_devicen_bc_to_rgb(&form_dict, bc, doc).unwrap_or((0, 0, 0))
                            },
                            _ => (0, 0, 0),
                        },
                    };
                    // The backdrop is written only where the modulation
                    // will read it. Without spot lanes the blend loop skips every
                    // pixel whose destination still equals the pre-paint snapshot,
                    // so the mask value there — backdrop, group paint, or the
                    // zeros the pixmap started with — is never consulted, and
                    // filling it is a full-canvas walk per masked paint that
                    // changes nothing. The region the paint touched is found from
                    // the same comparison the blend loop makes, so the two agree
                    // by construction. With spot lanes the blend visits every
                    // pixel and the full pre-fill stands.
                    let bounds = if fill_whole_page {
                        Some([0, 0, w as usize, h as usize])
                    } else {
                        paint_bounds
                    };
                    let data = mask_pixmap.data_mut();
                    let mut filled = 0usize;
                    if let Some([x0, y0, x1, y1]) = bounds {
                        let row = w as usize;
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let off = (y * row + x) * 4;
                                data[off] = r;
                                data[off + 1] = g;
                                data[off + 2] = b;
                                data[off + 3] = 255;
                            }
                        }
                        filled = (y1 - y0) * (x1 - x0);
                    }
                    #[cfg(test)]
                    SMASK_BACKDROP_PIXELS_SKIPPED.fetch_add(
                        ((w * h) as usize - filled) as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    #[cfg(not(test))]
                    let _ = filled;
                }
            }

            let form_resources_obj = form_dict
                .get("Resources")
                .and_then(|r| doc.resolve_object(r).ok())
                .unwrap_or_else(|| resources.clone());

            // Render the form using the page's base transform: §11.6.5.2
            // mandates the mask be evaluated in the device space in effect
            // at the host paint, which carries both the DPI scale and the
            // PDF→device y-flip. Using `Transform::identity()` here would
            // leave the mask at PDF user-space (72 dpi, y-up) — mis-scaled
            // and y-flipped relative to the pixmap whenever DPI ≠ 72.
            // The form's /Matrix is still composed on top of `base_transform`
            // by `render_form_xobject`, so the mask remains positioned by
            // its own matrix within the page-aligned device frame.
            // A Luminosity group that paints nothing carries no luminosity to
            // derive a mask from. Read literally, §11.6.5.2 still produces a mask
            // here — the group leaves the backdrop untouched, and Table 144
            // defaults /BC to "the colour space's initial value, representing
            // black", whose luminosity is 0 — so the mask would be 0 everywhere
            // and the masked content would vanish.
            //
            // Every reference engine disagrees, and not by computing a different
            // value: they discard the mask. Removing the /SMask entry from one
            // such file and re-rendering gives MuPDF byte-identical output
            // (ink 0.15986, mean 244.91/242.05/240.46 either way). pdfium,
            // poppler and Ghostscript all paint it too.
            //
            // It is also the only reading that fits the file: the page embeds a
            // 918x427 photograph with its own nearly-opaque /SMask, and the
            // group that would erase it is the two bytes `q Q`. A producer that
            // wanted the picture invisible would not have embedded it.
            //
            // So: render the group, and if it painted nothing, drop the mask.
            // The test is behavioural rather than syntactic so that a group whose
            // operators draw only invisible things is caught too. A group that
            // paints something genuinely dark still masks — that is the feature
            // working, and this deliberately does not touch it.
            let backdrop = mask_pixmap.data().to_vec();
            // §11.6.5.2 (`docs/spec/pdf.md`:23908): "The mask's coordinate system
            // shall be defined by concatenating the transformation matrix specified
            // by the Matrix entry in the transparency group's form dictionary ...
            // with the current transformation matrix at the moment the soft mask is
            // established in the graphics state with the gs operator."
            //
            // `base_transform` supplies the device frame — the DPI scale, the
            // PDF→device y-flip and any /Rotate — and is necessary but is only half
            // the rule. The CTM recorded when `gs` ran supplies the other half.
            // Dropping it left the mask at un-transformed user space: on a page
            // that is one `sh` of a constant colour masked by a luminosity ramp
            // established between a rotation `cm` and a flip `cm`, the mask
            // landed clear of the strip it was meant to cover and met it only in
            // a thin slice.
            //
            // It is the CTM *at `gs`*, not at this paint: a mask is established
            // once and may then modulate paints under any number of further `cm`
            // operators, which must not move it.
            let mask_transform = combine_transforms(base_transform, &smask.ctm_at_gs);
            // The mask is a group of its own (§11.6.5.2): its content is no ink
            // of the page, and a CMYK group it sits in does not composite it.
            let outer_sidecar = self.cmyk_sidecar.take();
            let outer_cmyk_depth = std::mem::replace(&mut self.cmyk_group_depth, 0);
            let _ = self.render_form_xobject(
                &mut mask_pixmap,
                &form_dict,
                &form_data,
                None,
                mask_transform,
                doc,
                page_num,
                &form_resources_obj,
                // A soft-mask group is evaluated in its own initial state
                // (§11.6.5.2), not the state that set the /SMask — so neither the
                // invoking graphics state nor the clip in force at the `gs` applies.
                None,
                None,
            );
            self.cmyk_sidecar = outer_sidecar;
            self.cmyk_group_depth = outer_cmyk_depth;
            // Only when the file gave no /BC. An explicit backdrop is a
            // deliberate statement about what the mask should be outside the
            // group's own marks, and §11.6.5.2 says the group is composited
            // against it, so a producer that wrote one meant it even if the group
            // paints nothing. This rule is for the *default* black backdrop, which
            // the producer never chose.
            // The default backdrop is opaque black (Table 144), so a surface left
            // exactly at it either saw nothing painted or saw paint that came out
            // black (white in Multiply over black). Only a transparent surface
            // tells the two apart; the group is rendered on one in that case
            // alone, and only for an outermost mask (`smask_depth` is 1 while one
            // is evaluated), so the extra render is at most one per mask painted
            // on the page and never compounds through nested masks.
            let painted_nothing = !self.options.strict_soft_masks
                && smask.backdrop.is_none()
                && mask_pixmap.data() == backdrop.as_slice()
                && match Pixmap::new(w, h).filter(|_| self.smask_depth == 1) {
                    Some(mut probe) => {
                        self.smask_depth += 1;
                        let _ = self.render_form_xobject(
                            &mut probe,
                            &form_dict,
                            &form_data,
                            None,
                            mask_transform,
                            doc,
                            page_num,
                            &form_resources_obj,
                            None,
                            None,
                        );
                        self.smask_depth -= 1;
                        probe.data().iter().all(|&b| b == 0)
                    },
                    // Inside another mask's evaluation, or out of memory: read the
                    // surface as it stands, as before the default backdrop.
                    None => true,
                };
            if painted_nothing && !self.empty_smask_reported {
                self.empty_smask_reported = true;
                doc.push_structured_warning(crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                    page: Some(page_num),
                    message: "a luminosity soft mask whose group paints nothing is discarded and \
                              its content drawn unmasked, as the reference renderers do; §11.6.5.2 \
                              would hide it (RenderOptions::strict_soft_masks applies it)"
                        .to_string(),
                    spec_section: Some("11.6.5.2"),
                });
            }
            if painted_nothing {
                log::debug!(
                    "luminosity soft-mask group painted nothing; discarding the mask \
                     (as common viewers do, departing from a literal reading of \
                     ISO 32000-1 11.6.5.2)"
                );
            }
            // Filled only over this paint's bounds, unless the pre-fill covered
            // the page (a Luminosity mask with no paint seen is filled nowhere).
            let luminosity =
                smask.subtype == crate::content::graphics_state::SoftMaskSubtype::Luminosity;
            let filled = if luminosity && !fill_whole_page {
                Some(paint_bounds.unwrap_or([0, 0, 0, 0]))
            } else {
                None
            };
            let mask = Arc::new(mask_pixmap.take());
            let fallback_resources =
                (!form_dict.contains_key("Resources")).then(|| resources.clone());
            let entry = KeptSoftMask {
                form_ref: smask.form_ref,
                subtype: smask.subtype,
                backdrop: smask.backdrop.clone(),
                transfer: smask.transfer.clone(),
                ctm_at_gs: smask.ctm_at_gs,
                base_transform,
                size: (w, h),
                color_spaces: self.color_spaces.clone(),
                fonts: fonts_kept,
                fallback_resources,
                smask_depth: self.smask_depth,
                filled,
                painted_nothing,
                mask: Arc::clone(&mask),
            };
            let bytes = entry.mask.len();
            match kept {
                Some(k) => {
                    self.soft_mask_bytes_held =
                        self.soft_mask_bytes_held - self.soft_masks_seen[k].mask.len() + bytes;
                    self.soft_masks_seen[k] = entry;
                },
                None if !in_glyph
                    && self.soft_masks_seen.len() < MAX_KEPT_SOFT_MASKS
                    && self.soft_mask_bytes_held + bytes <= MAX_KEPT_SOFT_MASK_BYTES =>
                {
                    self.soft_mask_bytes_held += bytes;
                    self.soft_masks_seen.push(entry);
                },
                None => {},
            }
            (mask, painted_nothing)
        };
        if painted_nothing {
            return Ok(());
        }

        // Resolve /TR transfer function once. The audit fixture uses
        // a Type-2 power function (`N=2` squares the input); the
        // helper below covers Type 2 and falls through to identity
        // for unsupported types. PDF spec §11.4.7 requires identity
        // as the default when /TR is absent.
        let transfer = smask
            .transfer
            .as_ref()
            .and_then(|tr_obj| doc.resolve_object(tr_obj).ok())
            .and_then(|resolved| parse_transfer_function(doc, &resolved));

        // Apply the mask: pixmap = mask * pixmap + (1 - mask) * snapshot.
        let mask_data = mask_store.as_slice();
        let dest = pixmap.data_mut();
        debug_assert_eq!(mask_data.len(), dest.len());
        debug_assert_eq!(snapshot.len(), dest.len());

        // §11.3.3 + §11.7.3: the SMask alpha is a single shape/opacity
        // value per pixel that applies to BOTH process and spot colour
        // components. Compute the per-pixel mask alpha once, then
        // attenuate the visible pixmap (RGB+α) AND, when the sidecar
        // is allocated, every spot lane against its pre-mirror
        // snapshot.
        let pixel_count = dest.len() / 4;

        // The spot lanes are the only consumer of `mask_alpha` beyond
        // this loop, and they exist only when the CMYK sidecar is allocated.
        // Without it, a pixel the paint never touched needs no work at all —
        // see the skip below — and the vector need not be built.
        let mut mask_alpha: Vec<f32> =
            Vec::with_capacity(if needs_spot_lanes { pixel_count } else { 0 });
        for px in 0..pixel_count {
            let off = px * 4;

            // **The paint did not reach this pixel, so the blend is the
            // identity — exactly, not approximately.**
            //
            // The modulation is `dest = m * dest + (1 - m) * snapshot`, and
            // `snapshot` is the pre-paint state. Where the paint changed
            // nothing, `dest == snapshot`, and the expression collapses to
            // `dest` for every value of `m`: no tolerance, no rounding, no
            // dependence on the mask. So the mask value need not be computed
            // and the four channels need not be written.
            //
            // This is why the cost was O(canvas) rather than O(shape) — the
            // two loops ran over the whole surface on every Fill and Stroke
            // executed under an ExtGState `/SMask`, and PowerPoint decomposes
            // one soft-edge effect into dozens of stacked masked fills: 20 on
            // one measured page, 39 on another, at 81-90% of total wall clock.
            //
            // Guarded on `needs_spot_lanes` because a spot lane can carry a
            // value the RGB channels do not, so "RGB unchanged" is not
            // evidence the lane is unchanged. With a sidecar allocated the
            // full-canvas path stands, which also keeps the separation
            // renderer's output bit-identical.
            if !needs_spot_lanes && dest[off..off + 4] == snapshot[off..off + 4] {
                #[cfg(test)]
                SMASK_PIXELS_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }

            let mut m = match smask.subtype {
                crate::content::graphics_state::SoftMaskSubtype::Alpha => {
                    mask_data[off + 3] as f32 / 255.0
                },
                crate::content::graphics_state::SoftMaskSubtype::Luminosity => {
                    let r = mask_data[off] as f32 / 255.0;
                    let g = mask_data[off + 1] as f32 / 255.0;
                    let b = mask_data[off + 2] as f32 / 255.0;
                    0.30 * r + 0.59 * g + 0.11 * b
                },
            };

            if let Some(ref tf) = transfer {
                m = tf.eval(m).clamp(0.0, 1.0);
            }
            if needs_spot_lanes {
                mask_alpha.push(m);
            }

            let inv_m = 1.0 - m;
            for c in 0..4 {
                let painted = dest[off + c] as f32;
                let backed = snapshot[off + c] as f32;
                let blended = m * painted + inv_m * backed;
                dest[off + c] = blended.clamp(0.0, 255.0).round() as u8;
            }
        }

        // Spot lanes: apply the same SMask alpha attenuation to every
        // spot plane against its pre-mirror snapshot. Per §11.7.3, the
        // soft mask's alpha modulates the spot lane the same way it
        // modulates process channels — a single (shape, opacity) per
        // pixel applies to every lane class. Skipping this step (or
        // applying the SMask only to the pixmap) leaves the spot lanes
        // composed at α=1 while the visible pixmap is attenuated, so
        // the press plate output would over-deposit ink relative to
        // the visible composite by exactly the SMask attenuation
        // factor.
        if let (Some(pre_spots), Some(sidecar)) = (spot_snapshot, self.cmyk_sidecar.as_mut()) {
            let spots = sidecar.spots_all_mut();
            // The snapshot length tracks the page's spot plane count.
            // If the sidecar's plane count changed mid-paint (it
            // doesn't — fixed at page setup) the comparison would be
            // unsafe; debug-assert it stays in sync.
            debug_assert_eq!(spots.len(), pre_spots.len());
            let plane_size = pixel_count;
            let plane_count = spots.len() / plane_size;
            for plane_idx in 0..plane_count {
                let base = plane_idx * plane_size;
                for px in 0..plane_size {
                    let m = mask_alpha[px];
                    let inv_m = 1.0 - m;
                    let post = spots[base + px] as f32;
                    let pre = pre_spots[base + px] as f32;
                    let blended = m * post + inv_m * pre;
                    spots[base + px] = blended.clamp(0.0, 255.0).round() as u8;
                }
            }
        }

        Ok(())
    }

    /// Render a knockout transparency group per ISO 32000-1:2008 §11.4.6.
    ///
    /// The group's initial backdrop is `pixmap` on entry. Each painted
    /// element composites against that backdrop (not against earlier
    /// elements in the group), and later elements override earlier ones
    /// in overlap regions.
    ///
    /// One pass over the operators, in the state they build up: before each
    /// painting operator the pixels the previous element painted are set back
    /// to the backdrop, and after it the pixels that now differ from the
    /// backdrop, within the element's device bounds, are taken into the
    /// group's result. A path element costs the area of its device box; a
    /// text, image, form or shading element, whose bounds are not computed,
    /// costs the whole raster.
    #[allow(clippy::too_many_arguments)]
    fn execute_knockout_group(
        &mut self,
        pixmap: &mut Pixmap,
        base_transform: Transform,
        operators: &[Operator],
        doc: &PdfDocument,
        page_num: usize,
        resources: &Object,
        clip: Option<&tiny_skia::Mask>,
        inherited: Option<&GraphicsState>,
    ) -> Result<()> {
        let mut pass = KnockoutPass::new(pixmap, self.cmyk_sidecar.as_ref());
        let executed = self.execute_operators_hooked(
            pixmap,
            base_transform,
            operators,
            doc,
            page_num,
            resources,
            clip.cloned().map(Arc::new),
            inherited,
            Some(&mut pass),
        );
        match &executed {
            Ok(()) => pass.finish(pixmap, self.cmyk_sidecar.as_mut()),
            Err(_) => pass.abandon(pixmap, self.cmyk_sidecar.as_mut()),
        }
        executed
    }

    /// Apply extended graphics state parameters.
    #[allow(dead_code)]
    fn apply_ext_g_state(
        &self,
        gs: &mut GraphicsState,
        dict_name: &str,
        resources: &Object,
        doc: &PdfDocument,
    ) -> Result<()> {
        // Retained as a thin wrapper for any external caller; the operator
        // loop in `execute_operators` uses the cached fast path via
        // `parse_ext_g_state` instead.
        let parsed = parse_ext_g_state(dict_name, resources, doc).unwrap_or_default();
        parsed.apply(gs);
        Ok(())
    }

    /// Render annotations for a page.
    /// Paint the document's erase regions white, after all content.
    ///
    /// Reads `PdfDocument::erase_regions` — the extraction-time filter — not
    /// `DocumentEditor::erase_regions`, which is a *different field with the
    /// same name* consumed destructively at save. The collision between those
    /// two is the whole defect, so which one is meant has to be said out loud.
    fn apply_erase_regions(
        &mut self,
        pixmap: &mut Pixmap,
        transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
    ) {
        let regions = {
            let guard = match doc.erase_regions.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            match guard.get(&page_num) {
                Some(r) if !r.is_empty() => r.clone(),
                _ => return,
            }
        };

        let mut paint = tiny_skia::Paint::default();
        paint.set_color(Color::WHITE);
        paint.anti_alias = false;

        for r in &regions {
            let mut pb = PathBuilder::new();
            pb.push_rect(
                tiny_skia::Rect::from_xywh(r.x, r.y, r.width, r.height)
                    .unwrap_or(tiny_skia::Rect::from_xywh(0.0, 0.0, 0.0, 0.0).unwrap()),
            );
            if let Some(path) = pb.finish() {
                pixmap.fill_path(&path, &paint, tiny_skia::FillRule::Winding, transform, None);
            }
        }
    }

    fn render_annotations(
        &mut self,
        pixmap: &mut Pixmap,
        base_transform: Transform,
        doc: &PdfDocument,
        page_num: usize,
    ) -> Result<()> {
        let annotations = doc.get_annotations(page_num)?;
        let need_appearances = doc.acroform_needs_appearances();
        // Reuse the per-render snapshot so we don't deep-clone the HashSet here.
        let excluded_snapshot: Option<Arc<HashSet<String>>> = self.excluded_layers_snapshot.clone();
        for annot in annotations {
            // Per ISO 32000-1 §12.5.2, an annotation dict may carry an /OC
            // entry referencing the OCG/OCMD the annotation belongs to. Skip
            // the annotation entirely if its layer is excluded.
            if let Some(ref excluded_layers) = excluded_snapshot {
                if let Some(oc_obj) = annot.raw_dict.as_ref().and_then(|d| d.get("OC")) {
                    if crate::optional_content::annotation_is_excluded(oc_obj, doc, excluded_layers)
                    {
                        continue;
                    }
                }
            }
            // ISO 32000-1 §12.5.3 Table 165: Hidden, NoView, Print and
            // Invisible decide whether the annotation is displayed or printed.
            use crate::annotation_types::{AnnotationFlags, Presentation};
            let presentation = match self.options.intent {
                RenderIntent::Display => Presentation::Display,
                RenderIntent::Print => Presentation::Print,
            };
            if !annot.flags.shows(annot.subtype.as_deref(), presentation) {
                continue;
            }
            // §13.6.6, Table 313: a 3D markup is shown only while its view
            // is the current view of its 3D annotation. A page render shows
            // every 3D annotation inactive, by its appearance, so no view is
            // current.
            if annot.markup_3d.is_some() {
                continue;
            }
            // Table 165, NoRotate: the appearance does not turn with the
            // page; §12.5.6.4 makes it implicit for a Text annotation.
            let no_rotate = annot.flags.contains(AnnotationFlags::NO_ROTATE)
                || annot.subtype.as_deref() == Some("Text");
            // Table 218: with /NeedAppearances true the reader constructs the
            // appearance of each widget, so the file's /AP of a text or choice
            // field is not what the page shows (§12.7.3.3). Its value is drawn
            // instead; an empty value shows nothing. A value that cannot be
            // drawn in its font (reported) keeps the file's appearance. A
            // button's states are drawings of the file's own and stay.
            if need_appearances {
                if let Some(dict) = annot.raw_dict.as_ref() {
                    let resolve = |o: &Object| doc.resolve_object(o).ok();
                    if super::annotation_appearance::is_variable_text_widget(dict, &resolve) {
                        if self.render_synthesised_appearance(
                            pixmap,
                            dict,
                            doc,
                            page_num,
                            base_transform,
                        )? || !super::annotation_appearance::has_text_to_show(dict, &resolve)
                        {
                            continue;
                        }
                    }
                }
            }
            // A variable-text widget whose /AP holds no normal appearance is
            // drawn from its value, as one with no /AP is (§12.7.3.3): an /AP
            // with no usable /N draws nothing of its own.
            if let Some(dict) = annot.raw_dict.as_ref() {
                let resolve = |o: &Object| doc.resolve_object(o).ok();
                if dict.contains_key("AP")
                    && super::annotation_appearance::is_variable_text_widget(dict, &resolve)
                    && !super::annotation_appearance::has_normal_appearance(dict, &resolve)
                {
                    self.render_synthesised_appearance(
                        pixmap,
                        dict,
                        doc,
                        page_num,
                        base_transform,
                    )?;
                    continue;
                }
            }
            // Check if annotation has an appearance stream (/AP)
            if let Some(ap_obj) = annot.raw_dict.as_ref().and_then(|d| d.get("AP")) {
                let ap_stream_obj = doc.resolve_object(ap_obj)?;

                // ISO 32000-1 §12.5.5: /N is the normal appearance; /D and /R
                // show only under pointer press or hover, so an /AP without /N
                // draws nothing in a static render.
                if let Object::Dictionary(ap_dict) = ap_stream_obj {
                    if let Some(n_entry) = ap_dict.get("N") {
                        let n_stream_obj = doc.resolve_object(n_entry)?;
                        // §12.5.5: an appearance entry is either a stream or a
                        // *subdictionary of appearance states*, and when it is
                        // the latter /AS names the one to use — that is the
                        // specification's own checkbox example. Requiring a
                        // stream rejected the subdictionary outright, so every
                        // checkbox and radio button in every AcroForm rendered
                        // blank while `Annotation::appearance_state` was parsed
                        // and never read anywhere in the renderer.
                        let (n_entry, n_stream_obj) = match &n_stream_obj {
                            Object::Dictionary(states) => {
                                // With no /AS, or an /AS naming no member, the
                                // clause blesses displaying nothing.
                                let Some(state) = annot.appearance_state.as_deref() else {
                                    log::debug!(
                                        "Annotation /AP /N is a state subdictionary but the \
                                         annotation has no /AS; drawing nothing"
                                    );
                                    continue;
                                };
                                let Some(selected) = states.get(state) else {
                                    log::debug!(
                                        "Annotation /AS /{state} names no member of the /AP /N \
                                         state subdictionary; drawing nothing"
                                    );
                                    continue;
                                };
                                (selected.clone(), doc.resolve_object(selected)?)
                            },
                            _ => (n_entry.clone(), n_stream_obj.clone()),
                        };
                        let n_entry = &n_entry;
                        if let Object::Stream { ref dict, .. } = n_stream_obj {
                            // §7.3.10: /BBox and /Matrix may be indirect;
                            // the fit and the clip read them direct.
                            let dict = &with_direct_geometry(dict, doc);
                            let ap_data = if let Some(r) = n_entry.as_reference() {
                                doc.decode_stream_with_encryption(&n_stream_obj, r)?
                            } else {
                                n_stream_obj.decode_stream_data()?
                            };

                            if let Some(rect) = annot.rect {
                                // §12.5.6.22: a watermark with /FixedPrint is
                                // fitted to its rectangle moved to the origin,
                                // transformed and offset, not to /Rect.
                                let rect = annot
                                    .raw_dict
                                    .as_ref()
                                    .filter(|_| annot.subtype.as_deref() == Some("Watermark"))
                                    .and_then(|d| {
                                        let media = doc.get_page_media_box(page_num).ok()?;
                                        watermark_fixed_print_rect(d, &rect, media, doc)
                                    })
                                    .unwrap_or(rect);
                                // §12.5.5: the appearance's transformed /BBox
                                // is fitted to /Rect. Without the fit an
                                // appearance declaring `/BBox [0 0 512 543]`
                                // for a 93x98 pt annotation painted at its own
                                // scale, covering a fifth of the page where
                                // every reference renderer paints 1.5%.
                                // NoRotate pins the rectangle's upper-left
                                // corner where the page puts it and draws the
                                // appearance upright from there (§12.5.3).
                                let page_transform = if no_rotate {
                                    unrotated_about(base_transform, rect[0] as f32, rect[3] as f32)
                                } else {
                                    base_transform
                                };
                                let annot_transform = match appearance_fit_matrix(dict, &rect) {
                                    AppearanceFit::Fit(a) => page_transform.pre_concat(a),
                                    // A zero-area /BBox shows nothing: Table 95
                                    // makes the box a clip, so there is nothing
                                    // to paint, and there is no scale to compute
                                    // either. Falling through to the translate
                                    // below painted it at its natural scale,
                                    // which for a full-page appearance covered
                                    // the whole page — the same failure the fit
                                    // exists to prevent, reached the other way.
                                    AppearanceFit::Degenerate => continue,
                                    AppearanceFit::Unknown => {
                                        page_transform.pre_translate(rect[0] as f32, rect[1] as f32)
                                    },
                                };

                                let old_fonts = self.fonts.clone();
                                let old_cs = self.color_spaces.clone();
                                if let Some(res) = dict.get("Resources") {
                                    if let Ok(res_obj) = doc.resolve_object(res) {
                                        self.load_resources(doc, &res_obj)?;
                                    }
                                }

                                // With the fit in place the form's own
                                // /BBox clip is meaningful again (§8.10.2
                                // step (c)); without it the clip would be
                                // measured in the wrong coordinate system.
                                self.render_form_xobject_scoped(
                                    pixmap,
                                    &dict,
                                    &ap_data,
                                    None,
                                    annot_transform,
                                    doc,
                                    page_num,
                                    &Object::Dictionary(std::collections::HashMap::new()),
                                    // Clip the appearance to its own /BBox.
                                    // Table 95: those boundaries "shall be
                                    // used to clip the form XObject", and with
                                    // the fit above placing the box exactly,
                                    // the clip is well defined.
                                    //
                                    // It was previously withheld because
                                    // §12.5.5 scales the BBox to fill /Rect, so
                                    // a border stroked *on* the boundary is
                                    // half outside by construction — widget
                                    // appearances routinely do exactly that
                                    // (`1 w 0 G 0 0 149.9998 22 re S` inside a
                                    // /BBox [0 0 150 22]) — and clipping at the
                                    // edge halved the stroke, rendering a black
                                    // border pale where MuPDF, poppler and
                                    // Ghostscript draw it solid. The pad below
                                    // is what that comment asked for.
                                    true,
                                    appearance_bbox_clip_pad(&ap_data),
                                    // An annotation appearance is not invoked
                                    // by a `Do` inside a content stream, so
                                    // there is neither a clip in force nor an
                                    // invoking state to inherit: §12.5.5
                                    // renders it in its own.
                                    None,
                                    None,
                                )?;

                                self.fonts = old_fonts;
                                self.color_spaces = old_cs;
                            }
                        }
                    }
                }
            } else if let Some(dict) = annot.raw_dict.as_ref() {
                // §12.5.6.10: a text markup annotation's appearance is defined
                // by /QuadPoints — "an array of 8 x n numbers specifying the
                // coordinates of n quadrilaterals" — and Table 164 makes /AP
                // optional, so a file may give the geometry and leave the
                // appearance to the reader. Real files do exactly that:
                // /Subtype /Highlight, /C [1 1 0], /QuadPoints, no /AP.
                //
                // Highlighting MULTIPLIES rather than covers. That is the point
                // of the type: the marked text has to stay readable through it,
                // and Multiply leaves black ink black while tinting the paper.
                self.render_quadpoint_highlight(pixmap, dict, doc, base_transform);
                // Square, Circle, Ink, Underline, StrikeOut and Squiggly are
                // written as the appearance stream their entries describe and
                // drawn as an authored /AP would be.
                self.render_synthesised_appearance(pixmap, dict, doc, page_num, base_transform)?;
            }
        }
        Ok(())
    }

    /// Draw a markup annotation that carries no `/AP` from the appearance
    /// its own entries describe — see `annotation_appearance::synthesise`.
    /// Whether there was an appearance to draw.
    ///
    /// The synthesised stream is in page space with a `/BBox` equal to the
    /// padded `/Rect`, so it goes through the form machinery with the page
    /// transform and no fit. The box is not applied as a clip: an Ink stroke
    /// or a wide border may reach past `/Rect`, and pdfium lets it.
    fn render_synthesised_appearance(
        &mut self,
        pixmap: &mut Pixmap,
        dict: &std::collections::HashMap<String, Object>,
        doc: &PdfDocument,
        page_num: usize,
        base_transform: Transform,
    ) -> Result<bool> {
        let resolve = |o: &Object| doc.resolve_object(o).ok();
        // The fonts of the form's default resources: a note's /DA names its font
        // there (Table 174, §12.7.3.3).
        let font_of = |name: &str| -> Option<(Object, Option<crate::fonts::FontInfo>)> {
            let catalog = doc.catalog().ok()?;
            let acro_form = doc
                .resolve_object(catalog.as_dict()?.get("AcroForm")?)
                .ok()?;
            let resources = doc.resolve_object(acro_form.as_dict()?.get("DR")?).ok()?;
            let fonts = doc.resolve_object(resources.as_dict()?.get("Font")?).ok()?;
            let font = doc.resolve_object(fonts.as_dict()?.get(name)?).ok()?;
            let info = crate::fonts::FontInfo::from_dict(&font, doc).ok();
            Some((font, info))
        };
        // Table 218: the form's /DA and /Q are the defaults of a field that
        // has neither.
        let form_entry = |key: &str| -> Option<Object> {
            let catalog = doc.catalog().ok()?;
            let acro_form = doc
                .resolve_object(catalog.as_dict()?.get("AcroForm")?)
                .ok()?;
            doc.resolve_object(acro_form.as_dict()?.get(key)?).ok()
        };
        let Some(appearance) =
            super::annotation_appearance::synthesise_in_form(dict, &resolve, &font_of, &form_entry)
        else {
            return Ok(false);
        };
        let old_fonts = self.fonts.clone();
        let old_cs = self.color_spaces.clone();
        if let Some(res) = appearance.form_dict.get("Resources") {
            self.load_resources(doc, res)?;
        }
        let result = self.render_form_xobject_scoped(
            pixmap,
            &appearance.form_dict,
            &appearance.content,
            None,
            base_transform,
            doc,
            page_num,
            &Object::Dictionary(std::collections::HashMap::new()),
            false,
            0.0,
            None,
            None,
        );
        self.fonts = old_fonts;
        self.color_spaces = old_cs;
        result.map(|()| true)
    }

    /// Draw a `/Highlight` annotation that carries no `/AP`, from its
    /// `/QuadPoints` and `/C` (§12.5.6.10, Table 164, Table 179).
    ///
    /// Table 179's figure orders each quadrilateral's points upper-left,
    /// upper-right, lower-left, lower-right, but its text calls the order
    /// counterclockwise, and producers write both. Visiting the points in a
    /// fixed order folds one of the two into a bow tie and fills half of it,
    /// so each quad is outlined by [`quad_outline`], which walks its four
    /// corners round the perimeter whatever order the array gives them in.
    ///
    /// The quads are filled with `Multiply` so the marked text stays readable:
    /// yellow over black ink leaves black, over paper leaves yellow. `/CA`
    /// (Table 164) scales the opacity.
    ///
    /// Only `/Highlight` is synthesised here. `/Underline`, `/StrikeOut` and
    /// `/Squiggly` share `/QuadPoints` but each draws a different mark, and
    /// guessing one wrong paints something the file did not ask for; they keep
    /// today's behaviour of drawing nothing until each is measured.
    fn render_quadpoint_highlight(
        &mut self,
        pixmap: &mut Pixmap,
        dict: &std::collections::HashMap<String, Object>,
        doc: &PdfDocument,
        base_transform: Transform,
    ) {
        if dict.get("Subtype").and_then(|o| o.as_name()) != Some("Highlight") {
            return;
        }
        let num = |o: &Object| -> Option<f32> {
            o.as_real()
                .map(|v| v as f32)
                .or_else(|| o.as_integer().map(|v| v as f32))
        };
        let Some(quads) = dict
            .get("QuadPoints")
            .and_then(|o| doc.resolve_object(o).ok())
            .and_then(|o| o.as_array().map(|a| a.to_vec()))
        else {
            return;
        };
        let pts: Vec<f32> = quads.iter().filter_map(&num).collect();
        if pts.len() < 8 {
            return;
        }
        // /C is in the annotation's own space: 1 component grey, 3 RGB, 4 CMYK
        // (Table 164). Absent, §12.5.6.10 gives no default, so nothing is drawn
        // rather than a colour of our choosing.
        // §7.3.10: /C may be an indirect array, and so may its numbers.
        let comps: Vec<f32> = dict
            .get("C")
            .and_then(|o| doc.resolve_object(o).ok())
            .and_then(|o| {
                o.as_array().map(|a| {
                    a.iter()
                        .filter_map(|v| doc.resolve_object(v).ok().as_ref().and_then(&num))
                        .collect()
                })
            })
            .unwrap_or_default();
        let (r, g, b) = match comps.len() {
            1 => (comps[0], comps[0], comps[0]),
            3 => (comps[0], comps[1], comps[2]),
            // The same CMYK conversion every other DeviceCMYK paint takes.
            4 => cmyk_to_rgb(comps[0], comps[1], comps[2], comps[3]),
            _ => return,
        };
        let alpha = dict.get("CA").and_then(&num).unwrap_or(1.0).clamp(0.0, 1.0);

        let mut pb = PathBuilder::new();
        for q in pts.as_chunks::<8>().0 {
            let outline = quad_outline(q);
            pb.move_to(outline[0].0, outline[0].1);
            for &(x, y) in &outline[1..] {
                pb.line_to(x, y);
            }
            pb.close();
        }
        let Some(path) = pb.finish() else {
            return;
        };
        let mut paint = tiny_skia::Paint::default();
        paint.set_color_rgba8(
            (r.clamp(0.0, 1.0) * 255.0) as u8,
            (g.clamp(0.0, 1.0) * 255.0) as u8,
            (b.clamp(0.0, 1.0) * 255.0) as u8,
            (alpha * 255.0) as u8,
        );
        paint.blend_mode = tiny_skia::BlendMode::Multiply;
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, tiny_skia::FillRule::Winding, base_transform, None);
    }

    /// Encode Pixmap to JPEG format.
    fn encode_jpeg(&self, pixmap: &Pixmap) -> Result<Vec<u8>> {
        let width = pixmap.width();
        let height = pixmap.height();
        let data = pixmap.data();

        let mut rgb_data = Vec::with_capacity((width * height * 3) as usize);
        for i in 0..(width * height) as usize {
            let r = data[i * 4] as f32;
            let g = data[i * 4 + 1] as f32;
            let b = data[i * 4 + 2] as f32;
            let a = data[i * 4 + 3] as f32 / 255.0;

            if a > 0.0 {
                rgb_data.push((r / a).min(255.0) as u8);
                rgb_data.push((g / a).min(255.0) as u8);
                rgb_data.push((b / a).min(255.0) as u8);
            } else {
                rgb_data.push(0);
                rgb_data.push(0);
                rgb_data.push(0);
            }
        }

        let img = image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(width, height, rgb_data)
            .ok_or_else(|| Error::InvalidPdf("Failed to create image buffer".to_string()))?;

        // Encoded at the caller's quality: `write_to` would take the codec's
        // default and ignore `jpeg_quality`.
        use image::ImageEncoder;
        let mut output = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(
            &mut output,
            self.options.jpeg_quality.clamp(1, 100),
        )
        .write_image(img.as_raw(), width, height, image::ExtendedColorType::Rgb8)
        .map_err(|e| Error::InvalidPdf(format!("JPEG encoding failed: {}", e)))?;

        Ok(output)
    }

    /// Resolve the colours a path operator needs through the resolution
    /// pipeline and return a `GraphicsState` clone with the resolved RGBA
    /// spliced into the fields the rasteriser reads. Returns `None` when
    /// no side produced an RGBA the composite backend can consume
    /// directly — letting the caller borrow the original `gs` without
    /// allocating a clone.
    ///
    /// Path-fill (`f`/`F`/`f*`), path-stroke (`S`), and path
    /// fill-stroke combos (`B`/`b`/`B*`/`b*`) all flow through this;
    /// each variant of [`PipelinePaintKind`] decides which side(s) to
    /// resolve. Both sides resolve independently — the pipeline keys
    /// all of its side-specific behaviour off `intent.side`, so a Type 4
    /// Separation on the fill side and a plain DeviceRGB on the stroke
    /// side route correctly without contaminating each other.
    ///
    /// Text operators use the sibling
    /// [`Self::pipeline_resolve_text_colors`] — the text rasteriser
    /// already clones `gs` to advance `text_matrix`, so handing it
    /// colour overrides rather than a pre-cloned `GraphicsState` keeps
    /// the text path to one clone per operator instead of two.
    pub(crate) fn pipeline_resolve_paint_gs(
        &self,
        doc: &PdfDocument,
        gs: &GraphicsState,
        kind: PipelinePaintKind,
    ) -> Option<GraphicsState> {
        let (fills, strokes) = match kind {
            // ImageMask paints the stencil with the current fill colour
            // and never reads the stroke side; at this helper layer it
            // is semantically equivalent to PathFill. The variant is
            // kept distinct so the wave-5 separation-backend split can
            // dispatch on it without churning callers.
            PipelinePaintKind::PathFill | PipelinePaintKind::ImageMask => (true, false),
            PipelinePaintKind::PathStroke => (false, true),
            PipelinePaintKind::PathFillStroke => (true, true),
        };
        // Resolve, then short-circuit when the resolved RGBA already
        // equals the GS field that would supply it inline. For
        // Device-family inputs the resolver always returns Some but
        // the answer is the same colour the inline path would read,
        // so a clone here is wasted work. Skipping it keeps the
        // Device-family case allocation-free — the common path most
        // PDFs take.
        let fill_rgba = if fills {
            self.pipeline_resolve_rgba(doc, gs, PaintSide::Fill)
                .filter(|c| !rgba_matches(*c, gs.fill_color_rgb, gs.fill_alpha))
        } else {
            None
        };
        let stroke_rgba = if strokes {
            self.pipeline_resolve_rgba(doc, gs, PaintSide::Stroke)
                .filter(|c| !rgba_matches(*c, gs.stroke_color_rgb, gs.stroke_alpha))
        } else {
            None
        };
        if fill_rgba.is_none() && stroke_rgba.is_none() {
            return None;
        }
        let mut spliced = gs.clone();
        if let Some((r, g, b, a)) = fill_rgba {
            spliced.fill_color_rgb = (r, g, b);
            spliced.fill_alpha = a;
        }
        if let Some((r, g, b, a)) = stroke_rgba {
            spliced.stroke_color_rgb = (r, g, b);
            spliced.stroke_alpha = a;
        }
        Some(spliced)
    }

    /// Resolve the text-painting colours through the resolution
    /// pipeline and return them as side-tagged RGBA tuples for the text
    /// rasteriser to splice into its own `current_gs` clone. Returns
    /// `None` when the active `Tr` mode does not require any resolved
    /// side, or when neither side produced an RGBA the composite backend
    /// can consume directly — letting the caller hand the rasteriser
    /// the unmodified `gs` reference.
    ///
    /// Mirrors the side-selection logic of
    /// [`Self::pipeline_resolve_paint_gs`] but returns colours rather
    /// than a `GraphicsState` clone: the text rasteriser already clones
    /// `gs` to walk `text_matrix` per glyph (or per `TJ` element), so
    /// it splices the overrides into that clone — eliminating the
    /// operator-arm-side clone we would otherwise pay on every `Tj` /
    /// `TJ` / `'` / `"`.
    ///
    /// `Tr`-mode handling (ISO 32000-1 §9.3.6 Table 106):
    /// * `0`, `2`, `4`, `6` fill the glyph → resolve fill side.
    /// * `1`, `2`, `5`, `6` stroke the glyph → resolve stroke side.
    /// * `3` is invisible (no painting); skip resolution entirely so
    ///   PDFs that emit text-as-OCR-overlay don't pay any pipeline
    ///   cost.
    pub(crate) fn pipeline_resolve_text_colors(
        &self,
        doc: &PdfDocument,
        gs: &GraphicsState,
    ) -> Option<ResolvedColors> {
        if gs.render_mode == 3 {
            return None;
        }
        // Same short-circuit as the path helper: a resolved RGBA that
        // matches the GS field the rasteriser would read inline is a
        // no-op override. Filtering it out lets the operator arm pass
        // `None` straight through and skip the per-element
        // `paint.set_color` write inside `render_text`.
        let fill = if matches!(gs.render_mode, 0 | 2 | 4 | 6) {
            self.pipeline_resolve_rgba(doc, gs, PaintSide::Fill)
                .filter(|c| !rgba_matches(*c, gs.fill_color_rgb, gs.fill_alpha))
        } else {
            None
        };
        let stroke = if matches!(gs.render_mode, 1 | 2 | 5 | 6) {
            self.pipeline_resolve_rgba(doc, gs, PaintSide::Stroke)
                .filter(|c| !rgba_matches(*c, gs.stroke_color_rgb, gs.stroke_alpha))
        } else {
            None
        };
        let colors = ResolvedColors { fill, stroke };
        if colors.is_empty() {
            None
        } else {
            Some(colors)
        }
    }

    /// Resolve the active colour for `side` through the resolution pipeline.
    /// Returns `None` when the resolver produces a non-RGBA variant the
    /// composite backend cannot consume directly (per-channel outputs
    /// reserved for separation backends).
    ///
    /// Routes the current colour through [`ResolutionPipeline`], which
    /// handles `Separation`/`DeviceN` colour spaces backed by PostScript
    /// Type 4 tint transforms — the case the inline match arms used to
    /// evaluate as `1.0 - tint` before wave 5 deleted the fallback.
    ///
    /// Fill and stroke share one helper because the only differences are
    /// which `gs` fields supply the colour and which `PaintSide` the
    /// pipeline routes against. The pipeline's colour stage already
    /// keys all of its side-specific behaviour (e.g. alpha fold) off
    /// `intent.side`.
    fn pipeline_resolve_rgba(
        &self,
        doc: &PdfDocument,
        gs: &GraphicsState,
        side: PaintSide,
    ) -> Option<(f32, f32, f32, f32)> {
        let (space_name, components) = match side {
            PaintSide::Fill => (gs.fill_color_space.as_str(), &gs.fill_color_components),
            PaintSide::Stroke => (gs.stroke_color_space.as_str(), &gs.stroke_color_components),
        };
        let resolved_space_obj = self.color_spaces.get(space_name);
        let logical = build_logical_color(space_name, components, resolved_space_obj);
        self.run_pipeline_for_logical(doc, &self.color_spaces, logical, gs, side)
            .map(|c| with_transfer(gs, c))
    }

    /// `gs`-free overload of the colour-resolution path: route an
    /// explicit colour-space + components tuple through the pipeline and
    /// return the resolved RGBA.
    ///
    /// The path/text/image-mask helpers above read their colour inputs
    /// from `gs.fill_color_space` / `gs.fill_color_components` (or the
    /// stroke equivalents). Shading endpoint colours don't live there —
    /// they sit in the shading dictionary's `/Function /C0` and `/C1`
    /// arrays, alongside the shading dictionary's own `/ColorSpace`. The
    /// dispatcher needs to resolve those two endpoints independently
    /// of `gs` so the gradient backend can hand them to the
    /// interpolator as fixed stops. This helper is that hook: caller
    /// supplies the shading's `/ColorSpace` object directly and the
    /// per-endpoint component list; the helper builds the logical
    /// colour, runs it through the pipeline against a synthesised
    /// graphics state carrying only the requested alpha (every other
    /// `gs` field — blend mode, overprint — is irrelevant for endpoint
    /// resolution because the gradient is composited as a single Source
    /// Over fill by the caller), and returns the RGBA.
    ///
    /// Returns `None` only when the resolver produces a non-RGBA variant
    /// (per-channel outputs reserved for separation backends). The
    /// caller is then expected to fall back to its inline behaviour.
    /// The colour an uncoloured tiling pattern paints: `components` in the
    /// pattern space's underlying space `base` (ISO 32000-1:2008 §8.7.3.3),
    /// resolved like any fill in that space — tint transforms for
    /// Separation and DeviceN, the CIE conversion for Lab and CalRGB.
    fn uncoloured_pattern_rgb(
        &self,
        doc: &PdfDocument,
        base: &Object,
        components: &[f32],
    ) -> Option<(f32, f32, f32)> {
        let base = doc.resolve_object(base).unwrap_or_else(|_| base.clone());
        let resolved =
            self.pipeline_resolve_components(doc, &self.color_spaces, &base, components, 1.0);
        if resolved.is_none() {
            log::warn!(
                "uncoloured pattern: colour {components:?} in its underlying space did not resolve"
            );
        }
        resolved.map(|(r, g, b, _)| (r, g, b))
    }

    pub(crate) fn pipeline_resolve_components(
        &self,
        doc: &PdfDocument,
        color_spaces: &HashMap<String, Object>,
        space: &Object,
        components: &[f32],
        alpha: f32,
    ) -> Option<(f32, f32, f32, f32)> {
        // Two shapes appear in real PDFs for a shading dict's
        // `/ColorSpace`: a Name (either a Device alias like
        // `/DeviceRGB` or a per-page resource name like `/CS1`), or an
        // inline Array (e.g. `[/Separation /MagentaSpot /DeviceCMYK
        // funcRef]`). `build_logical_color` already handles both via
        // its name + `Option<&Object>` arguments, so this wrapper just
        // dispatches into it; inline arrays get the empty name so the
        // Device-family fast-path doesn't fire.
        let (space_name, resolved_space): (&str, Option<&Object>) = match space {
            Object::Name(n) => (n.as_str(), color_spaces.get(n.as_str())),
            other => ("", Some(other)),
        };
        let logical = build_logical_color(space_name, components, resolved_space);

        // The pipeline reads `gs.fill_alpha` for fill-side alpha fold.
        // A synthesised default `GraphicsState` patched with `alpha`
        // produces the correct RGBA; overprint / blend plans on the
        // synth gs are produced but discarded — only the colour is
        // returned.
        let mut synth_gs = GraphicsState::new();
        synth_gs.fill_alpha = alpha;
        self.run_pipeline_for_logical(doc, color_spaces, logical, &synth_gs, PaintSide::Fill)
    }

    /// Core resolver step shared between [`Self::pipeline_resolve_rgba`]
    /// (gs-bound path-side resolution) and
    /// [`Self::pipeline_resolve_components`] (gs-free shading-endpoint
    /// resolution). Builds the [`PaintIntent`], runs the pipeline, and
    /// projects the resolved colour down to an RGBA tuple — returning
    /// `None` for non-RGBA variants the composite backend cannot
    /// consume directly.
    fn run_pipeline_for_logical(
        &self,
        doc: &PdfDocument,
        color_spaces: &HashMap<String, Object>,
        logical: LogicalColor<'_>,
        gs: &GraphicsState,
        side: PaintSide,
    ) -> Option<(f32, f32, f32, f32)> {
        let pipeline = ResolutionPipeline::new();
        // Document /OutputIntents CMYK profile + page-level
        // /Default[Gray|RGB|CMYK] (§8.6.5.6) + graphics-state rendering
        // intent (§10.7.3) feed the colour stage's ICC dispatch. The
        // `output_intent_cmyk_profile()` accessor already filters for
        // /N=4 and parses the embedded stream; we just hand the Arc
        // (when present) to the context.
        let output_intent = doc.output_intent_cmyk_profile();
        // Hand the per-page CMYK transform cache to the resolver. The
        // cache lives on `Self` (cleared at render start in
        // `render_page_with_options`); threading it here is what
        // turns the 1000-paint same-colour case from "rebuild qcms
        // transform 1000×" into "cache miss once, hit 999×".
        let ctx = ResolutionContext::new(doc, color_spaces)
            .with_output_intent(output_intent.as_ref())
            .with_rendering_intent(crate::color::RenderingIntent::from_pdf_name(
                &gs.rendering_intent,
            ))
            .with_defaults(
                color_spaces.get("DefaultGray"),
                color_spaces.get("DefaultRGB"),
                color_spaces.get("DefaultCMYK"),
            )
            .with_icc_transform_cache(Some(&self.icc_transform_cache))
            .with_tint_program_cache(Some(&self.tint_program_cache));
        // No geometry is needed: the colour stage only reads `color`
        // (and reads `gs` for the alpha fold). `ColorOnly` lets the
        // intent express that without conjuring a placeholder path.
        let intent = PaintIntent {
            kind: PaintKind::ColorOnly,
            side,
            gs,
            color: logical,
            ctm: gs.ctm,
        };
        let cmd = pipeline.resolve(&intent, &ctx, None).ok()?;
        match cmd.color {
            ResolvedColor::Rgba { r, g, b, a } => Some((r, g, b, a)),
            // Genuine DeviceCMYK sources, plus Separation and DeviceN
            // with a DeviceCMYK alternate, emit `Cmyk` so the per-plate
            // backend has the channel decomposition. Project to RGBA
            // via the context-aware CMYK→RGB path: consult the
            // document's /OutputIntents CMYK profile when present, fall
            // back to the process-ink conversion otherwise.
            ResolvedColor::Cmyk { c, m, y, k, a } => {
                let (r, g, b) =
                    crate::rendering::resolution::color::cmyk_to_rgb_via_intent(c, m, y, k, &ctx);
                Some((r, g, b, a))
            },
            // /ICCBased N=4 with a parseable embedded profile that
            // compiled a usable CMM. Per §8.6.5.5 the embedded profile
            // is THE conversion source for this colour space — it
            // overrides the document /OutputIntents — so the RGB on
            // this variant is already the right composite output. The
            // CMYK side-payload is for the per-plate router only.
            ResolvedColor::IccCmyk { r, g, b, a, .. } => Some((r, g, b, a)),
            _ => None,
        }
    }
}

/// Whether a resource dictionary's graphics states set a blend mode other
/// than Normal (or Compatible, its synonym), which a pattern cell then
/// composites against what lies under it (§11.6.7).
fn resources_set_a_blend_mode(resources: &Object, doc: &PdfDocument) -> bool {
    let Some(states) = resources
        .as_dict()
        .and_then(|r| r.get("ExtGState"))
        .and_then(|e| doc.resolve_object(e).ok())
    else {
        return false;
    };
    let Some(states) = states.as_dict() else {
        return false;
    };
    states.values().any(|state| {
        let mode = doc
            .resolve_object(state)
            .ok()
            .and_then(|s| s.as_dict().and_then(|d| d.get("BM")).cloned());
        match mode {
            Some(Object::Name(n)) => n != "Normal" && n != "Compatible",
            Some(Object::Array(a)) => a
                .first()
                .and_then(Object::as_name)
                .is_some_and(|n| n != "Normal" && n != "Compatible"),
            _ => false,
        }
    })
}

/// `rgba` through the graphics state's transfer function (§10.4), alpha
/// untouched.
fn with_transfer(gs: &GraphicsState, rgba: (f32, f32, f32, f32)) -> (f32, f32, f32, f32) {
    match gs.transfer.as_deref() {
        Some(t) => {
            let (r, g, b) = t.map((rgba.0, rgba.1, rgba.2));
            (r, g, b, rgba.3)
        },
        None => rgba,
    }
}

/// Per-channel `f32` comparison tolerance used by [`rgba_matches`]. The
/// resolver folds Device-family inputs through the same RGB encoding the
/// inline path uses, so an exact match is the expected case; the
/// epsilon is sized to absorb single-ulp drift from intermediate
/// computations (alpha fold, CMYK → RGB) without admitting an actual
/// colour change. Anything coarser would risk dropping subtle overrides
/// the renderer needs to honour.
const RGBA_MATCH_EPSILON: f32 = 1.0e-6;

/// The number of entries a soft mask's transfer function is tabulated at.
const TRANSFER_TABLE_SIZE: usize = 256;

/// Single-input single-output transfer function used by `/SMask /TR`.
/// `Identity` is the spec default when `/TR` is absent.
///
/// A function of any type (ISO 32000-1:2008 §7.10) is tabulated at
/// [`TRANSFER_TABLE_SIZE`] evenly spaced inputs over [0, 1] — the mask's own
/// values are 8-bit — through the evaluator every other function in the
/// renderer goes through, so `/Domain` and `/Range` clipping, `/Encode`,
/// `/Decode`, every `/BitsPerSample` and the sub-domains of a stitching
/// function are honoured as §7.10 defines them. Between entries the table
/// is interpolated linearly.
#[derive(Clone, Debug)]
pub(crate) enum SMaskTransfer {
    /// Identity transfer.
    Identity,
    /// The function's values at [`TRANSFER_TABLE_SIZE`] evenly spaced inputs.
    Sampled {
        /// The tabulated outputs, each in [0, 1].
        table: Box<[f32; TRANSFER_TABLE_SIZE]>,
    },
}

impl SMaskTransfer {
    pub(crate) fn eval(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        match self {
            SMaskTransfer::Identity => x,
            SMaskTransfer::Sampled { table } => {
                let pos = x * (TRANSFER_TABLE_SIZE - 1) as f32;
                let lo = (pos.floor() as usize).min(TRANSFER_TABLE_SIZE - 1);
                let hi = (lo + 1).min(TRANSFER_TABLE_SIZE - 1);
                let frac = pos - lo as f32;
                (table[lo] * (1.0 - frac) + table[hi] * frac).clamp(0.0, 1.0)
            },
        }
    }
}

/// Parse a `/SMask /TR` entry: `/Identity`, or a function of any type,
/// tabulated as [`SMaskTransfer`] describes. A function that does not
/// evaluate over [0, 1] falls to Identity, the default §11.6.5.2 gives an
/// absent `/TR`.
/// A graphics state's `/TR` or `/TR2` value as tables for the output's red,
/// green and blue components (§10.4, Table 58): `/Identity` and `/Default`
/// are the identity (`None`), a function serves all three components, and an
/// array of four gives one per component (the first three for an RGB
/// output). A value that does not evaluate is the identity, logged.
pub(crate) fn transfer_tables(
    doc: &PdfDocument,
    obj: &Object,
) -> Option<std::sync::Arc<crate::content::graphics_state::TransferTables>> {
    let table = |o: &Object| -> Option<Vec<f32>> {
        match parse_transfer_function(doc, o)? {
            SMaskTransfer::Identity => None,
            t => Some(
                (0..TRANSFER_TABLE_SIZE)
                    .map(|i| t.eval(i as f32 / (TRANSFER_TABLE_SIZE - 1) as f32))
                    .collect(),
            ),
        }
    };
    let identity = || {
        (0..TRANSFER_TABLE_SIZE)
            .map(|i| i as f32 / (TRANSFER_TABLE_SIZE - 1) as f32)
            .collect::<Vec<_>>()
    };
    if matches!(obj.as_name(), Some("Identity" | "Default")) {
        return None;
    }
    let tables = match obj.as_array() {
        Some(a) if a.len() >= 3 => {
            let per: Vec<Option<Vec<f32>>> = a.iter().take(3).map(table).collect();
            if per.iter().all(Option::is_none) {
                return None;
            }
            [0, 1, 2].map(|i| per[i].clone().unwrap_or_else(identity))
        },
        Some(_) => {
            log::warn!("a /TR array must name four functions; using the identity");
            return None;
        },
        None => {
            let t = table(obj)?;
            [t.clone(), t.clone(), t]
        },
    };
    Some(std::sync::Arc::new(crate::content::graphics_state::TransferTables(tables)))
}

/// A black-generation or undercolour-removal function (§10.3.4, Table 58)
/// tabulated over [0, 1], each value clamped to `range`. `None` for
/// `/Default` (the device default), or, reported, for an entry that is not
/// a function that evaluates.
pub(crate) fn tone_table(
    doc: &PdfDocument,
    obj: &Object,
    range: (f32, f32),
) -> Option<std::sync::Arc<crate::content::graphics_state::ToneTable>> {
    if obj.as_name() == Some("Default") {
        return None;
    }
    let _nesting = NestingGuard::enter("a black-generation or undercolour-removal function")?;
    let func = doc.resolve_object(obj).ok()?;
    if func.as_dict().is_none() {
        report_skipped(
            "a black-generation or undercolour-removal entry is not a function; the device \
             default is used"
                .to_string(),
        );
        return None;
    }
    let prepared = crate::rendering::mesh_shading::prepare_function(&func, doc);
    let mut table = Vec::with_capacity(TRANSFER_TABLE_SIZE);
    for i in 0..TRANSFER_TABLE_SIZE {
        let x = i as f32 / (TRANSFER_TABLE_SIZE - 1) as f32;
        let value = crate::rendering::mesh_shading::eval_pdf_function(&func, doc, &[x], &prepared)
            .and_then(|out| out.first().copied())
            .filter(|v| v.is_finite());
        let Some(v) = value else {
            report_skipped(
                "a black-generation or undercolour-removal function does not evaluate; the \
                 device default is used"
                    .to_string(),
            );
            return None;
        };
        table.push(v.clamp(range.0, range.1));
    }
    Some(std::sync::Arc::new(crate::content::graphics_state::ToneTable(table)))
}

fn parse_transfer_function(doc: &PdfDocument, obj: &Object) -> Option<SMaskTransfer> {
    let _nesting = NestingGuard::enter("a soft mask's transfer function")?;
    if let Some("Identity") = obj.as_name() {
        return Some(SMaskTransfer::Identity);
    }
    let func = doc.resolve_object(obj).ok()?;
    if func.as_dict().is_none() {
        return Some(SMaskTransfer::Identity);
    }
    // Decoded and compiled once, not at each of the table's evaluations: a
    // sampled function's stream may be large, and decompressing it once per
    // entry would multiply that cost by the table size.
    let prepared = crate::rendering::mesh_shading::prepare_function(&func, doc);
    let mut table = Box::new([0.0f32; TRANSFER_TABLE_SIZE]);
    for (i, entry) in table.iter_mut().enumerate() {
        let x = i as f32 / (TRANSFER_TABLE_SIZE - 1) as f32;
        let value = crate::rendering::mesh_shading::eval_pdf_function(&func, doc, &[x], &prepared)
            .and_then(|out| out.first().copied())
            .filter(|v| v.is_finite());
        match value {
            Some(v) => *entry = v.clamp(0.0, 1.0),
            None => {
                log::debug!("a soft mask's /TR function does not evaluate at {x}; using Identity");
                return Some(SMaskTransfer::Identity);
            },
        }
    }
    Some(SMaskTransfer::Sampled { table })
}

/// Pattern-painting accessors on the shared [`PaintSide`].
///
/// §8.7.3.1 gives a content stream two independent pattern selections: `scn`
/// names one for filling and `SCN` names one for stroking. The painter needs
/// to know which, because the name, the alpha constant and the `/PaintType 2`
/// recolour all come in matched pairs — reading the fill half for a stroke
/// paints the wrong pattern in the wrong colour at the wrong opacity.
///
/// The enum itself is the one the resolution pipeline already uses
/// (`resolution::intent::PaintSide`); these are the pattern path's three
/// projections of it, kept here beside their only callers.
impl PaintSide {
    /// The pattern this side has selected, if any.
    fn pattern_name(self, gs: &GraphicsState) -> Option<&str> {
        match self {
            PaintSide::Fill => gs.fill_pattern_name.as_deref(),
            PaintSide::Stroke => gs.stroke_pattern_name.as_deref(),
        }
    }

    /// This side's alpha constant (§11.6.4.4).
    fn alpha(self, gs: &GraphicsState) -> f32 {
        match self {
            PaintSide::Fill => gs.fill_alpha,
            PaintSide::Stroke => gs.stroke_alpha,
        }
    }

    /// This side's colour, which an uncoloured (`/PaintType 2`) pattern cell
    /// is recoloured with.
    fn color_rgb(self, gs: &GraphicsState) -> (f32, f32, f32) {
        match self {
            PaintSide::Fill => gs.fill_color_rgb,
            PaintSide::Stroke => gs.stroke_color_rgb,
        }
    }
}

/// The area a pattern is asked to fill.
///
/// A path fill knows its area as a path plus a fill rule; a glyph run only
/// ever knows it as a coverage mask, because that is what
/// [`PageRenderer::glyph_coverage_mask`] produces and a glyph outline is not
/// reachable as a `tiny_skia::Path` from here. ISO 32000-1:2008 §8.7.4.1
/// (`docs/spec/pdf.md`:12899-12902) requires both to take the pattern, so the
/// painter takes whichever the caller has rather than insisting on a path.
#[derive(Clone, Copy)]
enum PatternShape<'a> {
    Path {
        path: &'a tiny_skia::Path,
        transform: Transform,
        fill_rule: tiny_skia::FillRule,
    },
    Mask(&'a tiny_skia::Mask),
}

/// Device-space bounding box of the non-zero pixels of `mask`, as
/// `(x0, y0, x1, y1)` with the maxima exclusive. `None` when nothing is
/// covered at all.
fn mask_coverage_bounds(mask: &tiny_skia::Mask, width: u32) -> Option<(f32, f32, f32, f32)> {
    let data = mask.data();
    if width == 0 {
        return None;
    }
    let w = width as usize;
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (i, &v) in data.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x + 1);
        y1 = y1.max(y + 1);
    }
    if x0 == usize::MAX {
        return None;
    }
    Some((x0 as f32, y0 as f32, x1 as f32, y1 as f32))
}

/// The half-open pixel box `[x0, y0, x1, y1]` enclosing every pixel of `dest`
/// that differs from `snapshot`, both `w` x `h` RGBA8, or `None` when they are
/// identical. Rows are compared whole, so the walk over an untouched canvas is
/// `h` slice comparisons rather than `w * h` pixel reads.
fn touched_bounds(dest: &[u8], snapshot: &[u8], w: usize, h: usize) -> Option<[usize; 4]> {
    let row_bytes = w * 4;
    let row_differs = |y: usize| {
        let r = y * row_bytes..(y + 1) * row_bytes;
        dest[r.clone()] != snapshot[r]
    };
    let y0 = (0..h).find(|&y| row_differs(y))?;
    let y1 = (y0..h).rev().find(|&y| row_differs(y)).unwrap_or(y0);
    let pixel_differs = |y: usize, x: usize| {
        let off = y * row_bytes + x * 4;
        dest[off..off + 4] != snapshot[off..off + 4]
    };
    let (mut x0, mut x1) = (w, 0);
    for y in y0..=y1 {
        if let Some(x) = (0..w).find(|&x| pixel_differs(y, x)) {
            x0 = x0.min(x);
        }
        if let Some(x) = (0..w).rev().find(|&x| pixel_differs(y, x)) {
            x1 = x1.max(x);
        }
    }
    Some([x0, y0, x1 + 1, y1 + 1])
}

fn obj_to_f32(o: &Object) -> Option<f32> {
    o.as_real()
        .map(|r| r as f32)
        .or_else(|| o.as_integer().map(|i| i as f32))
}

/// The number of components a colour in `space` takes (§8.6), or `None`
/// for a space this cannot tell.
fn colour_space_arity(space: &Object, doc: &PdfDocument) -> Option<usize> {
    let by_name = |name: &str| match name {
        "DeviceGray" | "G" | "CalGray" | "Separation" | "Indexed" => Some(1),
        "DeviceRGB" | "RGB" | "CalRGB" | "Lab" => Some(3),
        "DeviceCMYK" | "CMYK" | "CalCMYK" => Some(4),
        _ => None,
    };
    if let Some(name) = space.as_name() {
        return by_name(name);
    }
    let arr = space.as_array()?;
    match arr.first()?.as_name()? {
        "ICCBased" => doc
            .resolve_object(arr.get(1)?)
            .ok()?
            .as_dict()?
            .get("N")?
            .as_integer()
            .and_then(|n| usize::try_from(n).ok()),
        "DeviceN" | "NChannel" => Some(doc.resolve_object(arr.get(1)?).ok()?.as_array()?.len()),
        other => by_name(other),
    }
}

/// Evaluate a /BC backdrop colour whose component count is 5 or more,
/// against the Form XObject's /Group /CS = /DeviceN (or /NChannel).
/// Returns the RGB byte triple of the colour the tints give in that space.
///
/// Per ISO 32000-1:2008 §11.6.5.2 Table 144 + §8.6.6.5 (DeviceN colour
/// spaces): the BC entry consists of `n` numbers (one per group CS
/// component), resolved in the group's space like any other colour — the
/// tint transform into the alternate space, the alternate converted — by
/// the colour-space engine fills use.
///
/// Returns `None` when the Form has no /Group dict, the Group has no /CS
/// entry, the CS is not a /DeviceN array, or its colorants are all /None.
fn evaluate_devicen_bc_to_rgb(
    form_dict: &std::collections::HashMap<String, Object>,
    bc: &[f32],
    doc: &PdfDocument,
) -> Option<(u8, u8, u8)> {
    let group_obj = form_dict.get("Group")?;
    let group_resolved = doc.resolve_object(group_obj).ok()?;
    let group_dict = group_resolved.as_dict()?;
    let cs_obj = group_dict.get("CS")?;
    let cs_resolved = doc.resolve_object(cs_obj).ok()?;
    let cs_arr = match &cs_resolved {
        Object::Array(arr) => arr,
        _ => return None,
    };
    let type_name = cs_arr.first().and_then(|o| o.as_name())?;
    if type_name != "DeviceN" && type_name != "NChannel" {
        return None;
    }
    // An NChannel space is a DeviceN space (§8.6.6.5) with attributes.
    let space = if type_name == "NChannel" {
        let mut arr = cs_arr.clone();
        arr[0] = Object::Name("DeviceN".to_string());
        Object::Array(arr)
    } else {
        cs_resolved.clone()
    };
    let spaces = std::collections::HashMap::new();
    let ctx = ResolutionContext::new(doc, &spaces);
    let color = crate::color::space::resolve_space(&space, bc, &ctx);
    let (r, g, b) = crate::color::space::space_color_rgb(color, &ctx)?;
    Some((
        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
    ))
}

/// Build the gradient's stop list from a shading's sampled colour ramp.
///
/// `resolved` is the ramp produced by the resolution pipeline: parametric
/// positions across `/Domain` paired with their RGBA. `None` means the ramp
/// could not be resolved at all — a missing or unsupported `/Function` — and
/// the shading paints nothing: no colour is defined, and none is invented.
fn shading_gradient_stops(
    resolved: Option<Vec<(f32, (f32, f32, f32, f32))>>,
) -> Option<Vec<tiny_skia::GradientStop>> {
    shading_ramp(resolved).map(shading_stops)
}

/// The resolved `(position, RGBA)` stops. A single stop is the colour at every
/// point, and is spread over the whole domain; none gives None.
fn shading_ramp(
    resolved: Option<Vec<(f32, (f32, f32, f32, f32))>>,
) -> Option<Vec<(f32, (f32, f32, f32, f32))>> {
    let mut stops = resolved?;
    if let [(_, colour)] = stops.as_slice() {
        let colour = *colour;
        stops = vec![(0.0, colour), (1.0, colour)];
    }
    (stops.len() >= 2).then_some(stops)
}

/// Why a shading with no ramp paints nothing: it names no `/Function` at all,
/// or it names one that did not resolve to colours (an unsupported function
/// type, a missing `/ColorSpace`, an empty sample table).
fn shading_unpainted_reason(
    kind: &str,
    shading: &std::collections::HashMap<String, Object>,
) -> String {
    if shading.contains_key("Function") {
        format!(
            "{kind} shading has a /Function that did not resolve to colours (unsupported \
             function, missing /ColorSpace or no stops); nothing is painted"
        )
    } else {
        format!("{kind} shading has no /Function; nothing is painted")
    }
}

/// `ramp` as tiny-skia gradient stops.
fn shading_stops(ramp: Vec<(f32, (f32, f32, f32, f32))>) -> Vec<tiny_skia::GradientStop> {
    ramp.into_iter()
        .map(|(t, (r, g, b, a))| {
            tiny_skia::GradientStop::new(
                t,
                tiny_skia::Color::from_rgba(r, g, b, a).unwrap_or(tiny_skia::Color::BLACK),
            )
        })
        .collect()
}

/// §8.6.5.4 Lab → XYZ → sRGB through [`crate::color::Lab`], the conversion
/// every Lab colour takes. Table 65: L* is 0..100 and a*, b* lie within
/// /Range (default -100..100); §8.6.5.1: values outside are "adjusted to the
/// nearest valid value without error indication", whichever caller they come
/// from.
#[cfg(test)]
pub(crate) fn project_lab_to_rgb(dict_obj: &Object, values: &[f32]) -> Option<(f32, f32, f32)> {
    let dict = dict_obj.as_dict()?;
    let [l, a, b, ..] = *values else {
        return None;
    };
    Some(crate::color::Lab::from_dict(Some(dict)).to_srgb(l, a, b))
}

/// A pixel rectangle of the output raster, `x0..x1` by `y0..y1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PixelRect {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

/// The state of a knockout group being rendered in one pass (§11.4.6):
/// the group's initial backdrop, its result so far, the region of the
/// raster the element being painted may touch, and the region the last
/// element painted, to be set back to the backdrop.
struct KnockoutPass {
    width: u32,
    height: u32,
    backdrop: Vec<u8>,
    result: Vec<u8>,
    /// The process (4 bytes a pixel) and spot (1 byte a pixel per plane)
    /// lanes of the CMYK sidecar, when there is one: backdrop and result,
    /// as for the RGBA raster.
    lanes: Option<[(Vec<u8>, Vec<u8>); 2]>,
    painting: Option<PixelRect>,
    dirty: Option<PixelRect>,
    /// The shape of the element being painted (§11.4.6): per pixel of its
    /// region, how much of the group's result it replaces. `None` for an
    /// element whose shape is not computed (text, image, form, shading), which
    /// replaces wholesale wherever it painted.
    shape: Option<(PixelRect, Vec<u8>)>,
    /// Pixels of shape the group may still compute: a group of very many
    /// elements stops computing shapes rather than spend a raster on each.
    shape_budget: u64,
}

/// The pixels of element shape a group computes before the rest of its
/// elements replace wholesale.
const KNOCKOUT_SHAPE_BUDGET: u64 = 1 << 27;

/// The most pixels the shape of one element covers: a mask, a coverage
/// plane and, for a stroke, an RGBA raster are held for it at once.
const KNOCKOUT_SHAPE_ELEMENT_MAX: u64 = 1 << 22;

impl KnockoutPass {
    fn new(pixmap: &Pixmap, sidecar: Option<&CmykSidecar>) -> Self {
        let backdrop = pixmap.data().to_vec();
        Self {
            width: pixmap.width(),
            height: pixmap.height(),
            result: backdrop.clone(),
            backdrop,
            lanes: sidecar.map(|s| {
                [
                    (s.cmyk().to_vec(), s.cmyk().to_vec()),
                    (s.spots_all().to_vec(), s.spots_all().to_vec()),
                ]
            }),
            painting: None,
            dirty: None,
            shape: None,
            shape_budget: KNOCKOUT_SHAPE_BUDGET,
        }
    }

    /// Pixels of element shape that may still be computed.
    fn coverage_budget(&self) -> u64 {
        self.shape_budget
    }

    /// The byte ranges of region `r` in a buffer of `bytes` bytes a pixel
    /// per plane, over every plane the buffer holds.
    fn ranges(
        &self,
        r: PixelRect,
        bytes: usize,
        len: usize,
    ) -> impl Iterator<Item = std::ops::Range<usize>> {
        let (w, h) = (self.width as usize, self.height as usize);
        let plane = w * h * bytes;
        let planes = if plane == 0 { 0 } else { len / plane };
        (0..planes).flat_map(move |p| {
            (r.y0 as usize..r.y1 as usize).map(move |y| {
                let row = p * plane + y * w * bytes;
                row + r.x0 as usize * bytes..row + r.x1 as usize * bytes
            })
        })
    }

    /// Start an element that paints within `region`: what the previous
    /// element painted is set back to the backdrop, which every element
    /// composites against.
    fn begin_element(
        &mut self,
        region: PixelRect,
        shape: Option<(PixelRect, Vec<u8>)>,
        pixmap: &mut Pixmap,
        sidecar: Option<&mut CmykSidecar>,
    ) {
        if let Some((rect, _)) = &shape {
            let area = u64::from(rect.x1 - rect.x0) * u64::from(rect.y1 - rect.y0);
            self.shape_budget = self.shape_budget.saturating_sub(area.max(1));
        }
        self.shape = shape;
        if let Some(d) = self.dirty.take() {
            let data = pixmap.data_mut();
            for range in self.ranges(d, 4, self.backdrop.len()) {
                data[range.clone()].copy_from_slice(&self.backdrop[range]);
            }
            if let (Some(s), Some([cmyk, spots])) = (sidecar, self.lanes.as_ref()) {
                for range in self.ranges(d, 4, cmyk.0.len()) {
                    s.cmyk_mut()[range.clone()].copy_from_slice(&cmyk.0[range]);
                }
                for range in self.ranges(d, 1, spots.0.len()) {
                    s.spots_all_mut()[range.clone()].copy_from_slice(&spots.0[range]);
                }
            }
        }
        self.dirty = Some(region);
        self.painting = Some(region);
    }

    /// Take the element just painted into the result: every pixel of its
    /// region that differs from the backdrop is its paint.
    fn take_element(&mut self, pixmap: &Pixmap, sidecar: Option<&CmykSidecar>) {
        let Some(r) = self.painting.take() else {
            return;
        };
        let merge = |post: &[u8],
                     backdrop: &[u8],
                     result: &mut [u8],
                     unit: usize,
                     range: std::ops::Range<usize>| {
            for at in range.step_by(unit) {
                if post[at..at + unit] != backdrop[at..at + unit] {
                    result[at..at + unit].copy_from_slice(&post[at..at + unit]);
                }
            }
        };
        let ranges: Vec<_> = self.ranges(r, 4, self.backdrop.len()).collect();
        let shape = self.shape.take();
        match shape.as_ref() {
            // §11.4.6: the element replaces what the elements before it left
            // in proportion to its shape `c`. With `b` the backdrop, `post`
            // the element painted over `b` and `prev` the result so far, the
            // result is `post + (1 - c)·(prev - b)`: `post` where the shape is
            // whole, `prev` where it is nil, and a mix at an anti-aliased
            // edge. (Where the alpha constant is shape, `c` already carries it.)
            // Outside the shape's box the shape is nil.
            Some((rect, shape))
                if shape.len() == (rect.x1 - rect.x0) as usize * (rect.y1 - rect.y0) as usize =>
            {
                let (width, rw) = (self.width as usize, (rect.x1 - rect.x0) as usize);
                for range in ranges {
                    for at in range.step_by(4) {
                        let pixel = at / 4;
                        let (x, y) = ((pixel % width) as u32, (pixel / width) as u32);
                        if x < rect.x0 || x >= rect.x1 || y < rect.y0 || y >= rect.y1 {
                            continue;
                        }
                        let c =
                            i32::from(shape[(y - rect.y0) as usize * rw + (x - rect.x0) as usize]);
                        if c == 0 {
                            continue;
                        }
                        for ch in 0..4 {
                            let post = i32::from(pixmap.data()[at + ch]);
                            let b = i32::from(self.backdrop[at + ch]);
                            let prev = i32::from(self.result[at + ch]);
                            let v = post + ((255 - c) * (prev - b) + 127).div_euclid(255);
                            self.result[at + ch] = v.clamp(0, 255) as u8;
                        }
                    }
                }
            },
            _ => {
                for range in ranges {
                    merge(pixmap.data(), &self.backdrop, &mut self.result, 4, range);
                }
            },
        }
        if let Some(s) = sidecar {
            let cmyk_ranges: Vec<_> = self
                .lanes
                .as_ref()
                .map(|[c, _]| self.ranges(r, 4, c.0.len()).collect())
                .unwrap_or_default();
            let spot_ranges: Vec<_> = self
                .lanes
                .as_ref()
                .map(|[_, sp]| self.ranges(r, 1, sp.0.len()).collect())
                .unwrap_or_default();
            if let Some([cmyk, spots]) = self.lanes.as_mut() {
                for range in cmyk_ranges {
                    merge(s.cmyk(), &cmyk.0, &mut cmyk.1, 1, range);
                }
                for range in spot_ranges {
                    merge(s.spots_all(), &spots.0, &mut spots.1, 1, range);
                }
            }
        }
    }

    /// Install the group's result: the raster and the sidecar lanes later
    /// content composes against.
    fn finish(mut self, pixmap: &mut Pixmap, sidecar: Option<&mut CmykSidecar>) {
        self.take_element(pixmap, sidecar.as_deref());
        pixmap.data_mut().copy_from_slice(&self.result);
        if let (Some(s), Some([cmyk, spots])) = (sidecar, self.lanes.as_ref()) {
            s.restore_cmyk(&cmyk.1);
            s.restore_spots(&spots.1);
        }
    }

    /// Leave the raster and the sidecar as the group found them: its stream
    /// failed part way, and its partial result is not the group's.
    fn abandon(self, pixmap: &mut Pixmap, sidecar: Option<&mut CmykSidecar>) {
        pixmap.data_mut().copy_from_slice(&self.backdrop);
        if let (Some(s), Some([cmyk, spots])) = (sidecar, self.lanes.as_ref()) {
            s.restore_cmyk(&cmyk.0);
            s.restore_spots(&spots.0);
        }
    }
}

/// The shape (§11.4.6) of a path element of a knockout group: the box it is
/// computed over (`region` cut to where the clip lets anything through) and,
/// per pixel of that box (row-major), the coverage of its fill and stroke
/// through the clip, scaled by the alpha constant where `/AIS` makes that
/// constant shape (§11.3.7.2). The soft mask is not part of it: under `/AIS
/// true` a soft mask is shape too (§11.3.7.2), and an element painted through
/// one replaces by its coverage alone. `None` for any other element, for a
/// path with nothing to cover, for a box over [`KNOCKOUT_SHAPE_ELEMENT_MAX`]
/// pixels, and once the group's budget of shape pixels is spent; those replace
/// wholesale.
#[allow(clippy::too_many_arguments)]
fn knockout_element_coverage(
    op: &Operator,
    path: &PathBuilder,
    gs: &GraphicsState,
    base_transform: Transform,
    clip: Option<&tiny_skia::Mask>,
    pixmap: &Pixmap,
    region: PixelRect,
    budget: u64,
    thin_line_floor: bool,
) -> Option<(PixelRect, Vec<u8>)> {
    let (fills, strokes, even_odd, closes) = match op {
        Operator::Fill => (true, false, false, false),
        Operator::FillEvenOdd => (true, false, true, false),
        Operator::Stroke => (false, true, false, false),
        Operator::CloseAndStroke => (false, true, false, true),
        Operator::FillStroke => (true, true, false, false),
        Operator::FillStrokeEvenOdd => (true, true, true, false),
        Operator::CloseFillStroke => (true, true, false, true),
        Operator::CloseFillStrokeEvenOdd => (true, true, true, true),
        _ => return None,
    };
    if region.x1 > pixmap.width() || region.y1 > pixmap.height() {
        return None;
    }
    // Where the clip lets anything through, within the element's box: a
    // full-page stroke under a small clip is a small shape.
    let region = match clip {
        Some(clip) => {
            let width = pixmap.width() as usize;
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
            for y in region.y0..region.y1 {
                let from = y as usize * width + region.x0 as usize;
                let line = clip
                    .data()
                    .get(from..from + (region.x1 - region.x0) as usize)?;
                if let Some(first) = line.iter().position(|&c| c != 0) {
                    let last = line.iter().rposition(|&c| c != 0).unwrap_or(first);
                    x0 = x0.min(region.x0 + first as u32);
                    x1 = x1.max(region.x0 + last as u32 + 1);
                    y0 = y0.min(y);
                    y1 = y1.max(y + 1);
                }
            }
            if x0 >= x1 || y0 >= y1 {
                return None;
            }
            PixelRect { x0, y0, x1, y1 }
        },
        None => region,
    };
    let (rw, rh) = (region.x1 - region.x0, region.y1 - region.y0);
    let area = u64::from(rw) * u64::from(rh);
    if area == 0 || area > budget || area > KNOCKOUT_SHAPE_ELEMENT_MAX {
        return None;
    }
    let mut builder = path.clone();
    if closes {
        builder.close();
    }
    let path = builder.finish()?;
    // The path is rasterised into a raster the size of the region alone, with
    // the region's corner moved to the origin.
    let transform = combine_transforms(base_transform, &gs.ctm)
        .post_translate(-(region.x0 as f32), -(region.y0 as f32));
    let scaled = |cov: u8, alpha: f32| -> u8 {
        if gs.alpha_is_shape {
            (f32::from(cov) * alpha.clamp(0.0, 1.0)).round() as u8
        } else {
            cov
        }
    };
    let mut shape = vec![0u8; area as usize];
    if fills {
        let mut mask = tiny_skia::Mask::new(rw, rh)?;
        let rule = if even_odd {
            tiny_skia::FillRule::EvenOdd
        } else {
            tiny_skia::FillRule::Winding
        };
        guarded_mask_fill_path(&mut mask, &path, rule, true, transform);
        for (d, c) in shape.iter_mut().zip(mask.data()) {
            *d = scaled(*c, gs.fill_alpha);
        }
    }
    if strokes {
        let stroke = PageRenderer::rasterise_stroke_alpha(
            rw,
            rh,
            &path,
            transform,
            gs,
            None,
            thin_line_floor,
        )?;
        for (d, px) in shape.iter_mut().zip(stroke.data().as_chunks::<4>().0) {
            *d = (*d).max(scaled(px[3], gs.stroke_alpha));
        }
    }
    if let Some(clip) = clip {
        let width = pixmap.width() as usize;
        for row in 0..rh as usize {
            let from = (region.y0 as usize + row) * width + region.x0 as usize;
            let line = clip.data().get(from..from + rw as usize)?;
            for (d, c) in shape[row * rw as usize..(row + 1) * rw as usize]
                .iter_mut()
                .zip(line)
            {
                *d = (*d).min(*c);
            }
        }
    }
    Some((region, shape))
}

/// The part of the raster painting operator `op` may touch: for a path, the
/// device box of the current path, widened by the stroke and a pixel of
/// anti-aliasing; for anything else (text, images, forms, shadings), the
/// whole raster.
fn knockout_element_region(
    op: &Operator,
    path: &PathBuilder,
    gs: &GraphicsState,
    base_transform: Transform,
    pixmap: &Pixmap,
) -> PixelRect {
    let whole = PixelRect {
        x0: 0,
        y0: 0,
        x1: pixmap.width(),
        y1: pixmap.height(),
    };
    let stroked = match op {
        Operator::Fill | Operator::FillEvenOdd => false,
        Operator::Stroke
        | Operator::CloseAndStroke
        | Operator::FillStroke
        | Operator::FillStrokeEvenOdd
        | Operator::CloseFillStroke
        | Operator::CloseFillStrokeEvenOdd => true,
        _ => return whole,
    };
    let Some(path) = path.clone().finish() else {
        return PixelRect {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        };
    };
    let t = combine_transforms(base_transform, &gs.ctm);
    // A stroke reaches half its width past the path, and a miter join up to
    // the miter limit times that (§8.4.3.5); one pixel more for coverage.
    let margin = if stroked {
        gs.line_width.abs() * gs.miter_limit.max(1.0) * super::device_stretch(t) + 2.0
    } else {
        2.0
    };
    let Some((x0, y0, x1, y1)) = super::device_box(path.bounds(), t, margin) else {
        return whole;
    };
    let clamp = |v: f32, hi: u32| v.clamp(0.0, hi as f32) as u32;
    PixelRect {
        x0: clamp(x0.floor(), whole.x1),
        y0: clamp(y0.floor(), whole.y1),
        x1: clamp(x1.ceil(), whole.x1),
        y1: clamp(y1.ceil(), whole.y1),
    }
}

/// Returns `true` when the operator paints pixels into the pixmap.
///
/// Used by the knockout-group renderer to segment the operator stream
/// at element boundaries. Per ISO 32000-1:2008 §11.4.6 each "element"
/// in a knockout group is delimited by a paint operator and composites
/// independently against the group's initial backdrop.
fn is_paint_operator(op: &Operator) -> bool {
    matches!(
        op,
        Operator::Fill
            | Operator::FillEvenOdd
            | Operator::Stroke
            // `s` closes the subpath and strokes it (Table 60). It marks the
            // page, so it delimits a knockout element exactly like `S`; without
            // it an earlier `s` painted into a later element's scratch.
            | Operator::CloseAndStroke
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStroke
            | Operator::CloseFillStrokeEvenOdd
            | Operator::PaintShading { .. }
            | Operator::Do { .. }
            | Operator::InlineImage { .. }
            | Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. }
    )
}

/// Returns `true` when the resolved `(r, g, b, a)` matches the supplied
/// rgb triple and alpha within [`RGBA_MATCH_EPSILON`] on every channel.
///
/// Used by the resolution-pipeline helpers to detect no-op overrides:
/// for Device-family inputs the pipeline always produces an RGBA, but
/// the value is the same one the inline path would have read from
/// `gs.*_color_rgb` directly. Skipping the splice in that case keeps
/// the resolution path allocation-free for the common case where no
/// Separation/DeviceN colour space is in play.
fn rgba_matches(resolved: (f32, f32, f32, f32), rgb: (f32, f32, f32), alpha: f32) -> bool {
    let (r, g, b, a) = resolved;
    let (gr, gg, gb) = rgb;
    (r - gr).abs() <= RGBA_MATCH_EPSILON
        && (g - gg).abs() <= RGBA_MATCH_EPSILON
        && (b - gb).abs() <= RGBA_MATCH_EPSILON
        && (a - alpha).abs() <= RGBA_MATCH_EPSILON
}

/// Build a [`LogicalColor`] from the dispatcher's view of the active colour:
/// the fill colour space name, the raw components on the stack, and (when the
/// space is non-Device) the resolved space object from the resources map.
fn build_logical_color<'a>(
    space_name: &str,
    components: &[f32],
    resolved_space: Option<&'a Object>,
) -> LogicalColor<'a> {
    // Device families fold directly into `LogicalColor::Device` — the
    // resolver's spec-conformance for these is verified by colour-stage
    // unit tests; routing through the same Device path keeps the
    // pipeline's behaviour identical to the inline path for the
    // non-Separation cases.
    //
    // Component-count mismatch (e.g. `/ColorSpace /DeviceCMYK` with only
    // 1 component on the stack) falls through to the `_ =>` arm below,
    // which routes through the resolver's gray fallback. Output happens
    // to match the inline `parse_color_array` single-element-array
    // expansion `(g, g, g)` — both paths paint the gray value across
    // all three RGB channels.
    match space_name {
        "DeviceGray" | "G" if !components.is_empty() => {
            LogicalColor::Device(DeviceColor::Gray(components[0]))
        },
        "DeviceRGB" | "RGB" if components.len() >= 3 => {
            LogicalColor::Device(DeviceColor::Rgb(components[0], components[1], components[2]))
        },
        "DeviceCMYK" | "CMYK" if components.len() >= 4 => LogicalColor::Device(DeviceColor::Cmyk(
            components[0],
            components[1],
            components[2],
            components[3],
        )),
        _ => {
            // Non-device space: hand the resolver the space object so it
            // can dispatch on Separation / DeviceN / ICCBased / Indexed.
            // Fall back to `DeviceGray` as a logical-colour shape if the
            // resources map didn't carry an entry for this name — the
            // resolver's gray fallback then matches the inline path.
            //
            // Use a thread-local static name object to satisfy the
            // `'a` lifetime on the fallback arm without cloning.
            use std::sync::OnceLock;
            static GRAY_FALLBACK: OnceLock<Object> = OnceLock::new();
            let space = resolved_space.unwrap_or_else(|| {
                GRAY_FALLBACK.get_or_init(|| Object::Name("DeviceGray".to_string()))
            });
            LogicalColor::Spaced {
                space,
                components: components.iter().copied().collect(),
            }
        },
    }
}

/// Resolve the named ExtGState entry from `resources` and parse the fields we
/// need. Kept as a thin wrapper that re-resolves the resource dict per call —
/// the hot path in `execute_operators` uses `parse_ext_g_state_inner` against
/// a pre-resolved resource dict (the per-form ExtGState dict has 10 000+
/// entries on heavy vector figures and deep-cloning it on every `gs` op was
/// the previous bottleneck).
fn parse_ext_g_state(
    dict_name: &str,
    resources: &Object,
    doc: &PdfDocument,
) -> Result<ParsedExtGState> {
    let out = ParsedExtGState::default();
    let res_dict = match resources {
        Object::Dictionary(d) => d,
        _ => return Ok(out),
    };
    let ext_gs_obj = match res_dict.get("ExtGState") {
        Some(o) => o,
        None => return Ok(out),
    };
    let ext_gs_resolved = doc.resolve_object(ext_gs_obj)?;
    let ext_g_states = match ext_gs_resolved.as_dict() {
        Some(d) => d,
        None => return Ok(out),
    };
    let state_obj = match ext_g_states.get(dict_name) {
        Some(o) => o,
        None => return Ok(out),
    };
    parse_ext_g_state_inner(state_obj, doc)
}

/// Resize an RGBA (straight-alpha) byte buffer using SIMD-accelerated bilinear filtering.
///
/// Returns `None` on failure (zero dimensions, SIMD dispatch error) so callers
/// can fall back to tiny_skia's own resampling path.
/// `img` as RGBA: an 8-bit gray or RGB image expanded directly (`g` to
/// `[g, g, g, 255]`, `rgb` to `[r, g, b, 255]`), the bytes `to_rgba8` gives
/// for those layouts without its per-pixel colour conversion; any other
/// layout through `to_rgba8`. A unit test holds the two equal.
fn expand_to_rgba(img: &image::DynamicImage) -> image::RgbaImage {
    let (w, h) = (img.width(), img.height());
    // A decoded buffer may run past its image (a stream longer than its
    // dimensions need); only the image's own samples are read, as `to_rgba8`
    // reads them.
    let pixels = w as usize * h as usize;
    let expanded = match img {
        image::DynamicImage::ImageLuma8(g) => {
            let mut out = Vec::with_capacity(pixels * 4);
            for &v in g.as_raw().iter().take(pixels) {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            Some(out)
        },
        image::DynamicImage::ImageRgb8(c) => {
            let mut out = Vec::with_capacity(pixels * 4);
            for [r, g, b] in c.as_raw().as_chunks::<3>().0.iter().take(pixels) {
                out.extend_from_slice(&[*r, *g, *b, 255]);
            }
            Some(out)
        },
        _ => None,
    };
    expanded
        .and_then(|raw| image::RgbaImage::from_raw(w, h, raw))
        .unwrap_or_else(|| img.to_rgba8())
}

/// Whether an image drawn under `image_transform` (its unit-square mapping in
/// device pixels per sample) is upright and drawn smaller than it is stored
/// on either axis: the case the blit scales the samples down first.
fn upright_downscale(image_transform: Transform) -> bool {
    image_transform.kx.abs() <= 1e-4
        && image_transform.ky.abs() <= 1e-4
        && image_transform.sx > 0.0
        && image_transform.sy > 0.0
        && (image_transform.sx < 0.9 || image_transform.sy < 0.9)
}

/// The size a `w`×`h` image drawn under `transform` is scaled down to before
/// it is blitted, and whether that is the upright case, or `None` where it
/// is blitted at its own size: the choice the blit makes.
fn downscaled_size(transform: Transform, w: u32, h: u32) -> Option<(u32, u32, bool)> {
    let image_transform = image_unit_square_transform(transform, w, h);
    if upright_downscale(image_transform) {
        let dst_w = ((image_transform.sx * w as f32).round() as u32).max(1);
        let dst_h = ((image_transform.sy * h as f32).round() as u32).max(1);
        return Some((dst_w, dst_h, true));
    }
    turned_downscale_target(transform, w, h).map(|(dst_w, dst_h)| (dst_w, dst_h, false))
}

/// An opaque 8-bit gray or RGB image scaled to `dst_w`×`dst_h` in its own
/// layout, then expanded to RGBA (alpha 255): the pixels [`resize_rgba`]
/// gives for the image expanded first. `None` for any other layout.
fn resize_opaque_to_rgba(img: &image::DynamicImage, dst_w: u32, dst_h: u32) -> Option<Vec<u8>> {
    use fast_image_resize::images::{Image, ImageRef};
    use fast_image_resize::pixels::PixelType;
    use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};

    let (pixel_type, samples, components) = match img {
        image::DynamicImage::ImageLuma8(g) => (PixelType::U8, g.as_raw().as_slice(), 1),
        image::DynamicImage::ImageRgb8(c) => (PixelType::U8x3, c.as_raw().as_slice(), 3),
        _ => return None,
    };
    // Only the image's own samples, as `expand_to_rgba` reads them.
    let samples = samples.get(..img.width() as usize * img.height() as usize * components)?;
    let src = ImageRef::new(img.width(), img.height(), samples, pixel_type).ok()?;
    let mut dst = Image::new(dst_w, dst_h, pixel_type);
    Resizer::new()
        .resize(
            &src,
            &mut dst,
            &ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear))
                .use_alpha(false),
        )
        .ok()?;
    let scaled = dst.into_vec();
    let mut out = Vec::with_capacity(dst_w as usize * dst_h as usize * 4);
    for px in scaled.chunks_exact(components) {
        match px {
            [g] => out.extend_from_slice(&[*g, *g, *g, 255]),
            [r, g, b] => out.extend_from_slice(&[*r, *g, *b, 255]),
            _ => return None,
        }
    }
    Some(out)
}

fn resize_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Option<Vec<u8>> {
    use fast_image_resize::images::Image;
    use fast_image_resize::pixels::PixelType;
    use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};

    // from_slice_u8 needs a mutable slice; copy into a local buffer.
    let mut buf = src.to_vec();
    let src_img = Image::from_slice_u8(src_w, src_h, &mut buf, PixelType::U8x4).ok()?;
    let mut dst_img = Image::new(dst_w, dst_h, PixelType::U8x4);
    Resizer::new()
        .resize(
            &src_img,
            &mut dst_img,
            // The caller premultiplies before resampling (see the comment at the
            // blit site). fast_image_resize's `use_alpha` defaults to true,
            // which means "premultiply, resize, un-premultiply" -- applied to a
            // buffer that is already premultiplied it divides the alpha back
            // out, handing tiny_skia straight-alpha RGB in a buffer it reads as
            // premultiplied. Opaque images are unaffected either way; one with
            // a soft mask washes out as it shrinks.
            &ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Bilinear))
                .use_alpha(false),
        )
        .ok()?;
    Some(dst_img.into_vec())
}

/// The clip a current path made of a single `m` describes.
///
/// ISO 32000-1:2008 8.5.3.3.1: "A single-point open subpath (specified by a
/// trailing m operator) shall produce no output", and 8.5.4 sets the clip to
/// the *intersection* of the current clip with the new path — an intersection
/// with an empty region is empty. tiny-skia's `PathBuilder::finish` rejects a
/// lone move-to and returns `None`, and reading that as "no clip was asked
/// for" leaves the previous, far larger clip in force. A following unbounded
/// `sh` then paints its gradient across that whole region (Table 77), which
/// on one scanned page flooded the entire sheet with DeviceN black.
///
/// Returns an equivalent two-verb zero-area path, which the rasteriser
/// accepts and reduces to an all-zero mask. Only the lone-move-to case is
/// converted: `finish` also returns `None` for a non-finite bound, where an
/// arithmetic limit rather than the file is what failed, and resolving that
/// must never paint less than the file asked for.
pub(crate) fn degenerate_clip_path(builder: &PathBuilder) -> Option<tiny_skia::Path> {
    if builder.len() != 1 {
        return None;
    }
    let p = builder.last_point()?;
    let mut pb = PathBuilder::new();
    pb.move_to(p.x, p.y);
    pb.line_to(p.x, p.y);
    pb.finish()
}

/// Encode a tiny_skia `Pixmap` to PNG.
///
/// Uses fdeflate (ultra-fast) compression via the `image` crate instead of
/// tiny_skia's built-in `encode_png`, which defaults to flate2 level 6 and is
/// 3–5× slower on typical page images.
fn encode_png(pixmap: &Pixmap) -> Result<Vec<u8>> {
    let w = pixmap.width();
    let h = pixmap.height();

    // Demultiply: tiny_skia stores premultiplied RGBA; PNG expects straight alpha.
    let src = pixmap.data();
    let mut data = src.to_vec();
    for chunk in data.as_chunks_mut::<4>().0 {
        let a = chunk[3];
        if a != 0 && a != 255 {
            let a32 = a as u32;
            chunk[0] = ((chunk[0] as u32 * 255 + a32 / 2) / a32).min(255) as u8;
            chunk[1] = ((chunk[1] as u32 * 255 + a32 / 2) / a32).min(255) as u8;
            chunk[2] = ((chunk[2] as u32 * 255 + a32 / 2) / a32).min(255) as u8;
        }
    }

    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    let mut output = Vec::new();
    PngEncoder::new_with_quality(&mut output, CompressionType::Fast, FilterType::Sub)
        .write_image(&data, w, h, image::ExtendedColorType::Rgba8)
        .map_err(|e| Error::InvalidPdf(format!("PNG encoding failed: {}", e)))?;
    Ok(output)
}

/// Combine two transformations.
fn combine_transforms(base: Transform, ctm: &Matrix) -> Transform {
    base.pre_concat(Transform::from_row(ctm.a, ctm.b, ctm.c, ctm.d, ctm.e, ctm.f))
}

/// Parse a Type 3 font's `/FontMatrix` into a glyph-space → text-space
/// transform. Defaults to the Type 1 matrix `[0.001 0 0 0.001 0 0]` when the
/// entry is missing or malformed (ISO 32000-1 §9.6.5).
/// Whether a Type 3 glyph description is a `d1` stencil — painted in the
/// current fill colour, its own colour operators ignored (§9.6.5) — rather
/// than a `d0` glyph that colours itself. A description with neither
/// operator is treated as `d0`, as `render_type3_glyph` treats it.
/// A copy of the page raster to compose one paint against, counted.
fn paint_snapshot(pixmap: &Pixmap) -> Vec<u8> {
    crate::work::add(crate::work::Work::PaintSnapshotBytes, pixmap.data().len());
    pixmap.data().to_vec()
}

/// Whether a Type 3 glyph's operators begin with `d1` (a stencil, §9.6.5)
/// rather than `d0`.
fn type3_operators_are_stencil(ops: &[Operator]) -> bool {
    ops.iter()
        .find_map(|op| match op {
            Operator::Other { name, .. } if name == "d1" => Some(true),
            Operator::Other { name, .. } if name == "d0" => Some(false),
            _ => None,
        })
        .unwrap_or(false)
}

/// The device box `(x0, y0, x1, y1)` of a Type 3 glyph: its font's `/FontBBox`
/// (Table 110) under `glyph_transform`, padded by two pixels and clamped to the
/// pixmap; `None` when the box is missing, of no extent, or not finite (the glyph is
/// then painted directly, never knocked out against the whole raster). A box smaller
/// than the glyph is caught where the glyph is rendered: it reaches the box's edge there.
fn type3_glyph_device_box(
    font_dict: &HashMap<String, Object>,
    glyph_transform: Transform,
    pixmap: &Pixmap,
) -> Option<(usize, usize, usize, usize)> {
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    let bbox = font_dict.get("FontBBox").and_then(|o| o.as_array())?;
    let num = |o: &Object| {
        o.as_real()
            .map(|r| r as f32)
            .or_else(|| o.as_integer().map(|v| v as f32))
    };
    let (Some(llx), Some(lly), Some(urx), Some(ury)) = (
        bbox.first().and_then(num),
        bbox.get(1).and_then(num),
        bbox.get(2).and_then(num),
        bbox.get(3).and_then(num),
    ) else {
        return None;
    };
    // Table 110: a box of no extent (`[0 0 0 0]`) says nothing about the glyphs.
    if llx == urx || lly == ury {
        return None;
    }
    let mut corners = [
        tiny_skia::Point::from_xy(llx, lly),
        tiny_skia::Point::from_xy(urx, lly),
        tiny_skia::Point::from_xy(urx, ury),
        tiny_skia::Point::from_xy(llx, ury),
    ];
    glyph_transform.map_points(&mut corners);
    let xs = corners.iter().map(|p| p.x);
    let ys = corners.iter().map(|p| p.y);
    let (min_x, max_x) = (xs.clone().fold(f32::MAX, f32::min), xs.fold(f32::MIN, f32::max));
    let (min_y, max_y) = (ys.clone().fold(f32::MAX, f32::min), ys.fold(f32::MIN, f32::max));
    if ![min_x, max_x, min_y, max_y].iter().all(|v| v.is_finite()) {
        return None;
    }
    let clamp = |v: f32, max: usize| (v.floor().max(0.0) as usize).min(max);
    Some((
        clamp(min_x - 2.0, w),
        clamp(min_y - 2.0, h),
        clamp((max_x + 2.0).ceil(), w),
        clamp((max_y + 2.0).ceil(), h),
    ))
}

pub(crate) fn type3_font_matrix(font_dict: &HashMap<String, Object>) -> Transform {
    if let Some(arr) = font_dict.get("FontMatrix").and_then(|o| o.as_array()) {
        if arr.len() == 6 {
            let f = |i: usize| -> Option<f32> {
                arr[i]
                    .as_real()
                    .map(|r| r as f32)
                    .or_else(|| arr[i].as_integer().map(|v| v as f32))
            };
            if let (Some(a), Some(b), Some(c), Some(d), Some(e), Some(g)) =
                (f(0), f(1), f(2), f(3), f(4), f(5))
            {
                if [a, b, c, d, e, g].iter().all(|v| v.is_finite()) {
                    return Transform::from_row(a, b, c, d, e, g);
                }
            }
        }
    }
    Transform::from_row(0.001, 0.0, 0.0, 0.001, 0.0, 0.0)
}

/// Decode a `/CharProcs` glyph stream. Resolves an indirect reference (with
/// encryption support) or decodes a direct stream. Returns `None` for a
/// non-stream object or on decode failure, so the caller skips the glyph.
pub(crate) fn decode_type3_charproc(doc: &PdfDocument, obj: &Object) -> Option<Vec<u8>> {
    if let Some(obj_ref) = obj.as_reference() {
        let resolved = doc.load_object(obj_ref).ok()?;
        if matches!(resolved, Object::Stream { .. }) {
            return doc.decode_stream_with_encryption(&resolved, obj_ref).ok();
        }
        return None;
    }
    if matches!(obj, Object::Stream { .. }) {
        return obj.decode_stream_data().ok();
    }
    None
}

/// Inclusive tile-index range `[lo, hi]` (along one axis) whose cells
/// intersect the device interval `[region_lo, region_hi]`.
///
/// Tile `i` occupies device coordinates `[cell_min + i·step,
/// cell_min + i·step + cell_extent]`. Solving for the indices whose cell
/// interval overlaps the region gives the two bounds; `step` may be
/// negative (a flipped pattern matrix), so the candidates are ordered by
/// `min`/`max` rather than assuming a sign. The range is deliberately
/// over-inclusive by up to one tile on each side (the per-tile clip mask
/// discards any cell that falls entirely outside the fill path), which
/// keeps the arithmetic branch-free.
///
/// `step` must be non-zero — callers guard `|step| >= 0.5` device px
/// before calling — so this never divides by zero.
fn axis_tile_range(
    region_lo: f32,
    region_hi: f32,
    cell_min: f32,
    cell_extent: f32,
    step: f32,
) -> (i32, i32) {
    let a = (region_lo - cell_extent - cell_min) / step;
    let b = (region_hi - cell_min) / step;
    let lo = a.min(b).floor();
    let hi = a.max(b).ceil();
    // Clamp to i32 so an absurd (but guard-passing) region cannot overflow;
    // the caller additionally caps the total tile count.
    (lo.max(i32::MIN as f32) as i32, hi.min(i32::MAX as f32) as i32)
}

/// The tile indices `(i_lo, i_hi, j_lo, j_hi)` whose cells can touch the
/// device region, for a lattice with arbitrary step vectors.
///
/// A tile placed at `cell_min + i·step_x + j·step_y` covers a `cell` -sized
/// box, so it touches the region when its origin lies in the region grown
/// by the cell size towards the origin. That box's preimage under the two
/// step vectors is a parallelogram in `(i, j)`; its corners bound the
/// indices. `None` when the step vectors are (near) collinear, which no
/// lattice can be tiled from.
fn lattice_tile_range(
    region: (f32, f32, f32, f32),
    cell_min: (f32, f32),
    cell: (f32, f32),
    step_x: (f32, f32),
    step_y: (f32, f32),
) -> Option<(i32, i32, i32, i32)> {
    let (rx0, ry0, rx1, ry1) = region;
    let det = step_x.0 * step_y.1 - step_x.1 * step_y.0;
    if det.abs() < 1e-6 * (step_x.0.hypot(step_x.1) * step_y.0.hypot(step_y.1)).max(1e-12) {
        return None;
    }
    let corners = [
        (rx0 - cell.0, ry0 - cell.1),
        (rx1, ry0 - cell.1),
        (rx0 - cell.0, ry1),
        (rx1, ry1),
    ];
    let (mut i_lo, mut i_hi, mut j_lo, mut j_hi) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for (x, y) in corners {
        let (dx, dy) = (x - cell_min.0, y - cell_min.1);
        let i = (dx * step_y.1 - dy * step_y.0) / det;
        let j = (step_x.0 * dy - step_x.1 * dx) / det;
        if !i.is_finite() || !j.is_finite() {
            return None;
        }
        i_lo = i_lo.min(i);
        i_hi = i_hi.max(i);
        j_lo = j_lo.min(j);
        j_hi = j_hi.max(j);
    }
    let clamp = |v: f32| v.clamp(i32::MIN as f32, i32::MAX as f32) as i32;
    Some((clamp(i_lo.floor()), clamp(i_hi.ceil()), clamp(j_lo.floor()), clamp(j_hi.ceil())))
}

/// Build the image-space → user-space transform for a PDF image blit.
///
/// Per ISO 32000-1 §8.9.5, PDF images live in a unit square in the user
/// coordinate system; image rows are top-to-bottom (opposite of PDF's
/// bottom-to-top y axis). The pre-translate-by-1-in-y + pre-scale-by
/// `1/src_w, -1/src_h` flips the rows AND normalises the source-pixel
/// extent to the unit square, so the caller's `parent` CTM places the
/// image where the PDF demands.
///
/// Shared by `render_image` and `render_image_mask`.
/// Convert straight (non-premultiplied) RGBA8 to premultiplied, in place.
///
/// `tiny_skia` stores premultiplied alpha throughout, and `Pixmap::from_vec`
/// performs no conversion. Every buffer handed to it must therefore already
/// satisfy `r,g,b <= a`; a straight-alpha buffer does not, and the compositor's
/// arithmetic on an invalid premultiplied colour adds light rather than
/// blending. The visible form is a masked-out region showing the base image's
/// colour over the backdrop instead of the backdrop alone.
fn premultiply_rgba_in_place(data: &mut [u8]) {
    let (pixels, _remainder) = data.as_chunks_mut::<4>();
    for px in pixels {
        let a = px[3] as u32;
        if a == 255 {
            continue;
        }
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
            continue;
        }
        // Rounded, so a round trip through premultiply/unpremultiply does not
        // drift downward on every pass.
        px[0] = ((px[0] as u32 * a + 127) / 255) as u8;
        px[1] = ((px[1] as u32 * a + 127) / 255) as u8;
        px[2] = ((px[2] as u32 * a + 127) / 255) as u8;
    }
}

#[cfg(test)]
thread_local! {
    /// Source pixels the turned-image resample handed to the blit, for the
    /// tests that bound its cost.
    static BLIT_SOURCE_PIXELS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The size a turned, sheared or mirrored image of `src_w` × `src_h` samples
/// is averaged down to before its blit: per axis the device length of the
/// unit square's edge under the paint's `transform` (§8.9.5.2: x along the
/// image's width, y along its height, whichever way the page turns them),
/// never more than the image has. The page does not cap it: a turned
/// image's width may run down the page, and an image partly off the page
/// keeps the detail of the part on it. `None` when neither axis shrinks by
/// more than a tenth, where a second resample is not worth its cost.
fn turned_downscale_target(transform: Transform, src_w: u32, src_h: u32) -> Option<(u32, u32)> {
    let edge = |a: f32, b: f32, src: u32| -> Option<u32> {
        let len = a.hypot(b);
        len.is_finite()
            .then(|| (len.ceil().max(1.0) as u32).min(src.max(1)))
    };
    let dst_w = edge(transform.sx, transform.ky, src_w)?;
    let dst_h = edge(transform.kx, transform.sy, src_h)?;
    let shrinks = |dst: u32, src: u32| (dst as f32) < 0.9 * src as f32;
    (shrinks(dst_w, src_w) || shrinks(dst_h, src_h)).then_some((dst_w, dst_h))
}

fn image_unit_square_transform(parent: Transform, src_w: u32, src_h: u32) -> Transform {
    parent
        .pre_translate(0.0, 1.0)
        .pre_scale(1.0 / src_w as f32, -1.0 / src_h as f32)
}

/// Fold a single-channel mask into a base image's alpha channel,
/// resampling the mask onto the base grid nearest-neighbour.
///
/// ISO 32000-1:2008 §8.9.6.3 maps a base image and its mask to the same
/// unit square, so the two need not share a resolution and the mask must be
/// resampled onto the base's grid. `/Mask` stencils and `/SMask` soft masks
/// both reduce to this one operation — multiply the existing alpha by the
/// mask sample — and were written out twice, which is why only one copy
/// carried the guards below.
///
/// Two properties this owns so no caller has to remember them:
///
/// - **A zero-dimension mask carries no sample to test.** §8.9.5.1 mandates
///   the image-to-user matrix `[1/w 0 0 -1/h 0 1]`, undefined at `w = 0`, so
///   zero is invalid rather than valid-but-empty. Refusing leaves the base
///   image untouched; indexing would compute `mw - 1` on `0u32`, which
///   underflows to `u32::MAX` in release and then indexes out of bounds.
/// - **Coordinates are computed in `u64`.** `x * mw` overflows `u32` once
///   the base and the mask are both wide.
///
/// Returns whether the mask was applied, so the caller can log either way.
#[must_use]
/// Whether a `/Mask` stream is what Table 89 asks for: an image XObject
/// with `/ImageMask true` (§8.9.6.2). Anything else in the slot — typically a
/// 1-bit `/DeviceGray` image — is not an image mask and is not applied.
fn is_image_mask_stream(mask_stream: &Object) -> bool {
    let Object::Stream { dict, .. } = mask_stream else {
        return false;
    };
    dict.get("ImageMask")
        .or_else(|| dict.get("IM"))
        .is_some_and(|o| matches!(o, Object::Boolean(true)))
}

fn fold_mask_into_alpha(
    rgba_image: &mut image::RgbaImage,
    mask_gray: &image::GrayImage,
    device_target: Option<(u32, u32)>,
) -> bool {
    let (mw, mh) = (mask_gray.width(), mask_gray.height());
    if mw == 0 || mh == 0 {
        return false;
    }
    if rgba_image.width() == 0 || rgba_image.height() == 0 {
        // Nothing to paint onto; not a failure of the mask.
        return true;
    }

    // Composite on the finer of the two grids, capped at what the page paints.
    //
    // ISO 32000-1:2008 §8.9.6.3 says base and mask "need not have the same
    // resolution … their boundaries on the page will coincide", and Table 145
    // maps both to the unit square "regardless of whether the samples coincide
    // individually". Neither is on the other's grid — but the loop below walks
    // the BASE's pixels, so it silently put the mask on the base's.
    //
    // With a coarse base that destroys the mask. A 2x2 solid-colour image
    // stretched over the page carrying a high-resolution stencil — the shape
    // PowerPoint emits for decorative artwork and display lettering — is read
    // at exactly four points, so shaped lettering paints as a solid rectangle.
    // Poppler's stencil path detects the same condition by name: "If the mask
    // is higher resolution than the image, use drawSoftMaskedImage() instead."
    //
    // `device_target` is the footprint this image will actually occupy, so the
    // composite never runs finer than the output needs. Compositing at the
    // mask's own resolution instead would be correct and much dearer — one
    // 1920x1080 page measured 1.07 s against 2.19 s — which is what the cap
    // avoids (and the defect with it).
    //
    // Not reached for a `/Matte` base: Table 145 makes that a pre-blended
    // image whose unblending must happen at native resolution before any
    // resample, and `/Matte` is unimplemented, so there is none to disturb.
    let (iw0, ih0) = (rgba_image.width(), rgba_image.height());
    let cap = device_target.unwrap_or((mw, mh));
    let want_w = mw.max(iw0).min(cap.0.max(iw0));
    let want_h = mh.max(ih0).min(cap.1.max(ih0));
    if want_w > iw0 || want_h > ih0 {
        if let Some(up) = resize_rgba(rgba_image.as_raw(), iw0, ih0, want_w, want_h) {
            if let Some(img) = image::RgbaImage::from_raw(want_w, want_h, up) {
                *rgba_image = img;
            }
        }
    }

    // Each output pixel takes the AVERAGE of the mask samples it covers, not
    // one of them.
    //
    // §8.9.6.3 says the base and the mask "need not have the same resolution …
    // their boundaries on the page will coincide", so a pixel spanning several
    // mask samples is covered by all of them and the ink it receives is their
    // mean. Point sampling instead locks onto one phase of a regular stencil:
    // a mask at exactly twice the grid reads only even columns, so a stencil of
    // alternating columns marked everywhere. Measured on that synthetic we
    // painted solid where MuPDF and pdfium both paint half.
    //
    // When the mask is at or below the grid's resolution each block is a single
    // sample and this is exactly the previous behaviour, so no image whose mask
    // is already coarse can move. The total work is bounded by the mask's own
    // sample count, which the cap above has already bounded.
    let (iw, ih) = (rgba_image.width(), rgba_image.height());
    let span = |i: u32, n_out: u32, n_mask: u32| -> (u32, u32) {
        let lo = (i as u64 * n_mask as u64 / n_out as u64) as u32;
        let hi = (((i + 1) as u64 * n_mask as u64 / n_out as u64) as u32).max(lo + 1);
        (lo.min(n_mask - 1), hi.min(n_mask))
    };
    let mask = mask_gray.as_raw();
    let out = rgba_image.as_mut();
    let (mw_us, iw_us) = (mw as usize, iw as usize);
    // The column spans do not depend on the row, so they are computed once
    // rather than once per pixel: at 3498 x 2298 that is two 64-bit
    // divisions per pixel, 16 M of them per image, and with three such
    // figures on one arXiv page the fold alone took the page from 0.76 s to
    // 1.3 s. The rows below are otherwise the loop they replace.
    let x_spans: Vec<(u32, u32)> = (0..iw).map(|x| span(x, iw, mw)).collect();
    for y in 0..ih {
        let (my0, my1) = span(y, ih, mh);
        let row = &mut out[y as usize * iw_us * 4..(y as usize + 1) * iw_us * 4];
        if mw == iw && my1 - my0 == 1 {
            // Mask and image share a column grid and this row covers one mask
            // row: every span is a single sample, so the mean is the sample.
            let mask_row = &mask[my0 as usize * mw_us..(my0 as usize + 1) * mw_us];
            for (px, &sample) in row.as_chunks_mut::<4>().0.iter_mut().zip(mask_row) {
                px[3] = ((px[3] as u32 * sample as u32) / 255) as u8;
            }
            continue;
        }
        for (px, &(mx0, mx1)) in row.as_chunks_mut::<4>().0.iter_mut().zip(&x_spans) {
            let mut acc = 0u32;
            let mut n = 0u32;
            for my in my0..my1 {
                let mask_row = &mask[my as usize * mw_us..(my as usize + 1) * mw_us];
                for &sample in &mask_row[mx0 as usize..mx1 as usize] {
                    acc += u32::from(sample);
                    n += 1;
                }
            }
            // `span` always yields at least one sample, so `n` is never zero;
            // the guard keeps the arithmetic total rather than relying on it.
            let sample = if n == 0 { 255 } else { (acc / n) as u8 };
            px[3] = ((px[3] as u32 * sample as u32) / 255) as u8;
        }
    }
    true
}

/// Build the `PixmapPaint` used to blit an already-flipped image into
/// the page pixmap.
///
/// `image_transform` must already be the output of
/// [`image_unit_square_transform`] (or the SIMD fast path's
/// translate-only equivalent); the helper reads its scale to pick
/// Bicubic when the blit is an upscale or 1:1 and Bilinear when it is a
/// downscale — the same heuristic both `render_image` and
/// `render_image_mask` used independently before this consolidation.
/// `opacity` is the source's alpha (the std-image path passes
/// `gs.fill_alpha`; the ImageMask path bakes alpha into the stencil
/// pixels and passes `1.0`). `blend_mode_pdf` is the PDF blend-mode
/// name from `gs.blend_mode`.
///
/// `interpolate` is the image dictionary's `/Interpolate`, from
/// [`PageRenderer::image_interpolate`]. It suppresses smoothing **only on an
/// upscale or a 1:1 blit**, and that scope is the clause's, not a compromise.
///
/// §8.9.5.3 (`pdf.md:14716`) opens by saying what it is about:
///
/// > **When the resolution of a source image is significantly lower than that
/// > of the output device, each source sample covers many device pixels.** As a
/// > result, images can appear jaggy or blocky. These visual artifacts can be
/// > reduced by applying an *image interpolation* algorithm during rendering.
///
/// Then, at `pdf.md:14726`: "Image interpolation is enabled by setting the
/// **Interpolate** entry in the image dictionary to **true**. It **shall be
/// disabled by default** because it may increase the time required to render
/// the image." That default is normative and Table 89 (`pdf.md:14512`) repeats
/// it, which is what makes smoothing an upscale by default a defect rather than
/// a preference.
///
/// **Downsampling is a different operation and this entry does not govern it.**
/// When many source samples land in one device pixel there is nothing to
/// interpolate *between* — the samples are being averaged, and no clause
/// forbids that. Applying nearest-neighbour there is actively harmful: a
/// bilevel CCITT scan downscaled by point sampling collapses to pure black and
/// white and its text stops being readable.
/// `tests/test_scanned_page_multiply_overlay.rs` is that case, on a fixture
/// from mozilla/pdf.js#19978 where pdf.js had the same regression, and it is
/// what caught an earlier version of this function that suppressed smoothing on
/// every scale.
///
/// The NOTE at `pdf.md:14732` — "A conforming Reader may choose to not
/// implement this feature of PDF" — grants latitude in exactly one direction: a
/// reader may decline to interpolate when asked to, never the reverse.
///
/// Shared by `render_image` and `render_image_mask`.
fn pixmap_paint_for_image_blit(
    image_transform: Transform,
    opacity: f32,
    blend_mode_pdf: &str,
    interpolate: bool,
) -> PixmapPaint {
    let mut paint = PixmapPaint::default();
    paint.opacity = opacity;
    paint.blend_mode = crate::rendering::pdf_blend_mode_to_skia(blend_mode_pdf);
    paint.quality = image_blit_quality(image_transform, interpolate);
    paint
}

/// The resampling an image blit under `image_transform` takes: on an upscale
/// (§8.9.5.3's case, one sample covering many device pixels) smoothed only
/// when `/Interpolate` asks; a downscale is averaged either way.
pub(crate) fn image_blit_quality(
    image_transform: Transform,
    interpolate: bool,
) -> tiny_skia::FilterQuality {
    let (xs, ys) = image_transform.get_scale();
    if xs >= 1.0 || ys >= 1.0 {
        if interpolate {
            tiny_skia::FilterQuality::Bicubic
        } else {
            tiny_skia::FilterQuality::Nearest
        }
    } else {
        tiny_skia::FilterQuality::Bilinear
    }
}

/// Convert DeviceCMYK (0.0-1.0) to DeviceRGB (0.0-1.0) using the PROCESS-INK
/// conversion (`crate::color::cmyk_to_rgb`, tetralinear over the 16 measured ink
/// corners), NOT the naive additive-clamp `R = 1 - min(1, C+K)`. This unifies
/// the renderer's DeviceCMYK display with the text/extraction and image paths so
/// the same CMYK value resolves to the same RGB everywhere (100% K is `#231F20`,
/// 100% cyan `#00ADEF`). The RGB->CMYK sidecar inverse is
/// `crate::color::rgb_to_cmyk`, which keeps the overprint round-trip consistent
/// within the process gamut. A real ICC/OutputIntent CMM still takes precedence
/// when a profile is available.
fn cmyk_to_rgb(c: f32, m: f32, y: f32, k: f32) -> (f32, f32, f32) {
    crate::color::cmyk_to_rgb(c, m, y, k)
}

/// The rendering intent an image is converted with: its own `/Intent`, or
/// else the graphics state's. Table 89: "Default value: the current
/// rendering intent in the graphics state" (§8.6.5.8).
fn image_rendering_intent(image: &Object, gs_intent: &str) -> crate::color::RenderingIntent {
    let own = match image {
        Object::Stream { dict, .. } | Object::Dictionary(dict) => {
            dict.get("Intent").and_then(Object::as_name)
        },
        _ => None,
    };
    crate::color::RenderingIntent::from_pdf_name(own.unwrap_or(gs_intent))
}

/// Parse a colour-key `/Mask` array (ISO 32000-1 §8.9.6.4) into per-component
/// `(min, max)` sample ranges. The array is `[min1 max1 min2 max2 ...]` with one
/// pair per colour component, in the image's pre-Decode component space.
///
/// Returns `None` for any malformed array — wrong length for `ncomp`, a
/// non-integer entry, a negative bound, or `min > max` — so the caller can fall
/// back to no masking rather than guess.
fn parse_color_key_mask(arr: &[Object], ncomp: usize) -> Option<Vec<(u32, u32)>> {
    if ncomp == 0 || arr.len() != ncomp * 2 {
        return None;
    }
    let mut ranges = Vec::with_capacity(ncomp);
    for pair in arr.as_chunks::<2>().0 {
        let lo = pair[0].as_integer()?;
        let hi = pair[1].as_integer()?;
        if lo < 0 || hi < 0 || lo > hi {
            return None;
        }
        ranges.push((lo as u32, hi as u32));
    }
    Some(ranges)
}

/// The four corners of a `/QuadPoints` quadrilateral (Table 179) in order
/// round its perimeter, whichever order the eight numbers give them in.
///
/// A quadrilateral marking text is convex, so its corners taken by angle about
/// their centroid trace its outline. Table 179's figure gives the points in
/// the order upper-left, upper-right, lower-left, lower-right and its text
/// calls them counterclockwise; producers write both, and a fixed visiting
/// order draws one of them as two triangles meeting at the centre.
fn quad_outline(q: &[f32; 8]) -> [(f32, f32); 4] {
    let mut corners = [(q[0], q[1]), (q[2], q[3]), (q[4], q[5]), (q[6], q[7])];
    let cx = corners.iter().map(|c| c.0).sum::<f32>() / 4.0;
    let cy = corners.iter().map(|c| c.1).sum::<f32>() / 4.0;
    corners.sort_by(|a, b| {
        let angle = |p: &(f32, f32)| (p.1 - cy).atan2(p.0 - cx);
        angle(a).total_cmp(&angle(b))
    });
    corners
}

/// A soft mask's `/Matte` colour: one value per component of the parent
/// image's colour space (Table 146), each entry read through a reference.
fn matte_values(matte: &Object, doc: &PdfDocument) -> Option<Vec<f32>> {
    let matte = doc.resolve_object(matte).ok()?;
    matte
        .as_array()?
        .iter()
        .map(|o| doc.resolve_object(o).ok().as_ref().and_then(obj_to_f32))
        .collect()
}

/// A `/Matte` of a DeviceGray or DeviceRGB image as an RGB triple, for the
/// un-blend on RGB pixels — exact only for those two spaces, whose conversion
/// to RGB is the identity on each component. Any other space's matte is
/// undone on the stored samples by the extractor, or reported.
fn matte_rgb(values: &[f32]) -> Option<(f32, f32, f32)> {
    match *values {
        [g] => Some((g, g, g)),
        [r, g, b] => Some((r, g, b)),
        _ => None,
    }
}

/// Undo a `/Matte` pre-blend (ISO 32000-1:2008 §11.6.5.3, Table 146): the
/// stored colour is `c' = m + α(c − m)`, so `c = m + (c' − m) / α` wherever
/// the mask's α is not zero. The mask must match the image's size; one that
/// does not is left alone with a warning.
fn unpremultiply_matte(
    rgba: &mut image::RgbaImage,
    mask: &image::GrayImage,
    (mr, mg, mb): (f32, f32, f32),
) {
    if rgba.dimensions() != mask.dimensions() {
        log::warn!(
            "soft mask /Matte not applied: the mask is {:?}, the image {:?}",
            mask.dimensions(),
            rgba.dimensions()
        );
        return;
    }
    for (px, a) in rgba.pixels_mut().zip(mask.pixels()) {
        let alpha = f32::from(a[0]) / 255.0;
        if alpha <= 0.0 {
            continue;
        }
        for (c, m) in px.0[..3].iter_mut().zip([mr, mg, mb]) {
            let stored = f32::from(*c) / 255.0;
            *c = ((m + (stored - m) / alpha).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

/// Which pixels of an image a colour-key `/Mask` hides (ISO 32000-1:2008
/// §8.9.6.4): each pixel's raw samples, read from the stream at its
/// `/BitsPerComponent` (1, 2, 4, 8 or 16) or, for a DCT image, from the
/// decoded JPEG before colour conversion, all within their `ranges`. Returned
/// row-major with the image's width and height. `None` for a JPX, JBIG2 or
/// CCITT image, an undefined depth, or a stream that will not decode, which
/// the caller's stored-sample path then handles.
fn color_key_mask_from_stream(
    xobject: &Object,
    obj_ref: Option<ObjectRef>,
    doc: &PdfDocument,
    ranges: &[(u32, u32)],
) -> Option<(Vec<bool>, u32, u32)> {
    let dict = xobject.as_dict()?;
    let dim = |key: &str| {
        dict.get(key)
            .and_then(|o| o.as_integer())
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
    };
    let (width, height) = (dim("Width")?, dim("Height")?);
    let filters: Vec<&str> = match dict.get("Filter") {
        Some(Object::Name(n)) => vec![n.as_str()],
        Some(Object::Array(a)) => a.iter().filter_map(|o| o.as_name()).collect(),
        _ => Vec::new(),
    };
    if filters
        .iter()
        .any(|f| matches!(*f, "JPXDecode" | "JBIG2Decode" | "CCITTFaxDecode" | "CCF"))
    {
        return None;
    }
    let count = crate::limits::sample_buffer_len(width, height, 1, "colour-key mask").ok()?;
    let data = match obj_ref {
        Some(r) => doc.decode_stream_with_encryption(xobject, r).ok()?,
        None => xobject.decode_stream_data().ok()?,
    };
    let ncomp = ranges.len();
    let (samples, bpc) = if filters.iter().any(|f| matches!(*f, "DCTDecode" | "DCT")) {
        let (samples, w, h) = crate::extractors::images::dct_samples(&data, ncomp).ok()?;
        if (w, h) != (width, height) {
            return None;
        }
        (samples, 8usize)
    } else {
        let bpc = dict
            .get("BitsPerComponent")
            .and_then(|o| o.as_integer())
            .unwrap_or(8);
        if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
            return None;
        }
        (data, bpc as usize)
    };
    let row_bytes = (width as usize)
        .checked_mul(ncomp)?
        .checked_mul(bpc)?
        .div_ceil(8);
    let sample = |row: usize, i: usize| -> u32 {
        let base = row * row_bytes;
        match bpc {
            16 => {
                let at = base + i * 2;
                u32::from(samples.get(at).copied().unwrap_or(0)) << 8
                    | u32::from(samples.get(at + 1).copied().unwrap_or(0))
            },
            8 => u32::from(samples.get(base + i).copied().unwrap_or(0)),
            _ => {
                let bit = i * bpc;
                let byte = samples.get(base + bit / 8).copied().unwrap_or(0);
                u32::from(byte >> (8 - bpc - bit % 8)) & ((1 << bpc) - 1)
            },
        }
    };
    let mut masked = Vec::with_capacity(count);
    for row in 0..height as usize {
        for x in 0..width as usize {
            masked.push(ranges.iter().enumerate().all(|(c, &(lo, hi))| {
                let v = sample(row, x * ncomp + c);
                v >= lo && v <= hi
            }));
        }
    }
    Some((masked, width, height))
}

/// Returns `true` when a pixel's raw component samples all fall within their
/// corresponding colour-key `(min, max)` ranges, meaning the pixel must be made
/// fully transparent (ISO 32000-1 §8.9.6.4). Returns `false` on any length
/// mismatch so a bad range set never masks.
fn color_key_pixel_masked(components: &[u8], ranges: &[(u32, u32)]) -> bool {
    if components.is_empty() || components.len() != ranges.len() {
        return false;
    }
    components
        .iter()
        .zip(ranges.iter())
        .all(|(&c, &(lo, hi))| (c as u32) >= lo && (c as u32) <= hi)
}

/// Apply a colour-key `/Mask` to an already-decoded RGBA image by zeroing the
/// alpha of every source pixel whose raw component samples all fall within the
/// mask ranges.
///
/// Colour-key masking is defined against the raw pre-Decode samples. Those are
/// only recoverable from an 8-bit `ImageData::Raw` buffer whose per-pixel byte
/// count matches `ranges.len()`. For anything else (JPEG, non-8-bit depths, or a
/// palette-expanded Indexed image whose original indices are lost) the ranges
/// cannot be mapped onto the decoded pixels, so masking is skipped rather than
/// applied incorrectly.
/// A colour-key `/Mask`'s ranges (§8.9.6.4, in the image's raw sample space)
/// carried into the stored 8-bit sample space the extractor produced, so the
/// mask can be applied after a `/Decode` fold or a sub-byte rescale.
///
/// The extractor stores `round(clamp(Dmin + raw · (Dmax − Dmin) / (2^bpc − 1)) · 255)`
/// for each sample (`samples_to_decoded_bytes`); that map is monotone in
/// `raw`, so a raw range `[lo, hi]` becomes the stored range between the two
/// endpoint images, in whichever order the map puts them. `None` when the
/// carry is not defined: an Indexed image (stored samples are palette
/// colours, not indices), a `/BitsPerComponent` outside {1, 2, 4, 8}, or a
/// `/Decode` array that does not parse for this component count.
fn color_key_ranges_in_stored_space(
    ranges: &[(u32, u32)],
    color_space: &crate::extractors::images::ColorSpace,
    bits_per_component: Option<i64>,
    decode: Option<&Object>,
) -> Option<Vec<(u32, u32)>> {
    use crate::extractors::images::{decode_ranges, ColorSpace};
    if matches!(color_space, ColorSpace::Indexed) {
        return None;
    }
    let bpc = bits_per_component.unwrap_or(8);
    if !matches!(bpc, 1 | 2 | 4 | 8) {
        return None;
    }
    let max = ((1u32 << bpc) - 1) as f32;
    let decode = match decode {
        Some(d) => Some(decode_ranges(Some(d), ranges.len())?),
        None => None,
    };
    let stored = |comp: usize, raw: u32| -> u32 {
        let (lo, hi) = decode.as_ref().map_or((0.0, 1.0), |r| r[comp]);
        let v = lo + (raw.min(max as u32) as f32) * (hi - lo) / max;
        (v.clamp(0.0, 1.0) * 255.0).round() as u32
    };
    Some(
        ranges
            .iter()
            .enumerate()
            .map(|(comp, &(lo, hi))| {
                let (a, b) = (stored(comp, lo), stored(comp, hi));
                (a.min(b), a.max(b))
            })
            .collect(),
    )
}

fn apply_color_key_mask(
    image: &crate::extractors::images::PdfImage,
    ranges: &[(u32, u32)],
    rgba: &mut image::RgbaImage,
) {
    use crate::extractors::images::ImageData;

    let ncomp = ranges.len();
    let ImageData::Raw { pixels, format } = image.data() else {
        log::debug!("color-key /Mask: non-raw (e.g. JPEG) image, skipping");
        return;
    };
    if image.bits_per_component() != 8 || format.bytes_per_pixel() != ncomp {
        log::debug!(
            "color-key /Mask: unsupported layout (bpc={}, bpp={}, ncomp={}), skipping",
            image.bits_per_component(),
            format.bytes_per_pixel(),
            ncomp
        );
        return;
    }
    let w = rgba.width() as usize;
    let h = rgba.height() as usize;
    if pixels.len() < w * h * ncomp {
        log::debug!("color-key /Mask: sample buffer too small, skipping");
        return;
    }
    for y in 0..h {
        for x in 0..w {
            let base = (y * w + x) * ncomp;
            if color_key_pixel_masked(&pixels[base..base + ncomp], ranges) {
                rgba.get_pixel_mut(x as u32, y as u32)[3] = 0;
            }
        }
    }
}

// Test-only counter that records how many `apply_pending_clip` calls actually
// materialized a clip (i.e. did real rasterization work). Used by the
// regression probe below to lock in the per-paint-op fast path.

/// A DeviceRGB colour's process colorants as the graphics state and the
/// document convert it: through the OutputIntent CMYK profile when one is
/// declared and usable, else by the state's black generation and
/// undercolour removal when it sets either (§10.3.4). `None` when neither
/// applies, leaving the caller's default conversion.
pub(crate) fn device_rgb_to_process_by_state(
    (r, g, b): (f32, f32, f32),
    gs: &GraphicsState,
    doc: &PdfDocument,
    icc: &IccTransformCache,
) -> Option<(f32, f32, f32, f32)> {
    let (r, g, b) = (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
    if let Some(profile) = doc.output_intent_cmyk_profile() {
        let intent = crate::color::RenderingIntent::from_pdf_name(&gs.rendering_intent);
        if let Some(transform) = icc.get_or_build_srgb_to_cmyk(&profile, intent) {
            let cmyk = transform.convert_pixel([r, g, b]);
            return Some((cmyk[0], cmyk[1], cmyk[2], cmyk[3]));
        }
    }
    if gs.black_generation.is_some() || gs.undercolor_removal.is_some() {
        return Some(crate::content::graphics_state::separate_rgb(
            (r, g, b),
            gs.black_generation.as_deref(),
            gs.undercolor_removal.as_deref(),
        ));
    }
    None
}

/// A DeviceRGB colour's process colorants (§10.3.4–§10.3.5), converted as
/// [`device_rgb_to_process_by_state`] says or else by §10.3.4 with the
/// nominal black generation and undercolour removal: c, m, y the
/// complements of r, g, b, k their minimum, removed from each. (The inverse
/// of the screen's ink model put a dark red on the cyan plate and none of it
/// on black.)
pub(crate) fn device_rgb_to_process(
    rgb: (f32, f32, f32),
    gs: &GraphicsState,
    doc: &PdfDocument,
    icc: &IccTransformCache,
) -> (f32, f32, f32, f32) {
    device_rgb_to_process_by_state(rgb, gs, doc, icc)
        .unwrap_or_else(|| crate::content::graphics_state::separate_rgb(rgb, None, None))
}

#[cfg(test)]
pub(crate) static APC_MATERIALIZED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts the times a clip write found the mask shared and had to un-share
/// it — since a fix by replacing the handle with a fresh mask rather than by
/// copying the old one, but the count is the same. An earlier report's claim is that this
/// is rare: a `q` that never clips again shares its parent's mask for its
/// whole life and un-shares nothing. A test asserting *zero* would be
/// satisfied by a build that had lost the sharing altogether, so the tests
/// assert the relationship between un-shares and nested clips instead.
#[cfg(test)]
pub(crate) static CLIP_DEEP_COPIES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts the pixels `intersect_mask_with_path` multiplied. The mask
/// it produces is byte-identical to the library's full-surface intersection,
/// so the saving is only assertable through a counter.
#[cfg(test)]
pub(crate) static CLIP_PIXELS_MULTIPLIED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts pixels the soft-mask modulation skipped because the paint had not
/// touched them. The rendered page is identical either way — the skip
/// is exact — so the saving is only assertable through a counter.
#[cfg(test)]
pub(crate) static SMASK_PIXELS_SKIPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts pixels of the soft-mask pixmap the `/BC` backdrop pre-fill left
/// alone because the paint had not touched them. Those pixels are
/// never read — the modulation skips them — so the rendered page is identical
/// either way and the saving is only assertable through a counter.
#[cfg(test)]
pub(crate) static SMASK_BACKDROP_PIXELS_SKIPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts images rejected because their unit square misses the canvas.
/// The rendered page is identical either way — the image painted
/// nothing — so the saving is only assertable through a counter.
#[cfg(test)]
pub(crate) static IMAGES_REJECTED_OFF_CANVAS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Counts path paints rejected because their device bounds miss the canvas.
/// The rendered page is identical either way — the path painted
/// nothing — so the saving is only assertable through a counter.
#[cfg(test)]
pub(crate) static PATHS_REJECTED_OFF_CANVAS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// ISO 32000-1 §11.7.4.3 / Table 149 source colour space classes.
///
/// The CompatibleOverprint blend function `B(c_b, c_s)` selects between
/// source replace (`c_s`) and backdrop preserve (`c_b`) per-channel
/// based on (a) which source CS class the paint operator uses and (b)
/// whether OPM=1's zero-source-preserve rule applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceCsClass {
    /// `DeviceCMYK` specified directly via `k` / `K` / `sc` / `scn` on
    /// a `/DeviceCMYK` colour space. This is Table 149 row 1 — the only
    /// class for which the OPM=1 zero-source-preserve rule applies. The
    /// process colour components (C, M, Y, K) of the group colour space
    /// receive `B = c_s` under OPM=0 and `B = (c_s if c_s≠0 else c_b)`
    /// under OPM=1.
    DeviceCmykDirect,
    /// Any other process colour space — `DeviceGray`, `DeviceRGB`,
    /// `CalGray`, `CalRGB`, `ICCBased` of any N, or `DeviceCMYK`
    /// not-directly-specified (e.g. a sampled image's pixel colours).
    /// Table 149 row 2: all process colour components of the group CS
    /// get `B = c_s` regardless of OPM. The OPM=1 zero-source-preserve
    /// rule does not apply (§11.7.4.5: "Nonzero overprint mode shall
    /// apply only to painting operations that use the current colour
    /// in the graphics state when the current colour space is
    /// DeviceCMYK").
    OtherProcess,
    /// `Separation` or non-process `DeviceN`. Table 149 row 3: process
    /// colour components preserve backdrop (`B = c_b`); the named-spot
    /// lanes carry `c_s`; unnamed spot lanes preserve backdrop. The
    /// process-side override is the dispositive difference from the
    /// process-CS classes — a Separation paint must NOT mark process
    /// plates even when its alternate colour space rasterised an RGB
    /// approximation into the composite buffer.
    SeparationOrDeviceN,
}

/// Resolved source colour for the §11.7.4.3 CompatibleOverprint path.
///
/// The CMYK quadruple is the source colour expressed in DeviceCMYK
/// regardless of the original colour space — for DeviceGray it is
/// `(0, 0, 0, 1-g)`, for DeviceRGB it is the §10.3.4 additive-clamp
/// inverse, and for Separation/DeviceN it is the alternate-space
/// evaluation (or `(0, 0, 0, 0)` when the alternate path produces
/// nothing — in that case the process-lane preserve rule does the work).
#[derive(Debug, Clone, Copy)]
struct OverprintSource {
    class: SourceCsClass,
    cmyk: (f32, f32, f32, f32),
}

/// Determine the §11.7.4.3 source colour for an overprint paint.
///
/// Returns `None` when no `B(c_b, c_s)` would fire — the caller should
/// skip the per-channel pass.
///
/// The dispatch reads `gs.fill_color_space` / `gs.stroke_color_space`
/// to classify the source. For DeviceCMYK direct we also require
/// `fill_color_cmyk` / `stroke_color_cmyk` populated; if it is missing
/// (e.g. a stale state where the colour space name is "DeviceCMYK" but
/// the components vector is empty) we degrade gracefully to
/// `OtherProcess` so the source CMYK is recovered from the RGB
/// fallback below.
fn source_for_overprint(
    gs: &GraphicsState,
    fill_side: bool,
    color_spaces: &HashMap<String, Object>,
) -> Option<OverprintSource> {
    let (space_name, color_cmyk, color_rgb, components, spot_inks) = if fill_side {
        (
            gs.fill_color_space.as_str(),
            gs.fill_color_cmyk,
            gs.fill_color_rgb,
            &gs.fill_color_components,
            &gs.fill_spot_inks,
        )
    } else {
        (
            gs.stroke_color_space.as_str(),
            gs.stroke_color_cmyk,
            gs.stroke_color_rgb,
            &gs.stroke_color_components,
            &gs.stroke_spot_inks,
        )
    };
    let overprint_active = if fill_side {
        gs.fill_overprint
    } else {
        gs.stroke_overprint
    };
    if !overprint_active {
        return None;
    }

    match overprint_space_family(space_name, color_spaces) {
        "DeviceCMYK" | "CMYK" => {
            // Table 149 row 1: DeviceCMYK specified directly. The
            // graphics-state CMYK quadruple is the source; a resource name
            // whose value is /DeviceCMYK sets only the components. When the
            // colour space is named DeviceCMYK but no component vector
            // landed yet (initial-colour edge case after a `cs` without
            // an `scn`), fall back to (0, 0, 0, 1) — the spec's §8.6.8
            // initial colour for DeviceCMYK.
            let cmyk = color_cmyk
                .or_else(|| match components[..] {
                    [c, m, y, k, ..] => Some((c, m, y, k)),
                    _ => None,
                })
                .unwrap_or((0.0, 0.0, 0.0, 1.0));
            Some(OverprintSource {
                class: SourceCsClass::DeviceCmykDirect,
                cmyk,
            })
        },
        "DeviceGray" | "G" | "CalGray" => {
            // Table 149 row 2: DeviceGray maps to CMYK as (0, 0, 0, 1-g)
            // per the standard gray→CMYK conversion (used by the
            // device-space paint pipeline and §10.3.3).
            let g = components.first().copied().unwrap_or(color_rgb.0);
            let k = (1.0 - g).clamp(0.0, 1.0);
            Some(OverprintSource {
                class: SourceCsClass::OtherProcess,
                cmyk: (0.0, 0.0, 0.0, k),
            })
        },
        "DeviceRGB" | "RGB" | "CalRGB" => {
            // Table 149 row 2: DeviceRGB maps to CMYK via the §10.3.4
            // additive-clamp inverse `C = 1 - R`, `M = 1 - G`,
            // `Y = 1 - B`, `K = 0`.
            let r = components.first().copied().unwrap_or(color_rgb.0);
            let g = components.get(1).copied().unwrap_or(color_rgb.1);
            let b = components.get(2).copied().unwrap_or(color_rgb.2);
            let c = (1.0 - r).clamp(0.0, 1.0);
            let m = (1.0 - g).clamp(0.0, 1.0);
            let y = (1.0 - b).clamp(0.0, 1.0);
            Some(OverprintSource {
                class: SourceCsClass::OtherProcess,
                cmyk: (c, m, y, 0.0),
            })
        },
        _ => {
            // Composite-named space — Separation, DeviceN, ICCBased,
            // Indexed, Pattern. The spot lanes (if any) are mirrored
            // separately by `mirror_spot_paint_into_sidecar_with_coverage`;
            // here we only need to know the process-side rule for the
            // four CMYK channels.
            //
            // Dispatch precedence:
            //
            // 1. `color_cmyk` populated — DeviceN /Process attribution
            //    (§8.6.6.5) is in play and the source CMYK was
            //    reconstructed in `SetFillColorN`. Process lanes follow
            //    Table 149 row 2 "any other process colour space"
            //    regardless of whether a spot tail is also present:
            //    the spot tail's tints land via the spot mirror, but
            //    the process tail's tints still drive the process
            //    channels via `B = c_s`. Mixed DeviceN /Process+spot
            //    must NOT preserve backdrop on the process lanes — the
            //    process tints are sourced from the same `scn` and
            //    contribute to the C/M/Y/K plates.
            //
            // 2. `spot_inks` non-empty (no process CMYK) — pure
            //    Separation or DeviceN with NO process attribution.
            //    Process lanes preserve backdrop per Table 149 row 3;
            //    the named spot lanes are handled by the spot mirror.
            //
            // 3. Otherwise — ICCBased / Pattern / Indexed / DeviceN
            //    /Process whose /Process /ColorSpace the dispatcher
            //    could not resolve (CalRGB / CalGray array forms,
            //    malformed /Components per
            //    HONEST_GAP_DEVICEN_PROCESS_MISMATCHED_NAMES). Falls
            //    under Table 149 row 2; recover CMYK from the
            //    convert-from-RGB additive-clamp inverse so the
            //    per-process-channel `B = c_s` rule has a defensible
            //    source value.
            if let Some(cmyk) = color_cmyk {
                Some(OverprintSource {
                    class: SourceCsClass::OtherProcess,
                    cmyk,
                })
            } else if !spot_inks.is_empty() {
                Some(OverprintSource {
                    class: SourceCsClass::SeparationOrDeviceN,
                    cmyk: (0.0, 0.0, 0.0, 0.0),
                })
            } else {
                let (r, g, b) = color_rgb;
                let c = (1.0 - r).clamp(0.0, 1.0);
                let m = (1.0 - g).clamp(0.0, 1.0);
                let y = (1.0 - b).clamp(0.0, 1.0);
                Some(OverprintSource {
                    class: SourceCsClass::OtherProcess,
                    cmyk: (c, m, y, 0.0),
                })
            }
        },
    }
}

/// The colour space a paint's space name selects, for Table 149's rows: the
/// name itself when it names a device family, and for a resource name the
/// device family its value is.
///
/// §8.6.3: a `cs` operand that is not a family name is looked up in the
/// resources' `/ColorSpace` subdictionary, and a resource whose value is
/// `/DeviceCMYK` (or `[/DeviceCMYK]`) *is* DeviceCMYK. Matching the
/// resource name instead classed `/CS0 cs 0 0 0 0.3 sc` as another process
/// space, so under `/OPM 1` it painted plainly where `0 0 0 0.3 k` kept the
/// backdrop's zero components (§11.7.4.5) — one colour, two results.
///
/// An `/ICCBased` space with four components is **not** DeviceCMYK here, and
/// keeps standard overprint. §8.6.7: "Nonzero overprint mode shall apply only
/// to painting operations that use the current colour in the graphics state
/// when the current colour space is DeviceCMYK (or is implicitly converted to
/// DeviceCMYK; see 8.6.5.7)", and §8.6.5.7 leaves that implicit conversion to
/// a reader that knows its output device matches the profile — "the
/// conditions under which such implicit conversion is done cannot be
/// specified in PDF" (NOTE 3). This renderer makes no such conversion, so a
/// CMYK ICC paint is "any other process colour space" in Table 149.
fn overprint_space_family<'a>(name: &'a str, color_spaces: &'a HashMap<String, Object>) -> &'a str {
    const DEVICE: [&str; 3] = ["DeviceCMYK", "DeviceRGB", "DeviceGray"];
    if matches!(
        name,
        "DeviceCMYK" | "CMYK" | "DeviceRGB" | "RGB" | "DeviceGray" | "G" | "CalRGB" | "CalGray"
    ) {
        return name;
    }
    let value = match color_spaces.get(name) {
        Some(Object::Name(n)) => Some(n.as_str()),
        Some(Object::Array(a)) if a.len() == 1 => a[0].as_name(),
        _ => None,
    };
    match value {
        Some(family) if DEVICE.contains(&family) => family,
        _ => name,
    }
}

/// ISO 32000-1 §11.7.4.3 + §11.3.3 per-channel composed result.
///
/// Computes `c_r = α · B(c_b, c_s) + (1 − α) · c_b` for one process
/// channel, where `B` is the CompatibleOverprint blend function per
/// Table 149. The dispatch closely follows Table 149's rows; see the
/// docstring on [`PageRenderer::apply_overprint_after_paint`] for the
/// table layout.
///
/// - `class` — which Table 149 row applies.
/// - `c_s`, `c_b` — source and backdrop subtractive tints for this
///   channel.
/// - `opm` — graphics-state `/OPM` value (0 or 1).
/// - `alpha` — effective shape × opacity for the pixel.
fn compose_overprint_channel(class: SourceCsClass, c_s: f32, c_b: f32, opm: u8, alpha: f32) -> f32 {
    let b = match class {
        SourceCsClass::DeviceCmykDirect => {
            // Table 149 row 1: B = c_s for C/M/Y/K under OPM=0 or when
            // c_s ≠ 0 under OPM=1; B = c_b for c_s == 0 under OPM=1.
            // The §11.7.4.5 NOTE 1 explicitly restricts the OPM=1
            // preserve rule to the directly-specified-DeviceCMYK case.
            if opm == 1 && c_s == 0.0 {
                c_b
            } else {
                c_s
            }
        },
        SourceCsClass::OtherProcess => {
            // Table 149 row 2: B = c_s for every process colour
            // component of the group CS regardless of OPM.
            c_s
        },
        SourceCsClass::SeparationOrDeviceN => {
            // Table 149 row 3: process colour components preserve
            // backdrop. The named-spot lanes are handled by the spot
            // sidecar mirror, not by this per-process-channel pass.
            c_b
        },
    };
    let alpha = alpha.clamp(0.0, 1.0);
    alpha * b + (1.0 - alpha) * c_b
}

/// One ink channel after an overprinting paint of alpha `a_s` over a
/// backdrop whose alpha is `a_b`, as ink over the paper: `ink_b` is the
/// backdrop's ink premultiplied by `a_b` (what the sidecar holds), and so is
/// the result.
///
/// ISO 32000-1:2008 §11.3.6: where the backdrop has nothing there is nothing
/// for the blend function to read, so the paint shows as itself
/// (`B(0, c_s)` here, with no ink under it); where it has something the
/// §11.7.4.3 function reads it, and the two are weighted by `a_b`. A backdrop
/// that is opaque takes the one-step composition the opaque page always used.
fn overprint_channel_over(
    class: SourceCsClass,
    c_s: f32,
    ink_b: f32,
    a_b: f32,
    opm: u8,
    a_s: f32,
) -> f32 {
    if a_b >= 1.0 {
        return compose_overprint_channel(class, c_s, ink_b, opm, a_s);
    }
    let a_s = a_s.clamp(0.0, 1.0);
    let backdrop = if a_b > 0.0 {
        (ink_b / a_b).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let on_backdrop = compose_overprint_channel(class, c_s, backdrop, opm, 1.0);
    let on_nothing = compose_overprint_channel(class, c_s, 0.0, opm, 1.0);
    (1.0 - a_s) * ink_b + a_s * ((1.0 - a_b) * on_nothing + a_b * on_backdrop)
}

/// The ink of a pixel the sidecar holds over the paper, as the colour of a
/// pixel of alpha `alpha_byte` (a premultiplied pixel keeps the colour
/// without its alpha). Opaque pixels are returned as they are, clamped.
fn unpremultiply_ink(ink: [f32; 4], alpha_byte: u8) -> [f32; 4] {
    let alpha = alpha_byte as f32 / 255.0;
    if alpha >= 1.0 {
        return ink.map(|v| v.clamp(0.0, 1.0));
    }
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    ink.map(|v| (v / alpha).clamp(0.0, 1.0))
}

/// Write `rgb` as the colour of the pixel `px` (four bytes of a premultiplied
/// pixmap), scaled by the pixel's own alpha.
fn store_premultiplied_rgb(px: &mut [u8], rgb: [u8; 3]) {
    let alpha = px[3];
    for (dst, c) in px.iter_mut().zip(rgb) {
        *dst = if alpha == 255 {
            c
        } else {
            ((c as u32 * alpha as u32 + 127) / 255) as u8
        };
    }
}

/// How much a paint covered a pixel whose alpha went from `before` to
/// `after` (both 0..=1): `after = s + before (1 - s)`. A pixel that did not
/// change alpha (a paint drawn as an opaque replacement, or one rounded away)
/// is given the paint's own alpha.
fn paint_alpha_over_translucent(before: f32, after: f32, paint_alpha: f32) -> f32 {
    if before >= 1.0 || after <= before {
        return paint_alpha.clamp(0.0, 1.0);
    }
    ((after - before) / (1.0 - before)).clamp(0.0, 1.0)
}

/// The clip a form XObject's `/BBox` imposes on its own content, in device
/// space.
///
/// ISO 32000-1:2008 §8.10.2 step (c): the form's bounding box, "mapped
/// through Matrix", is intersected with the current clipping path before the
/// content stream runs, and content outside it "shall not be painted". The
/// box is given in form space, so `transform` must already carry the parent
/// transform concatenated with `/Matrix`.
///
/// `None` when the form declares no box, when the box is degenerate (a zero
/// extent describes nothing, and clipping everything away would erase content
/// the file plainly meant to draw), or when the mask cannot be allocated.
/// §7.9.5 lets a rectangle be written on either diagonal, so the corners are
/// normalised rather than trusted.
/// ISO 32000-1:2008 §12.5.5 — fit an annotation's appearance stream to its
/// `/Rect`.
///
/// The appearance is a form XObject and carries its own coordinate system.
/// The spec's algorithm is: map the four corners of `/BBox` through `/Matrix`
/// and take the smallest upright rectangle enclosing them (the *transformed
/// appearance box*), then compute the matrix `A` that maps that rectangle onto
/// `/Rect`. Rendering the form under `A` — `/Matrix` is concatenated by the
/// form renderer itself — puts the appearance where the annotation says it is,
/// at the size the annotation says it is.
///
/// Returns `None` when the form declares no usable `/BBox`, or when the
/// transformed box is degenerate on either axis: the spec performs no scaling
/// in that case, and the caller keeps its plain translation to the rectangle's
/// lower-left corner.
/// The outcome of fitting an appearance's `/BBox` onto its `/Rect`.
///
/// The three cases need different handling and collapsing them into one
/// `Option` hid that: a missing `/BBox` is a malformed appearance worth
/// recovering from, while a zero-area one is a well-formed appearance that
/// asks to show nothing, and painting the latter at its natural scale flooded
/// the page — the very failure §12.5.5's fit exists to prevent, reached by the
/// fallback rather than by the fit.
enum AppearanceFit {
    /// §12.5.5's matrix A, mapping the transformed appearance box onto `/Rect`.
    Fit(Transform),
    /// The transformed box has zero area. There is no scale to compute, and
    /// Table 95 makes `/BBox` a clip, so nothing is visible either way.
    Degenerate,
    /// No usable `/BBox`. Table 95 requires one, so this is malformed; the
    /// caller falls back to translating to `/Rect`'s corner as it always did.
    Unknown,
}

/// `dict` with its `/BBox` and `/Matrix` resolved, entries included, where
/// they are indirect (§7.3.10).
fn with_direct_geometry(
    dict: &std::collections::HashMap<String, Object>,
    doc: &PdfDocument,
) -> std::collections::HashMap<String, Object> {
    let mut out = dict.clone();
    for key in ["BBox", "Matrix"] {
        let Some(value) = dict.get(key).and_then(|v| doc.resolve_object(v).ok()) else {
            continue;
        };
        let value = match value {
            Object::Array(items) => Object::Array(
                items
                    .iter()
                    .map(|i| doc.resolve_object(i).unwrap_or_else(|_| i.clone()))
                    .collect(),
            ),
            other => other,
        };
        out.insert(key.to_string(), value);
    }
    out
}

/// `page` for an annotation that does not rotate with the page (Table 165,
/// NoRotate): the point `(x, y)` of default user space — the rectangle's
/// upper-left corner — stays where `page` puts it, and the space around it
/// is drawn at `page`'s scale with no rotation, y up as on an unrotated
/// page.
fn unrotated_about(page: Transform, x: f32, y: f32) -> Transform {
    let mut corner = [tiny_skia::Point::from_xy(x, y)];
    page.map_points(&mut corner);
    let scale = (page.sx * page.sy - page.kx * page.ky).abs().sqrt();
    Transform::from_row(scale, 0.0, 0.0, -scale, corner[0].x, corner[0].y).pre_translate(-x, -y)
}

/// The rectangle a watermark annotation with /FixedPrint is fitted to
/// (§12.5.6.22, Table 191): its /Rect translated to the origin, transformed
/// by the dictionary's /Matrix (default identity), the upright box around the
/// result, then moved by /H and /V, fractions of the media box's width and
/// height. `None` without /FixedPrint.
fn watermark_fixed_print_rect(
    annot: &std::collections::HashMap<String, Object>,
    rect: &[f64; 4],
    media: (f32, f32, f32, f32),
    doc: &PdfDocument,
) -> Option<[f64; 4]> {
    let fixed = doc.resolve_object(annot.get("FixedPrint")?).ok()?;
    let fixed = fixed.as_dict()?;
    let num = |o: &Object| o.as_real().or_else(|| o.as_integer().map(|i| i as f64));
    let m: Vec<f64> = fixed
        .get("Matrix")
        .and_then(|o| o.as_array())
        .map(|a| a.iter().filter_map(num).collect())
        .filter(|v: &Vec<f64>| v.len() == 6 && v.iter().all(|x| x.is_finite()))
        .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let (w, h) = ((rect[2] - rect[0]).abs(), (rect[3] - rect[1]).abs());
    let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .map(|(x, y)| (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]));
    let fraction = |key: &str| {
        fixed
            .get(key)
            .and_then(num)
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
    };
    let dx = fraction("H") * (media.2 - media.0) as f64;
    let dy = fraction("V") * (media.3 - media.1) as f64;
    let xs = corners.map(|c| c.0);
    let ys = corners.map(|c| c.1);
    let min = |v: [f64; 4]| v.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = |v: [f64; 4]| v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    Some([min(xs) + dx, min(ys) + dy, max(xs) + dx, max(ys) + dy])
}

fn appearance_fit_matrix(
    dict: &std::collections::HashMap<String, Object>,
    rect: &[f64; 4],
) -> AppearanceFit {
    let Some(Object::Array(arr)) = dict.get("BBox") else {
        return AppearanceFit::Unknown;
    };
    let n = |a: &Vec<Object>, i: usize| -> Option<f32> {
        match a.get(i) {
            Some(Object::Real(v)) => Some(*v as f32),
            Some(Object::Integer(v)) => Some(*v as f32),
            _ => None,
        }
    };
    let (Some(bx0), Some(by0), Some(bx1), Some(by1)) = (n(arr, 0), n(arr, 1), n(arr, 2), n(arr, 3))
    else {
        return AppearanceFit::Unknown;
    };

    // §7.9.5: a rectangle may be written on either diagonal.
    let (bx0, bx1) = (bx0.min(bx1), bx0.max(bx1));
    let (by0, by1) = (by0.min(by1), by0.max(by1));

    let matrix = match dict.get("Matrix") {
        Some(Object::Array(m)) if m.len() >= 6 => Transform::from_row(
            n(m, 0).unwrap_or(1.0),
            n(m, 1).unwrap_or(0.0),
            n(m, 2).unwrap_or(0.0),
            n(m, 3).unwrap_or(1.0),
            n(m, 4).unwrap_or(0.0),
            n(m, 5).unwrap_or(0.0),
        ),
        _ => Transform::identity(),
    };

    let mut corners = [
        tiny_skia::Point::from_xy(bx0, by0),
        tiny_skia::Point::from_xy(bx1, by0),
        tiny_skia::Point::from_xy(bx1, by1),
        tiny_skia::Point::from_xy(bx0, by1),
    ];
    matrix.map_points(&mut corners);
    let tx0 = corners.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
    let tx1 = corners
        .iter()
        .map(|p| p.x)
        .fold(f32::NEG_INFINITY, f32::max);
    let ty0 = corners.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let ty1 = corners
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max);
    if !(tx0.is_finite() && tx1.is_finite() && ty0.is_finite() && ty1.is_finite()) {
        return AppearanceFit::Unknown;
    }
    let (tw, th) = (tx1 - tx0, ty1 - ty0);
    if tw.abs() <= f32::EPSILON || th.abs() <= f32::EPSILON {
        return AppearanceFit::Degenerate;
    }

    let (rx0, rx1) = (rect[0].min(rect[2]) as f32, rect[0].max(rect[2]) as f32);
    let (ry0, ry1) = (rect[1].min(rect[3]) as f32, rect[1].max(rect[3]) as f32);
    let (sx, sy) = ((rx1 - rx0) / tw, (ry1 - ry0) / th);
    if !sx.is_finite() || !sy.is_finite() {
        return AppearanceFit::Unknown;
    }
    AppearanceFit::Fit(Transform::from_row(sx, 0.0, 0.0, sy, rx0 - sx * tx0, ry0 - sy * ty0))
}

/// Intersect a form's own `/BBox` clip with the clip in force at its `Do`.
///
/// ISO 32000-1:2008 §8.10.2 lists what invoking a form does to the graphics
/// state, and clipping the form to its `/BBox` is *in addition to* the current
/// clipping path — §8.5.4 makes the clip cumulative: a new path "shall be
/// intersected with the current clipping path". The caller's clip was being
/// dropped at the form boundary, so a form invoked inside a `re W n` painted
/// across everything the clip was there to exclude.
fn intersect_clips(
    own: Option<tiny_skia::Mask>,
    caller: Option<&tiny_skia::Mask>,
) -> Option<tiny_skia::Mask> {
    match (own, caller) {
        (Some(mut m), Some(c)) => {
            for (mv, cv) in m.data_mut().iter_mut().zip(c.data().iter()) {
                *mv = (*mv).min(*cv);
            }
            Some(m)
        },
        (Some(m), None) => Some(m),
        (None, Some(c)) => Some(c.clone()),
        (None, None) => None,
    }
}

/// Half the widest line width an appearance stream sets, in the form's own
/// coordinate space — the margin its `/BBox` clip needs so a stroke centred on
/// the boundary survives whole.
///
/// §8.4.3.2 gives line width in user space and makes 1.0 the initial value, so
/// a stream that never sets `w` still strokes a unit-wide line and still needs
/// half a unit. Widths are taken as set rather than tracked through `q`/`Q`:
/// the maximum over the stream bounds every stroke it can draw, which is all
/// the clip needs, and it cannot under-admit.
///
/// A stream that strokes nothing is padded anyway. That costs at most half a
/// unit of slack on a box whose purpose is to exclude content placed outside
/// it, which in practice sits far more than a stroke width out.
fn appearance_bbox_clip_pad(data: &[u8]) -> f32 {
    let Ok(ops) = parse_content_stream(data) else {
        return 0.5;
    };
    let mut widest = 1.0f32;
    for op in &ops {
        if let Operator::SetLineWidth { width } = op {
            let w = *width;
            if w.is_finite() && w > widest {
                widest = w;
            }
        }
    }
    widest / 2.0
}

/// The clip a form XObject's `/BBox` defines, with an extra margin in the
/// form's own coordinate space added on every side.
///
/// §12.5.5 scales an appearance's `/BBox` to fill `/Rect`, so a stroke centred
/// on the boundary is half outside the box by construction — producers draw
/// field borders exactly there (`1 w 0 G 0 0 149.9998 22 re S` inside a
/// `/BBox [0 0 150 22]`). Clipping at the edge halves such a stroke and a
/// black border renders pale. Passing half the widest line width the stream
/// sets admits the whole stroke while still discarding content that lies
/// outside by more than a stroke — which is what `/BBox` is for (Table 95:
/// "shall be used to clip the form XObject").
/// The device-pixel rectangle `(x, y, width, height)` a transparency group
/// can paint: its form's `/BBox` under `transform`, grown by one pixel on
/// each side and intersected with the page. `None` when the box is missing
/// or unusable, when it covers more than half the page (a page-sized group
/// pixmap costs no more then), or when the intersection is empty.
fn group_device_bounds(
    dict: &std::collections::HashMap<String, Object>,
    transform: Transform,
    page_w: u32,
    page_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    let Some(Object::Array(arr)) = dict.get("BBox") else {
        return None;
    };
    if arr.len() < 4 {
        return None;
    }
    let n = |i: usize| -> Option<f32> {
        match arr.get(i) {
            Some(Object::Real(v)) => Some(*v as f32),
            Some(Object::Integer(v)) => Some(*v as f32),
            _ => None,
        }
    };
    let (x0, y0, x1, y1) = (n(0)?, n(1)?, n(2)?, n(3)?);
    let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
    let (mut minx, mut miny, mut maxx, mut maxy) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for (x, y) in corners {
        let mut p = tiny_skia::Point { x, y };
        transform.map_point(&mut p);
        if !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        minx = minx.min(p.x);
        miny = miny.min(p.y);
        maxx = maxx.max(p.x);
        maxy = maxy.max(p.y);
    }
    let gx = (minx.floor() - 1.0).max(0.0);
    let gy = (miny.floor() - 1.0).max(0.0);
    let gx1 = (maxx.ceil() + 1.0).min(page_w as f32);
    let gy1 = (maxy.ceil() + 1.0).min(page_h as f32);
    if gx1 <= gx || gy1 <= gy {
        return None;
    }
    let (gw, gh) = ((gx1 - gx) as u32, (gy1 - gy) as u32);
    if (gw as u64) * (gh as u64) * 2 > (page_w as u64) * (page_h as u64) {
        return None;
    }
    Some((gx as u32, gy as u32, gw, gh))
}

/// The rectangle `(x, y, width, height)` of pixels with any alpha in
/// `pixmap`, or `None` when it is wholly transparent.
fn painted_bounds(pixmap: &Pixmap) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    let data = pixmap.data();
    let mut y0 = None;
    let mut y1 = 0usize;
    let (mut x0, mut x1) = (w, 0usize);
    for y in 0..h {
        let row = &data[y * w * 4..(y + 1) * w * 4];
        let alphas = row.iter().skip(3).step_by(4);
        let first = alphas.clone().position(|&a| a != 0);
        let Some(first) = first else { continue };
        let last = w - 1 - alphas.rev().position(|&a| a != 0).unwrap_or(0);
        y0.get_or_insert(y);
        y1 = y;
        x0 = x0.min(first);
        x1 = x1.max(last);
    }
    let y0 = y0?;
    Some((x0 as u32, y0 as u32, (x1 - x0 + 1) as u32, (y1 - y0 + 1) as u32))
}

/// The `width × height` window of `mask` at `(x, y)` as a mask of its own.
fn crop_mask(mask: &tiny_skia::Mask, x: u32, y: u32, width: u32, height: u32) -> tiny_skia::Mask {
    let mut out = tiny_skia::Mask::new(width, height).expect("non-zero mask dimensions");
    let mw = mask.width() as usize;
    let src = mask.data();
    let dst = out.data_mut();
    for row in 0..height as usize {
        let sy = y as usize + row;
        if sy >= mask.height() as usize {
            break;
        }
        let s0 = sy * mw + x as usize;
        let n = (width as usize).min(mw.saturating_sub(x as usize));
        dst[row * width as usize..row * width as usize + n].copy_from_slice(&src[s0..s0 + n]);
    }
    out
}

/// Remove a non-isolated group's backdrop (ISO 32000-1 §11.4.4): `group`
/// holds the colours its members made over `backdrop` (Cn, αn), `alone` the
/// same members over transparency, whose alpha is the group's own (αgn).
/// The result, in `group`, is the group's colour with the backdrop's share
/// taken out, `C = (Cn − φb·C0) / (1 − φb)` with `φb = (1 − αgn)·α0 / αn`,
/// at alpha αgn, ready to be composited onto the parent under the group's
/// alpha and blend mode. All three are premultiplied RGBA of one size.
fn remove_group_backdrop(group: &mut Pixmap, backdrop: &Pixmap, alone: &Pixmap) {
    let alone = alone.data();
    let backdrop = backdrop.data();
    for (i, px) in group
        .data_mut()
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        let o = i * 4;
        let agn = alone[o + 3] as f32 / 255.0;
        let an = px[3] as f32 / 255.0;
        if agn <= 0.0 || an <= 0.0 {
            px.copy_from_slice(&[0, 0, 0, 0]);
            continue;
        }
        let a0 = backdrop[o + 3] as f32 / 255.0;
        let phi = (1.0 - agn) * a0 / an;
        for c in 0..3 {
            let cn = px[c] as f32 / 255.0 / an;
            let c0 = if a0 > 0.0 {
                backdrop[o + c] as f32 / 255.0 / a0
            } else {
                0.0
            };
            let cg = if 1.0 - phi > 1e-6 {
                ((cn - phi * c0) / (1.0 - phi)).clamp(0.0, 1.0)
            } else {
                cn.clamp(0.0, 1.0)
            };
            px[c] = (cg * agn * 255.0).round() as u8;
        }
        px[3] = (agn * 255.0).round() as u8;
    }
}

/// How many non-isolated transparency groups, nested one in another and each
/// composited under an alpha or blend mode, keep their backdrop by rendering
/// twice (see `alone_pass_depth`). Every level renders the levels inside it
/// once more, so the work grows with the square of the depth; past this a
/// group is rendered against transparency, and the page reports it.
const MAX_TWO_PASS_GROUP_DEPTH: u32 = 4;

/// Copy the window of `page` at `(x, y)` sized like `dst` into `dst`.
fn copy_rect_from_page(page: &Pixmap, x: u32, y: u32, dst: &mut Pixmap) {
    let (pw, dw, dh) = (page.width() as usize, dst.width() as usize, dst.height() as usize);
    let src = page.data();
    let out = dst.data_mut();
    for row in 0..dh {
        let sy = y as usize + row;
        if sy >= page.height() as usize {
            break;
        }
        let n = dw.min(pw.saturating_sub(x as usize));
        let s0 = (sy * pw + x as usize) * 4;
        out[row * dw * 4..(row * dw + n) * 4].copy_from_slice(&src[s0..s0 + n * 4]);
    }
}

/// Copy `src` into `page` at `(x, y)`, replacing the pixels there.
fn copy_rect_to_page(src: &Pixmap, page: &mut Pixmap, x: u32, y: u32) {
    let (pw, ph, sw, sh) = (
        page.width() as usize,
        page.height() as usize,
        src.width() as usize,
        src.height() as usize,
    );
    let data = src.data();
    let out = page.data_mut();
    for row in 0..sh {
        let dy = y as usize + row;
        if dy >= ph {
            break;
        }
        let n = sw.min(pw.saturating_sub(x as usize));
        let d0 = (dy * pw + x as usize) * 4;
        out[d0..d0 + n * 4].copy_from_slice(&data[row * sw * 4..(row * sw + n) * 4]);
    }
}

fn form_bbox_clip_padded(
    dict: &std::collections::HashMap<String, Object>,
    pixmap: &Pixmap,
    transform: Transform,
    pad: f32,
) -> Option<tiny_skia::Mask> {
    let Some(Object::Array(arr)) = dict.get("BBox") else {
        return None;
    };
    if arr.len() < 4 {
        return None;
    }
    let n = |i: usize| -> Option<f32> {
        match arr.get(i) {
            Some(Object::Real(v)) => Some(*v as f32),
            Some(Object::Integer(v)) => Some(*v as f32),
            _ => None,
        }
    };
    let (x0, y0, x1, y1) = (n(0)?, n(1)?, n(2)?, n(3)?);
    // A zero extent on either axis bounds no region, so the clip hides the
    // whole form (Table 95: the box clips it), as poppler paints it.
    if (x1 - x0).abs() <= f32::EPSILON || (y1 - y0).abs() <= f32::EPSILON {
        return tiny_skia::Mask::new(pixmap.width(), pixmap.height());
    }
    let pad = if pad.is_finite() && pad > 0.0 {
        pad
    } else {
        0.0
    };
    let rect = tiny_skia::Rect::from_ltrb(
        x0.min(x1) - pad,
        y0.min(y1) - pad,
        x0.max(x1) + pad,
        y0.max(y1) + pad,
    )?;

    // Grow the box by half a device pixel before rasterising it.
    //
    // The clip exists to exclude content that lies outside the form's own
    // box, and at that job a half-pixel makes no difference. What it does
    // avoid is attenuating the boundary twice: a producer routinely sizes the
    // /BBox to exactly the geometry inside it, so the edge pixels are already
    // partially covered by the content's own antialiasing, and multiplying
    // that by the clip's partial coverage darkens — or here, lightens — a
    // one-pixel ring that no other renderer touches.
    //
    // Measured on a luminosity soft mask whose /BBox maps to exactly the outer
    // extent of the stroke it bounds: with the clip we sat 0.54 grey levels
    // off MuPDF, without it 0.06. Rasterising non-antialiased instead makes it
    // worse (0.68), because a box ending on a half-pixel then loses the whole
    // column rather than half of it.
    let inflate = {
        // Half a device pixel, expressed back in the box's own space.
        let sx = transform.sx.hypot(transform.ky).abs();
        let sy = transform.kx.hypot(transform.sy).abs();
        (
            if sx > f32::EPSILON { 0.5 / sx } else { 0.0 },
            if sy > f32::EPSILON { 0.5 / sy } else { 0.0 },
        )
    };
    let rect = tiny_skia::Rect::from_ltrb(
        rect.left() - inflate.0,
        rect.top() - inflate.1,
        rect.right() + inflate.0,
        rect.bottom() + inflate.1,
    )
    .unwrap_or(rect);

    let mut pb = PathBuilder::new();
    pb.push_rect(rect);
    let path = pb.finish()?;
    // A box whose device bounds cannot be rasterised is not a reason to erase
    // the form: the same asymmetry `apply_pending_clip` documents applies, and
    // resolving past an arithmetic limit must never paint less than the file
    // asked for when the limit, not the file, is what failed.
    if !device_bounds_rasterizable(&path, transform) {
        return None;
    }
    let mut mask = tiny_skia::Mask::new(pixmap.width(), pixmap.height())?;
    mask.fill_path(&path, tiny_skia::FillRule::Winding, true, transform);
    Some(mask)
}

/// Build a clip path deferred by a `W` that preceded its path.
///
/// ISO 32000-1:2008 §8.5.4: "The clipping path shall not be modified until the
/// succeeding path-painting operator." Called at each painting operator, just
/// before [`apply_pending_clip`], so the path is the one that operator is about
/// to paint.
///
/// A `W` whose path was already available is handled at `W` itself and leaves
/// `deferred` empty, so the ordinary case does not come through here at all.
/// The marker is only cleared once a path has actually been built from it: a
/// painting operator that still has no path leaves the `W` pending, which is
/// what lets `W` ... `n` ... `re` ... `f` clip the fill.
fn materialise_deferred_clip(
    pending_clip: &mut Option<(tiny_skia::Path, tiny_skia::FillRule)>,
    deferred: &mut Option<tiny_skia::FillRule>,
    current_path: &PathBuilder,
) {
    if pending_clip.is_some() {
        return;
    }
    let Some(rule) = *deferred else {
        return;
    };
    if let Some(path) = current_path.clone().finish() {
        *pending_clip = Some((path, rule));
        *deferred = None;
    } else if let Some(empty) = degenerate_clip_path(current_path) {
        *pending_clip = Some((empty, rule));
        *deferred = None;
    }
}

/// `existing` intersected with `path` under `transform`, computed only where
/// the path can have coverage.
///
/// This is `tiny_skia::Mask::intersect_path` — the path rasterised
/// antialiased, then `(a * b + 128 + ((a * b + 128) >> 8)) >> 8` per pixel —
/// with the work confined to the path's device bounds. The library
/// rasterises into a second surface-sized mask and multiplies every pixel of
/// the two, so a `re W n` inside a `q` cost three passes over the page
/// however small the rectangle; on a page of 72 form-field widgets, each
/// clipping to its own 140 x 20 pt box, that `n` was two thirds of what
/// every widget cost.
///
/// Byte-identical to the library call. Outside the path's bounds its coverage
/// is zero and the product is zero, which is what the fresh mask holds.
/// Inside, the path is rasterised with an integer pixel translation, and an
/// integer shift of an `f32` below 2^24 is exact, so the scan converter sees
/// the same fractional coordinates it would on the full surface and lays
/// down the same coverage; the bounds are grown a pixel each way so no
/// antialiased fringe is cut. `tests` pins the equality against the library
/// on a copy of the same mask. `None` when the path cannot be transformed,
/// and the caller falls back to the library.
fn intersect_mask_with_path(
    existing: &tiny_skia::Mask,
    path: &tiny_skia::Path,
    fill_rule: tiny_skia::FillRule,
    transform: Transform,
) -> Option<tiny_skia::Mask> {
    let (w, h) = (existing.width(), existing.height());
    // Above 8191 pixels the library rasterises in tiles; below 2^24 an
    // integer translation of an `f32` is exact. Outside either, the library
    // does the work so that the answer stays its own.
    const TILING_STARTS: u32 = 8192;
    const EXACT_SHIFT: f32 = 16_777_216.0;
    if w >= TILING_STARTS || h >= TILING_STARTS {
        return None;
    }
    let device_path = path.clone().transform(transform)?;
    let b = device_path.bounds();
    if [b.left(), b.top(), b.right(), b.bottom()]
        .iter()
        .any(|c| !c.is_finite() || c.abs() > EXACT_SHIFT)
    {
        return None;
    }
    let mut out = tiny_skia::Mask::new(w, h)?;
    let x0 = (b.left().floor() as i64 - 1).clamp(0, w as i64);
    let y0 = (b.top().floor() as i64 - 1).clamp(0, h as i64);
    let x1 = (b.right().ceil() as i64 + 1).clamp(0, w as i64);
    let y1 = (b.bottom().ceil() as i64 + 1).clamp(0, h as i64);
    if x1 <= x0 || y1 <= y0 {
        // The path misses the surface: nothing survives the intersection.
        return Some(out);
    }
    let (rw, rh) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let mut coverage = tiny_skia::Mask::new(rw, rh)?;
    coverage.fill_path(
        &device_path,
        fill_rule,
        true,
        Transform::from_translate(-(x0 as f32), -(y0 as f32)),
    );
    #[cfg(test)]
    CLIP_PIXELS_MULTIPLIED
        .fetch_add(u64::from(rw) * u64::from(rh), std::sync::atomic::Ordering::Relaxed);
    let (src, cov, dst) = (existing.data(), coverage.data(), out.data_mut());
    let (w, x0, y0, rw) = (w as usize, x0 as usize, y0 as usize, rw as usize);
    for row in 0..rh as usize {
        let page = (y0 + row) * w + x0;
        let cov_row = &cov[row * rw..(row + 1) * rw];
        let src_row = &src[page..page + rw];
        for ((d, s), c) in dst[page..page + rw].iter_mut().zip(src_row).zip(cov_row) {
            // tiny-skia's `premultiply_u8`.
            let prod = u32::from(*s) * u32::from(*c) + 128;
            *d = ((prod + (prod >> 8)) >> 8) as u8;
        }
    }
    Some(out)
}

/// Fewest saved graphics-state levels that may each hold their own clip mask,
/// however large the page (ISO 32000-1 Annex C Table C.1 asks a reader to
/// accommodate 28 levels of q/Q nesting).
const MIN_CLIP_MASK_DEPTH: usize = 32;

/// Memory the per-level clip masks of one page may take before clips deeper
/// than [`MIN_CLIP_MASK_DEPTH`] stop being kept.
const CLIP_MASK_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Saved graphics-state levels that may each hold their own clip mask on a
/// pixmap of this size: as many as fit in [`CLIP_MASK_BUDGET_BYTES`], never
/// fewer than [`MIN_CLIP_MASK_DEPTH`]. A fixed count ignores that a mask is a
/// byte per pixel, so it either wastes the budget on a small page or blows it
/// on a large one; a valid file nesting 40 clips on a small page must keep
/// all of them.
pub(crate) fn max_clip_mask_depth(width: u32, height: u32) -> usize {
    let mask_bytes = (width as usize).saturating_mul(height as usize).max(1);
    (CLIP_MASK_BUDGET_BYTES / mask_bytes).max(MIN_CLIP_MASK_DEPTH)
}

thread_local! {
    static EMPTY_CLIP_MASK: std::cell::RefCell<Option<Arc<tiny_skia::Mask>>> =
        const { std::cell::RefCell::new(None) };
}

/// One all-zero mask of this size, shared by every clip past
/// [`max_clip_mask_depth`].
pub(crate) fn shared_empty_mask(width: u32, height: u32) -> Option<Arc<tiny_skia::Mask>> {
    EMPTY_CLIP_MASK.with(|cell| {
        let mut cached = cell.borrow_mut();
        if !cached
            .as_ref()
            .is_some_and(|m| m.width() == width && m.height() == height)
        {
            *cached = tiny_skia::Mask::new(width, height).map(Arc::new);
        }
        cached.clone()
    })
}

fn apply_pending_clip(
    pending_clip: &mut Option<(tiny_skia::Path, tiny_skia::FillRule)>,
    clip_stack: &mut Vec<Option<Arc<tiny_skia::Mask>>>,
    pixmap: &Pixmap,
    base_transform: Transform,
    gs_stack: &GraphicsStateStack,
) {
    if let Some((path, fill_rule)) = pending_clip.take() {
        #[cfg(test)]
        APC_MATERIALIZED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let gs = gs_stack.current();
        let transform = combine_transforms(base_transform, &gs.ctm);

        // A clip path beyond f32 device precision cannot be rasterized, and
        // the two ways that happens need opposite answers.
        //
        // If the clip's device bounds miss the pixmap entirely, the file has
        // asked for a region containing none of the page. ISO 32000-1:2008
        // §8.5.4 says content outside the clipping path shall not be painted,
        // so the correct output is a blank page — and dropping the clip
        // produced the opposite, painting everything it was hiding. Annex C.1
        // does license having an arithmetic limit, but "an error occurs" is
        // not "discard the clip and paint what it was hiding"; resolving past
        // a limit must never be resolved in the direction that paints more.
        //
        // If the bounds are merely enormous but still reach the page, the clip
        // restricts nothing visible and discarding it is harmless — which is
        // the case the existing behaviour was written for, and an empty mask
        // there would wrongly erase every subsequent draw.
        if !device_bounds_rasterizable(&path, transform) {
            if super::device_bounds_miss_pixmap(&path, transform, pixmap.width(), pixmap.height()) {
                log::debug!(
                    "clip lies wholly off-pixmap and cannot be rasterized; clipping everything                      away: {:?}",
                    path.bounds()
                );
                // An all-zero mask: nothing subsequent paints, which is what a
                // clip excluding the whole page means.
                if let Some(empty) = tiny_skia::Mask::new(pixmap.width(), pixmap.height()) {
                    if let Some(slot) = clip_stack.last_mut() {
                        *slot = Some(Arc::new(empty));
                    }
                }
                return;
            }
            log::debug!("skipping clip beyond f32 device precision: {:?}", path.bounds());
            return;
        }

        // Each saved level whose clip narrows keeps a page-sized mask so that
        // `Q` restores the enclosing one; a stream nesting thousands of
        // levels held thousands of them. Past `max_clip_mask_depth` levels a
        // clip that would need a new mask gets one shared empty mask instead:
        // nothing deeper is painted — the direction a limit must err in,
        // painting less rather than more — and the loss is reported.
        let depth = clip_stack.len();
        let Some(slot) = clip_stack.last_mut() else {
            return;
        };
        let needs_new_mask = slot.as_ref().is_none_or(|m| Arc::strong_count(m) > 1);
        let max_depth = max_clip_mask_depth(pixmap.width(), pixmap.height());
        if depth > max_depth && needs_new_mask {
            let empty = shared_empty_mask(pixmap.width(), pixmap.height());
            if !slot
                .as_ref()
                .zip(empty.as_ref())
                .is_some_and(|(a, b)| Arc::ptr_eq(a, b))
            {
                report_skipped(format!(
                    "a clipping path nested {depth} graphics states deep, past the \
                     {max_depth} that are kept, is not applied; what it encloses is \
                     not painted"
                ));
            }
            *slot = empty;
            return;
        }
        match slot {
            // Intersect the new clip path into the current scope's mask.
            //
            // The result is a fresh mask, never a write through the handle:
            // `q` shares the mask with the enclosing scope rather than copying
            // it, so the handle here may still be the parent's, and
            // narrowing it in place would narrow the parent's clip too, where
            // §8.4.4 gives `Q` the job of restoring exactly the state `q`
            // saved. `tests/test_nested_clip_does_not_leak_into_the_enclosing_
            // scope.rs` is the assertion that fails if that is ever done.
            //
            // `intersect_mask_with_path` computes the product only over the
            // path's device bounds, so what this costs is one zeroed page-
            // sized allocation plus work proportional to the clip, not the
            // three full-page passes of `Arc::make_mut` (copy) followed by
            // `Mask::intersect_path` (rasterise a second page, multiply every
            // pixel) that a `re W n` inside a `q` used to pay however small the
            // rectangle. The library call remains the fallback for a
            // path the bounded form declines.
            Some(existing_mask) => {
                #[cfg(test)]
                if Arc::strong_count(existing_mask) > 1 {
                    CLIP_DEEP_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                match intersect_mask_with_path(existing_mask, &path, fill_rule, transform) {
                    Some(narrowed) => *existing_mask = Arc::new(narrowed),
                    None => Arc::make_mut(existing_mask)
                        .intersect_path(&path, fill_rule, true, transform),
                }
            },
            None => {
                let mut new_mask = tiny_skia::Mask::new(pixmap.width(), pixmap.height()).unwrap();
                new_mask.fill_path(&path, fill_rule, true, transform);
                *slot = Some(Arc::new(new_mask));
            },
        }
    }
}

/// What `build_axial_extend_clip` found for an axial shading.
enum AxialSlab {
    /// No slab clip is needed: `/Extend [true true]`, or a degenerate axis
    /// that carries the inherited mask through.
    NotNeeded,
    /// The slab, already intersected with the inherited mask.
    Clip(tiny_skia::Mask),
    /// `/Extend` names a side to leave unpainted but the slab cannot be built
    /// (a matrix with no usable inverse, or non-finite maths). Painting would
    /// leak past the axis ends, so the shading is not painted.
    Unbuildable,
}

/// Build the clip that ends an axial shading at `/Extend`: a
/// `tiny_skia::Mask` over the gradient slab. `AxialSlab::NotNeeded` for the
/// `[true true]` case (no clipping needed beyond the inherited
/// `clip_mask`, which the caller handles directly).
///
/// The slab is the strip between the two lines perpendicular to the
/// axis through `p0` and `p1`, taken in the shading's own space
/// (§8.7.4.5.3 defines t' there) and mapped to the page by `transform`.
/// Asymmetric extends paint the strip plus one half-plane past the extended
/// end. The returned mask is the intersection of the slab with the inherited
/// `clip_mask`.
fn build_axial_extend_clip(
    pixmap: &Pixmap,
    transform: Transform,
    p0: tiny_skia::Point,
    p1: tiny_skia::Point,
    extend_start: bool,
    extend_end: bool,
    inherited: Option<&tiny_skia::Mask>,
) -> AxialSlab {
    if extend_start && extend_end {
        return AxialSlab::NotNeeded;
    }

    // A matrix without a usable inverse cannot place the slab; the shading is
    // not painted rather than painted without its ends.
    let Some(inverse) = transform.invert() else {
        return AxialSlab::Unbuildable;
    };

    // Axis vector (shading space) and unit-normal perpendicular. A
    // degenerate axis (p0 ≈ p1) collapses to a zero-area gradient; no
    // valid slab can be constructed, so skip the extra clip and let
    // the inherited mask carry through.
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let len = (dx * dx + dy * dy).sqrt();
    if !len.is_finite() {
        return AxialSlab::Unbuildable;
    }
    if len < 1.0e-6 {
        return AxialSlab::NotNeeded;
    }
    let ux = dx / len;
    let uy = dy / len;
    // Perpendicular unit vector (rotated +90°).
    let px = -uy;
    let py = ux;

    // The slab must reach past the pixmap, whatever the matrix's scale: take
    // the pixmap corners back into shading space and use their farthest
    // distance from the axis start (plus the axis length) with a 4x margin.
    let (w, h) = (pixmap.width() as f32, pixmap.height() as f32);
    let mut reach = len;
    for (cx, cy) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
        let mut c = tiny_skia::Point { x: cx, y: cy };
        inverse.map_point(&mut c);
        let d = ((c.x - p0.x).powi(2) + (c.y - p0.y).powi(2)).sqrt();
        if !d.is_finite() {
            return AxialSlab::Unbuildable;
        }
        reach = reach.max(d);
    }
    let far = 4.0 * reach;
    if !far.is_finite() {
        return AxialSlab::Unbuildable;
    }
    let far_perp = far;
    let far_axis_start = if extend_start { far } else { 0.0 };
    let far_axis_end = if extend_end { far } else { 0.0 };

    // Four corners of the slab polygon, walking
    // (start_minus_perp, start_plus_perp, end_plus_perp, end_minus_perp)
    // so the polygon is convex / non-self-intersecting.
    let start_x = p0.x - far_axis_start * ux;
    let start_y = p0.y - far_axis_start * uy;
    let end_x = p1.x + far_axis_end * ux;
    let end_y = p1.y + far_axis_end * uy;
    let mut pb = PathBuilder::new();
    pb.move_to(start_x - far_perp * px, start_y - far_perp * py);
    pb.line_to(start_x + far_perp * px, start_y + far_perp * py);
    pb.line_to(end_x + far_perp * px, end_y + far_perp * py);
    pb.line_to(end_x - far_perp * px, end_y - far_perp * py);
    pb.close();
    let Some(path) = pb.finish() else {
        return AxialSlab::Unbuildable;
    };

    let Some(mut mask) = tiny_skia::Mask::new(pixmap.width(), pixmap.height()) else {
        return AxialSlab::Unbuildable;
    };
    guarded_mask_fill_path(&mut mask, &path, tiny_skia::FillRule::Winding, true, transform);
    AxialSlab::Clip(intersect_with_inherited(mask, inherited))
}

/// A type 3 shading's blend circles in shading space (ISO 32000-1:2008
/// §8.7.4.5.4): centre `c(s) = c0 + s(c1 − c0)`, radius `r(s) = r0 +
/// s(r1 − r0)`, painted for s in [0, 1], below 0 when `/Extend` names the
/// start and above 1 when it names the end, while `r(s) ≥ 0`.
struct RadialBlend {
    x0: f64,
    y0: f64,
    r0: f64,
    dx: f64,
    dy: f64,
    dr: f64,
    /// The s² coefficient of the circle equation; zero when one circle
    /// touches the other from inside.
    a: f64,
    flat: bool,
    extend_start: bool,
    extend_end: bool,
}

impl RadialBlend {
    /// `None` when both radii are zero, which paints nothing (Table 81).
    fn new(circles: [(f32, f32, f32); 2], extend_start: bool, extend_end: bool) -> Option<Self> {
        let [(x0, y0, r0), (x1, y1, r1)] =
            circles.map(|(x, y, r)| (f64::from(x), f64::from(y), f64::from(r)));
        if r0 <= 0.0 && r1 <= 0.0 {
            return None;
        }
        let (dx, dy, dr) = (x1 - x0, y1 - y0, r1 - r0);
        let a = dx * dx + dy * dy - dr * dr;
        Some(Self {
            x0,
            y0,
            r0,
            dx,
            dy,
            dr,
            a,
            flat: a.abs() <= 1e-9 * (dx * dx + dy * dy + dr * dr),
            extend_start,
            extend_end,
        })
    }

    /// The largest s whose painted blend circle passes through `(x, y)`:
    /// later circles paint over earlier ones. `None` when none does. The
    /// circle through a point is a root of a quadratic in s, as pdf.js and
    /// pdfium solve it.
    fn s_at(&self, x: f64, y: f64) -> Option<f64> {
        let allowed = |s: f64| {
            self.r0 + s * self.dr >= 0.0
                && (s >= 0.0 || self.extend_start)
                && (s <= 1.0 || self.extend_end)
        };
        let (qx, qy) = (x - self.x0, y - self.y0);
        let b = qx * self.dx + qy * self.dy + self.r0 * self.dr;
        let c = qx * qx + qy * qy - self.r0 * self.r0;
        if self.flat {
            let s = c / (2.0 * b);
            return (b != 0.0 && allowed(s)).then_some(s);
        }
        let disc = b * b - self.a * c;
        if disc < 0.0 {
            return None;
        }
        let root = disc.sqrt();
        let (s1, s2) = ((b + root) / self.a, (b - root) / self.a);
        let (hi, lo) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
        [hi, lo].into_iter().find(|&s| allowed(s))
    }
}

/// The colour of `ramp` at `s`, clamped to its ends.
fn ramp_colour(ramp: &[(f32, (f32, f32, f32, f32))], s: f32) -> (f32, f32, f32, f32) {
    let (first, last) = (ramp[0], ramp[ramp.len() - 1]);
    if s <= first.0 {
        return first.1;
    }
    for pair in ramp.windows(2) {
        let ((t0, c0), (t1, c1)) = (pair[0], pair[1]);
        if s <= t1 {
            let f = if t1 > t0 { (s - t0) / (t1 - t0) } else { 1.0 };
            return (
                c0.0 + (c1.0 - c0.0) * f,
                c0.1 + (c1.1 - c0.1) * f,
                c0.2 + (c1.2 - c0.2) * f,
                c0.3 + (c1.3 - c0.3) * f,
            );
        }
    }
    last.1
}

/// Shade a radial shading with an unextended side: each pixel takes the
/// ramp colour of the largest blend circle painted through it (four samples
/// a pixel), worked out in shading space through the inverse of
/// `transform` so a non-uniform matrix shades ellipses. The result is
/// composited under `blend_mode` and `clip_mask`.
fn paint_radial_blend_circles(
    pixmap: &mut Pixmap,
    blend: &RadialBlend,
    transform: Transform,
    ramp: &[(f32, (f32, f32, f32, f32))],
    blend_mode: tiny_skia::BlendMode,
    clip_mask: Option<&tiny_skia::Mask>,
) {
    // A singular matrix maps the shading to no area.
    let Some(inv) = transform.invert() else {
        return;
    };
    let (w, h) = (pixmap.width(), pixmap.height());
    let Some(mut shade) = Pixmap::new(w, h) else {
        return;
    };
    // Unextended at both ends, the circles stay inside the box around both
    // end circles; only that box's pixels need the test.
    let (mut col0, mut col1, mut row0, mut row1) = (0u32, w, 0u32, h);
    if !blend.extend_start && !blend.extend_end {
        let (x1, y1, r1) = (blend.x0 + blend.dx, blend.y0 + blend.dy, blend.r0 + blend.dr);
        let (lx, hx) = ((blend.x0 - blend.r0).min(x1 - r1), (blend.x0 + blend.r0).max(x1 + r1));
        let (ly, hy) = ((blend.y0 - blend.r0).min(y1 - r1), (blend.y0 + blend.r0).max(y1 + r1));
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for (cx, cy) in [(lx, ly), (hx, ly), (lx, hy), (hx, hy)] {
            let mut pt = tiny_skia::Point {
                x: cx as f32,
                y: cy as f32,
            };
            transform.map_point(&mut pt);
            min_x = min_x.min(pt.x);
            max_x = max_x.max(pt.x);
            min_y = min_y.min(pt.y);
            max_y = max_y.max(pt.y);
        }
        let clamp = |v: f32, hi: u32| (v.max(0.0) as u32).min(hi);
        col0 = clamp(min_x.floor() - 1.0, w);
        col1 = clamp(max_x.ceil() + 1.0, w);
        row0 = clamp(min_y.floor() - 1.0, h);
        row1 = clamp(max_y.ceil() + 1.0, h);
    }
    let data = shade.data_mut();
    for row in row0..row1 {
        for col in col0..col1 {
            let mut acc = [0.0f32; 4];
            for (ox, oy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                let (px, py) = (f64::from(col) + ox, f64::from(row) + oy);
                let x = f64::from(inv.sx) * px + f64::from(inv.kx) * py + f64::from(inv.tx);
                let y = f64::from(inv.ky) * px + f64::from(inv.sy) * py + f64::from(inv.ty);
                if let Some(s) = blend.s_at(x, y) {
                    let (r, g, b, a) = ramp_colour(ramp, (s as f32).clamp(0.0, 1.0));
                    acc[0] += r * a;
                    acc[1] += g * a;
                    acc[2] += b * a;
                    acc[3] += a;
                }
            }
            let i = ((row * w + col) * 4) as usize;
            for (k, v) in acc.iter().enumerate() {
                data[i + k] = ((v / 4.0).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    pixmap.draw_pixmap(
        0,
        0,
        shade.as_ref(),
        &tiny_skia::PixmapPaint {
            opacity: 1.0,
            blend_mode,
            quality: tiny_skia::FilterQuality::Nearest,
        },
        Transform::identity(),
        clip_mask,
    );
}

/// Multiply the per-pixel coverage of `mask` by the inherited
/// `clip_mask` so the gradient is bounded by both at once.
fn intersect_with_inherited(
    mut mask: tiny_skia::Mask,
    inherited: Option<&tiny_skia::Mask>,
) -> tiny_skia::Mask {
    if let Some(existing) = inherited {
        let data = mask.data_mut();
        let other = existing.data();
        // Both masks are sized to the pixmap, so the buffers match.
        let n = data.len().min(other.len());
        for i in 0..n {
            data[i] = ((data[i] as u32 * other[i] as u32) / 255) as u8;
        }
    }
    mask
}

/// Log and report content the page draws but the render leaves out, as a
/// [`WarningCategory::ContentSkipped`](crate::extractors::warnings::WarningCategory::ContentSkipped)
/// warning. `render_page` moves the notices raised during it onto the
/// document it rendered, so a caller learns the page has a hole in it —
/// `log::warn!` alone reaches nobody unless the host installed a logger.
/// `scale`, reduced if need be so a `page_w` × `page_h` page is at most
/// `budget` pixels. Keeps at least one pixel per axis.
pub(crate) fn fit_scale_to_budget(page_w: f32, page_h: f32, scale: f32, budget: u64) -> f32 {
    let budget = budget.max(1);
    let want = (f64::from(page_w) * f64::from(scale)).ceil()
        * (f64::from(page_h) * f64::from(scale)).ceil();
    if want <= budget as f64 {
        return scale;
    }
    let floor = 1.0 / page_w.max(page_h).max(1.0);
    let pixels = |s: f32| (page_w * s).ceil() as f64 * (page_h * s).ceil() as f64;
    let mut shrunk = (scale * (budget as f64 / want).sqrt() as f32).max(floor);
    // Rounding each side up can leave the product just over the budget.
    while shrunk > floor && pixels(shrunk) > budget as f64 {
        shrunk = (shrunk * 0.999).max(floor);
    }
    log::warn!(
        "page raster {:.0}x{:.0} ({want:.0} px) exceeds the {budget} px budget; rendering at \
         scale {shrunk} instead of {scale}. Raise RenderOptions::max_output_pixels to render \
         at full size.",
        f64::from(page_w) * f64::from(scale),
        f64::from(page_h) * f64::from(scale),
    );
    shrunk
}

/// Fold an isolated CMYK group's ink into its parent's sidecar where the
/// group painted, as the group pixmap is composited onto the parent (at the
/// group's alpha, under its blend mode, §11.3.4), so separations and later
/// paints see it. The group's colour is already in its pixmap; where a paint
/// left no ink in the group's sidecar (text, an image, a shading), the ink is
/// the pixmap's colour separated ([`backdrop_ink`]). Spot lanes, which only
/// ink paints write, are composited Normal or by a separable mode on their
/// complements.
#[allow(clippy::too_many_arguments)]
fn fold_cmyk_group_ink(
    group: &CmykSidecar,
    group_pixmap: &Pixmap,
    parent_pixmap: &Pixmap,
    page: Option<&mut CmykSidecar>,
    transform: &InkTransform,
    composite_alpha: f32,
    blend_mode: &str,
) {
    let Some(page) = page else {
        return;
    };
    // Sidecars are indexed by the pixmap's pixels.
    let dims = (group_pixmap.width(), group_pixmap.height());
    if group.dims() != dims
        || page.dims() != dims
        || (parent_pixmap.width(), parent_pixmap.height()) != dims
    {
        return;
    }
    let opacity = composite_alpha.clamp(0.0, 1.0);
    let n = (dims.0 as usize) * (dims.1 as usize);
    let (src_px, dst_px) = (group_pixmap.data(), parent_pixmap.data());
    let separable = crate::rendering::pdf_blend_mode_is_nonseparable(blend_mode).is_none();
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    for px in 0..n {
        let off = px * 4;
        let a_group = src_px[off + 3];
        if a_group == 0 {
            continue;
        }
        // Source: the group's ink, its alpha scaled by the group's opacity.
        let s = backdrop_ink(transform, &group.cmyk()[off..off + 4], &src_px[off..off + 4]);
        let s_straight = unpremultiply_ink(s, a_group);
        let a_s = a_group as f32 / 255.0 * opacity;
        // Backdrop: the parent's ink as it shows.
        let d = backdrop_ink(transform, &page.cmyk()[off..off + 4], &dst_px[off..off + 4]);
        let a_b = dst_px[off + 3] as f32 / 255.0;
        let blended = crate::rendering::sidecar::blend_cmyk(
            blend_mode,
            unpremultiply_ink(d, dst_px[off + 3]),
            s_straight,
        );
        let plane = page.cmyk_mut();
        for i in 0..4 {
            let mixed = (1.0 - a_b) * s_straight[i] + a_b * blended[i];
            plane[off + i] = q((1.0 - a_s) * d[i] + a_s * mixed);
        }
    }
    let spots = group.spot_names().len();
    if spots == 0 || page.spot_names() != group.spot_names() {
        return;
    }
    for lane in 0..spots {
        let (Some(src), Some(dst)) = (group.spot_plane(lane), page.spot_plane_mut(lane)) else {
            continue;
        };
        for px in 0..n.min(src.len()).min(dst.len()) {
            let a_group = src_px[px * 4 + 3];
            if a_group == 0 {
                continue;
            }
            let a_s = a_group as f32 / 255.0 * opacity;
            // The group's tint as it shows, and the parent's under it.
            let s = (src[px] as f32 / a_group as f32).clamp(0.0, 1.0);
            let d = dst[px] as f32 / 255.0;
            let mixed = if separable {
                1.0 - crate::rendering::sidecar::separable_blend(blend_mode, 1.0 - d, 1.0 - s)
            } else {
                s
            };
            dst[px] = q((1.0 - a_s) * d + a_s * mixed);
        }
    }
}

/// Write a CMYK group's ink (`sidecar`) into its pixmap as colour where
/// `painted` (a nested group just composited onto it) has coverage: the
/// composite there is the one made in CMYK, not the RGB one.
fn show_cmyk_ink(
    pixmap: &mut Pixmap,
    sidecar: &CmykSidecar,
    painted: &Pixmap,
    transform: &InkTransform,
) {
    let dims = (pixmap.width(), pixmap.height());
    if sidecar.dims() != dims || (painted.width(), painted.height()) != dims {
        return;
    }
    let (ink, painted) = (sidecar.cmyk(), painted.data());
    let dest = pixmap.data_mut();
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    for off in (0..dest.len()).step_by(4) {
        if painted[off + 3] == 0 || dest[off + 3] == 0 {
            continue;
        }
        let mirrored =
            [ink[off], ink[off + 1], ink[off + 2], ink[off + 3]].map(|v| v as f32 / 255.0);
        let shown = unpremultiply_ink(mirrored, dest[off + 3]);
        let rgb = transform.convert_cmyk_pixel(q(shown[0]), q(shown[1]), q(shown[2]), q(shown[3]));
        store_premultiplied_rgb(&mut dest[off..off + 4], rgb);
    }
}

/// A pixel's ink, premultiplied by its alpha: the sidecar's (`ink`) where it
/// gives the colour the pixmap shows (`px`, premultiplied RGBA), else the
/// pixmap's colour separated by black generation and undercolour removal
/// (§10.3.4). The pixmap is the composite; the sidecar mirrors only the paints
/// that write ink into it (paths), so where text, an image or a shading was
/// painted over them the two differ and the pixmap is right.
fn backdrop_ink(transform: &InkTransform, ink: &[u8], px: &[u8]) -> [f32; 4] {
    let mirrored = [ink[0], ink[1], ink[2], ink[3]].map(|v| v as f32 / 255.0);
    let alpha = px[3] as f32 / 255.0;
    if alpha <= 0.0 {
        return mirrored;
    }
    let shown = unpremultiply_ink(mirrored, px[3]);
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let rgb = transform.convert_cmyk_pixel(q(shown[0]), q(shown[1]), q(shown[2]), q(shown[3]));
    // Compared as the pixmap stores them, premultiplied: a few levels is
    // rounding (and a profile's round trip), more is another paint.
    let off = (0..3)
        .map(|i| (px[i] as f32 - rgb[i] as f32 * alpha).abs())
        .fold(0.0f32, f32::max);
    if off <= 8.0 {
        return mirrored;
    }
    let straight = |c: u8| (c as f32 / 255.0 / alpha).clamp(0.0, 1.0);
    let (c, m, y, k) = crate::content::graphics_state::separate_rgb(
        (straight(px[0]), straight(px[1]), straight(px[2])),
        None,
        None,
    );
    [c * alpha, m * alpha, y * alpha, k * alpha]
}

/// A CMYK-to-RGB conversion: a CMM transform, or the process-ink model.
struct InkTransform(Option<std::sync::Arc<crate::color::Transform>>);

impl InkTransform {
    fn convert_cmyk_pixel(&self, c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
        match &self.0 {
            Some(t) => t.convert_cmyk_pixel(c, m, y, k),
            None => {
                let f = |v: u8| v as f32 / 255.0;
                let (r, g, b) = crate::color::cmyk_to_rgb(f(c), f(m), f(y), f(k));
                let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                [q(r), q(g), q(b)]
            },
        }
    }
}

/// Whether a group's `/CS` is a four-component (CMYK) space: DeviceCMYK or
/// an ICCBased space of four components.
fn cmyk_blending_space(doc: &PdfDocument, cs: &Object) -> bool {
    let Ok(cs) = doc.resolve_object(cs) else {
        return false;
    };
    match &cs {
        Object::Name(n) => matches!(n.as_str(), "DeviceCMYK" | "CMYK"),
        Object::Array(a) => match a.first().and_then(Object::as_name) {
            Some("DeviceCMYK" | "CMYK") => true,
            Some("ICCBased") => {
                a.get(1)
                    .and_then(|p| doc.resolve_object(p).ok())
                    .and_then(|p| match p {
                        Object::Stream { dict, .. } => dict.get("N").and_then(Object::as_integer),
                        _ => None,
                    })
                    == Some(4)
            },
            _ => false,
        },
        _ => false,
    }
}

/// The name of a transparency group's blending space (§11.6.6) when it is
/// not an RGB space, which the renderer composites in. DeviceRGB, CalRGB and
/// a three-component ICC profile are RGB; anything else is named.
fn non_rgb_blending_space(doc: &PdfDocument, cs: &Object) -> Option<String> {
    let cs = doc.resolve_object(cs).ok()?;
    let (family, params) = match &cs {
        Object::Name(n) => (n.as_str(), None),
        Object::Array(a) => (a.first()?.as_name()?, a.get(1)),
        _ => return None,
    };
    let rgb = match family {
        "DeviceRGB" | "CalRGB" | "RGB" => true,
        "ICCBased" => {
            params
                .and_then(|p| doc.resolve_object(p).ok())
                .and_then(|p| match p {
                    Object::Stream { dict, .. } => dict.get("N").and_then(Object::as_integer),
                    _ => None,
                })
                == Some(3)
        },
        _ => false,
    };
    (!rgb).then(|| family.to_string())
}

pub(crate) fn report_skipped(message: String) {
    crate::extractors::warnings::report_content_skipped(message);
}

thread_local! {
    /// (current depth, steps taken since the outermost one began).
    static RESOURCE_NESTING: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// How deep colour spaces and functions may nest inside one another — an
/// `/Indexed` base, a `/Separation` alternate, a stitching function's
/// `/Functions`. Real resources nest two or three deep.
const MAX_RESOURCE_NESTING: u32 = 32;

/// How many nested steps one outermost resource may take in all. A resource
/// that lists itself twice doubles its steps at every level, which a depth
/// bound alone would let run to 2^32.
const MAX_RESOURCE_STEPS: u32 = 4096;

/// One level of colour-space or function nesting, released on drop.
///
/// These resources may be indirect, so one can name itself as its own
/// alternate or subfunction, and following that recursed until the stack ran
/// out. Each recursive step takes a guard; past [`MAX_RESOURCE_NESTING`]
/// levels, or [`MAX_RESOURCE_STEPS`] steps under one outermost resource, the
/// step is refused and `what` reported, and the caller falls back.
pub(crate) struct NestingGuard(());

impl NestingGuard {
    pub(crate) fn enter(what: &str) -> Option<Self> {
        let (depth, steps) = RESOURCE_NESTING.with(|d| d.get());
        let steps = if depth == 0 { 0 } else { steps };
        if depth >= MAX_RESOURCE_NESTING || steps >= MAX_RESOURCE_STEPS {
            report_skipped(format!(
                "{what} nests deeper, or branches further, than any resource that does not \
                 contain itself; it is not followed further"
            ));
            return None;
        }
        RESOURCE_NESTING.with(|d| d.set((depth + 1, steps + 1)));
        Some(Self(()))
    }
}

impl Drop for NestingGuard {
    fn drop(&mut self) {
        RESOURCE_NESTING.with(|d| {
            let (depth, steps) = d.get();
            d.set((depth.saturating_sub(1), steps));
        });
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_a_turned_image_shrinks_to_its_footprint_and_is_never_enlarged() {
        // A quarter turn: the width edge runs down the device, 100 long.
        let turned = Transform::from_row(0.0, 100.0, -300.0, 0.0, 400.0, 0.0);
        assert_eq!(turned_downscale_target(turned, 400, 300), Some((100, 300)));
        let big = Transform::from_row(0.0, 800.0, -600.0, 0.0, 600.0, 0.0);
        assert_eq!(turned_downscale_target(big, 400, 300), None);
        let slight = Transform::from_row(0.0, 380.0, -290.0, 0.0, 290.0, 0.0);
        assert_eq!(turned_downscale_target(slight, 400, 300), None);
        // Never enlarged on the axis that grows.
        let mixed = Transform::from_row(0.0, 10.0, -60.0, 0.0, 60.0, 0.0);
        assert_eq!(turned_downscale_target(mixed, 40, 30), Some((10, 30)));
        // An edge far longer than the page is not capped by it.
        let off_page = Transform::from_row(0.0, 5000.0, -50.0, 0.0, 50.0, 0.0);
        assert_eq!(turned_downscale_target(off_page, 6000, 400), Some((5000, 50)));
    }

    #[test]
    fn test_render_options_from_json_set_each_key_and_refuse_unknown_ones() {
        let mut o = RenderOptions::with_dpi(72);
        o.apply_json(&serde_json::json!({
            "format": "jpeg", "background": [0.0, 0.5, 1.0, 1.0],
            "render_annotations": false, "jpeg_quality": 40,
            "excluded_layers": ["Notes"]
        }))
        .unwrap();
        assert_eq!(o.format, ImageFormat::Jpeg);
        assert_eq!(o.background, Some([0.0, 0.5, 1.0, 1.0]));
        assert!(!o.render_annotations);
        assert_eq!(o.jpeg_quality, 40);
        assert!(o.excluded_layers.contains("Notes"));
        o.apply_json(&serde_json::json!({ "transparent": true }))
            .unwrap();
        assert_eq!(o.background, None);
        for bad in [
            serde_json::json!({ "dpi": 300 }),
            serde_json::json!({ "jpeg_quality": 0 }),
            serde_json::json!({ "background": [2.0, 0.0, 0.0, 1.0] }),
            serde_json::json!({ "format": "gif" }),
            serde_json::json!([1]),
        ] {
            let before = o.clone();
            assert!(o.apply_json(&bad).is_err(), "{bad} was accepted");
            assert_eq!(o.format, before.format);
        }
    }
    #[test]
    fn test_a_shading_ramp_of_one_stop_is_that_colour_throughout() {
        let red = (1.0, 0.0, 0.0, 1.0);
        assert!(shading_ramp(None).is_none());
        assert!(shading_ramp(Some(Vec::new())).is_none());
        assert_eq!(shading_ramp(Some(vec![(0.4, red)])), Some(vec![(0.0, red), (1.0, red)]));
        let two = vec![(0.0, red), (1.0, (0.0, 0.0, 1.0, 1.0))];
        assert_eq!(shading_ramp(Some(two.clone())), Some(two));
    }

    #[test]
    fn test_a_shading_with_an_unresolved_function_says_so_apart_from_a_missing_one() {
        let bare: std::collections::HashMap<String, Object> = std::collections::HashMap::new();
        let mut named = bare.clone();
        named.insert("Function".to_string(), Object::Integer(0));
        assert!(shading_unpainted_reason("axial", &bare).contains("no /Function"));
        assert!(shading_unpainted_reason("axial", &named).contains("did not resolve"));
    }

    use super::*;
    use crate::object::Object;

    /// The direct expansion of an 8-bit gray or RGB image gives the bytes of
    /// `to_rgba8`, for every gray value and a grid of RGB triples.
    #[test]
    fn test_expanding_gray_and_rgb_directly_gives_the_bytes_of_the_general_conversion() {
        let gray: Vec<u8> = (0..=255u8).collect();
        let img =
            image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(16, 16, gray).unwrap());
        assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "gray");
        let mut rgb = Vec::new();
        for r in (0..=255u16).step_by(15) {
            for g in (0..=255u16).step_by(17) {
                for b in (0..=255u16).step_by(51) {
                    rgb.extend_from_slice(&[r as u8, g as u8, b as u8]);
                }
            }
        }
        let n = (rgb.len() / 3) as u32;
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(n, 1, rgb).unwrap());
        assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "rgb");
        // A buffer longer than its image: only the image's samples are read.
        let long =
            image::RgbImage::from_raw(1, 1, vec![0xff, 0x80, 0x40, 1, 2, 3, 4, 5, 6]).unwrap();
        let img = image::DynamicImage::ImageRgb8(long);
        assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "rgb longer than its image");
        assert_eq!(expand_to_rgba(&img).as_raw().len(), 4, "one pixel");
        // Odd sizes, so a row length that is not a multiple of four is read.
        let img = image::DynamicImage::ImageLuma8(image::GrayImage::from_fn(7, 3, |x, y| {
            image::Luma([(x * 37 + y * 11) as u8])
        }));
        assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "odd gray");
    }

    /// Scaling an opaque gray or RGB image in its own layout and expanding it
    /// after gives the bytes of expanding it, premultiplying and scaling: the
    /// blit takes the first way for such images, so the two must agree for
    /// every sample value and every ratio.
    #[test]
    fn test_scaling_an_opaque_image_before_expanding_it_gives_the_pixels_of_expanding_first() {
        let sizes = [
            (37u32, 23u32, 11u32, 7u32),
            (200, 300, 30, 45),
            (256, 1, 64, 1),
            (1, 256, 1, 17),
            (64, 64, 63, 63),
            (500, 400, 333, 111),
            (2000, 30, 612, 9),
            (257, 129, 128, 64),
            // One axis shrinks while the other grows.
            (100, 300, 150, 60),
            (300, 40, 90, 70),
        ];
        for (w, h, dw, dh) in sizes {
            let n = (w * h) as usize;
            let gray: Vec<u8> = (0..n)
                .map(|i| ((i * 7 + i / w as usize * 13) % 256) as u8)
                .collect();
            let rgb: Vec<u8> = (0..n * 3)
                .map(|i| ((i * 31 + i / 3 * 5) % 256) as u8)
                .collect();
            let images = [
                image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, gray).unwrap()),
                image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, rgb).unwrap()),
            ];
            for img in images {
                let mut expanded = img.to_rgba8().into_raw();
                premultiply_rgba_in_place(&mut expanded);
                let expected = resize_rgba(&expanded, w, h, dw, dh).expect("resize");
                let got = resize_opaque_to_rgba(&img, dw, dh).expect("resize");
                assert!(
                    got == expected,
                    "{:?} {w}x{h} to {dw}x{dh}: scaled first differs from expanded first",
                    img.color()
                );
            }
        }
        // Every gray value, constant and in a ramp.
        for v in 0..=255u8 {
            let img = image::DynamicImage::ImageLuma8(image::GrayImage::from_pixel(
                40,
                30,
                image::Luma([v]),
            ));
            let mut expanded = img.to_rgba8().into_raw();
            premultiply_rgba_in_place(&mut expanded);
            assert_eq!(
                resize_opaque_to_rgba(&img, 13, 7).unwrap(),
                resize_rgba(&expanded, 40, 30, 13, 7).unwrap(),
                "gray {v}"
            );
        }
    }

    fn pdf_doc_with_extra_object(extra: Option<&[u8]>) -> PdfDocument {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        let mut append = |number: usize, body: &[u8]| {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        append(1, b"<< /Type /Catalog /Pages 2 0 R >>");
        append(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        append(3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>");
        if let Some(body) = extra {
            append(4, body);
        }
        let xref = pdf.len();
        let object_count = offsets.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {object_count}\n0000000000 65535 f \n").as_bytes());
        for offset in offsets {
            pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {object_count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                .as_bytes(),
        );
        PdfDocument::from_bytes(pdf).expect("open minimal PDF")
    }

    fn minimal_pdf_doc() -> PdfDocument {
        pdf_doc_with_extra_object(None)
    }

    /// A document whose objects are numbered from 1 in the order given; the
    /// first must be the catalog.
    fn doc_from_objects(objects: &[&str]) -> PdfDocument {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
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
        PdfDocument::from_bytes(pdf).expect("open test PDF")
    }

    /// §7.3.10: a shading's /Coords, /Domain and /Extend may be indirect;
    /// they are read through the reference, so the axis, the parameter range
    /// and the extension the file gives are the ones painted.
    #[test]
    fn test_indirect_shading_geometry_is_read_through_its_reference() {
        let doc = doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "[0 0 100 0]",
            "[0 0.5]",
            "[true true]",
        ]);
        let reference = |n: u32| Object::Reference(ObjectRef::new(n, 0));
        let mut shading = HashMap::from([
            ("ShadingType".to_string(), Object::Integer(2)),
            ("Coords".to_string(), reference(3)),
            ("Domain".to_string(), reference(4)),
            ("Extend".to_string(), reference(5)),
        ]);
        PageRenderer::resolve_shading_geometry(&mut shading, &doc);
        let numbers = |key: &str| -> Vec<f64> {
            shading[key]
                .as_array()
                .unwrap_or_else(|| panic!("/{key} is still not an array"))
                .iter()
                .map(|o| {
                    o.as_real()
                        .or_else(|| o.as_integer().map(|i| i as f64))
                        .unwrap()
                })
                .collect()
        };
        assert_eq!(numbers("Coords"), vec![0.0, 0.0, 100.0, 0.0]);
        assert_eq!(numbers("Domain"), vec![0.0, 0.5]);
        assert_eq!(
            shading["Extend"].as_array().map(|a| a.len()),
            Some(2),
            "/Extend is read as its array"
        );
        // A function shading's /Matrix, a mesh shading's /Decode, and a
        // number inside an array are read through their references too.
        let doc = doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "[2 0 0 2 0 0]",
            "[0 100 0 100 0 1]",
            "100",
        ]);
        let mut more = HashMap::from([
            ("Matrix".to_string(), reference(3)),
            ("Decode".to_string(), reference(4)),
            (
                "Coords".to_string(),
                Object::Array(vec![
                    Object::Integer(0),
                    Object::Integer(0),
                    reference(5),
                    Object::Integer(0),
                ]),
            ),
        ]);
        PageRenderer::resolve_shading_geometry(&mut more, &doc);
        assert_eq!(more["Matrix"].as_array().map(|a| a.len()), Some(6));
        assert_eq!(more["Decode"].as_array().map(|a| a.len()), Some(6));
        assert_eq!(more["Coords"].as_array().unwrap()[2].as_integer(), Some(100));
        // The axis length then follows the resolved /Coords.
        let extent =
            PageRenderer::shading_device_extent(&shading, 2, Transform::identity()).unwrap();
        assert!((extent - 100.0).abs() < 1e-3, "{extent}");
    }

    /// Table 179: a quadrilateral is outlined round its perimeter whether its
    /// points come in the figure's Z order or counterclockwise, so the fill
    /// covers the whole quad rather than a bow tie.
    #[test]
    fn test_a_quadrilateral_is_outlined_round_its_perimeter_in_either_point_order() {
        let z_order = [100.0, 110.0, 200.0, 110.0, 100.0, 100.0, 200.0, 100.0];
        let perimeter = [100.0, 110.0, 200.0, 110.0, 200.0, 100.0, 100.0, 100.0];
        for q in [z_order, perimeter] {
            let outline = quad_outline(&q);
            let mut pb = PathBuilder::new();
            pb.move_to(outline[0].0, outline[0].1);
            for &(x, y) in &outline[1..] {
                pb.line_to(x, y);
            }
            pb.close();
            let path = pb.finish().unwrap();
            let mut pixmap = Pixmap::new(300, 200).unwrap();
            let mut paint = tiny_skia::Paint::default();
            paint.set_color_rgba8(0, 0, 0, 255);
            pixmap.fill_path(
                &path,
                &paint,
                tiny_skia::FillRule::Winding,
                Transform::identity(),
                None,
            );
            for x in [110, 150, 190] {
                let alpha = pixmap.pixel(x, 105).unwrap().alpha();
                assert_eq!(alpha, 255, "{q:?}: ({x}, 105) is not filled");
            }
        }
    }

    /// §8.6.3: a resource name whose value is /DeviceCMYK is DeviceCMYK for
    /// Table 149, so overprint mode 1 treats `/CS0 cs … sc` as it treats `k`.
    #[test]
    fn test_a_named_devicecmyk_space_overprints_as_devicecmyk() {
        let mut gs = GraphicsState::new();
        gs.fill_overprint = true;
        gs.fill_color_space = "CS0".to_string();
        gs.fill_color_components = smallvec::smallvec![0.0, 0.0, 0.0, 0.3];
        gs.fill_color_cmyk = None;
        let named = HashMap::from([("CS0".to_string(), Object::Name("DeviceCMYK".into()))]);
        let source = source_for_overprint(&gs, true, &named).expect("overprint is on");
        assert_eq!(source.class, SourceCsClass::DeviceCmykDirect);
        assert_eq!(source.cmyk, (0.0, 0.0, 0.0, 0.3));

        let array = HashMap::from([(
            "CS0".to_string(),
            Object::Array(vec![Object::Name("DeviceCMYK".into())]),
        )]);
        let source = source_for_overprint(&gs, true, &array).expect("overprint is on");
        assert_eq!(source.class, SourceCsClass::DeviceCmykDirect);

        // A name the resources do not map to a device family stays as it was.
        let source = source_for_overprint(&gs, true, &HashMap::new()).expect("overprint is on");
        assert_eq!(source.class, SourceCsClass::OtherProcess);
    }

    /// §11.4.4, §11.6.6: a non-isolated group nested in another, both drawn
    /// under a blend mode, still starts from its parent's accumulated colour,
    /// so a Multiply inside it blends with that backdrop.
    #[test]
    fn test_a_nested_non_isolated_group_blends_with_its_inherited_backdrop() {
        let stream = |extra: &str, content: &str| {
            format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
        };
        let group = |resources: &str, content: &str| {
            stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >> \
                     /Group << /Type /Group /S /Transparency /I false /K false >>"
                ),
                content,
            )
        };
        let screen = "<< /Type /ExtGState /BM /Screen >>";
        let page = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /S {screen} >> /XObject << /A 5 0 R >> >> >>"
        );
        let contents = stream("", "0 0 1 rg 0 0 100 100 re f q /S gs /A Do Q");
        let outer = group(
            &format!("/ExtGState << /S {screen} >> /XObject << /B 6 0 R >>"),
            "1 0 0 rg 70 70 20 20 re f q /S gs /B Do Q",
        );
        let inner = group(
            "/ExtGState << /M << /Type /ExtGState /BM /Multiply >> >>",
            "0 1 0 rg 60 10 30 30 re f q /M gs 1 1 0 rg 10 10 30 30 re f Q",
        );
        let doc = doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            page.as_str(),
            contents.as_str(),
            outer.as_str(),
            inner.as_str(),
        ]);
        let img =
            crate::rendering::render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let rgb = |x: usize, y: usize| {
            let (w, h) = (img.width as usize, img.height as usize);
            let i = ((h - 1 - y) * w + x) * 4;
            [img.data[i], img.data[i + 1], img.data[i + 2]]
        };
        let near =
            |got: [u8; 3], want: [u8; 3]| got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 12);
        // Yellow multiplied with blue is black inside the inner group, and
        // black screened twice onto blue stays blue.
        assert!(
            near(rgb(25, 25), [0, 0, 255]),
            "multiply in the nested group: {:?}",
            rgb(25, 25)
        );
        assert!(near(rgb(75, 25), [0, 255, 255]), "inner group's green: {:?}", rgb(75, 25));
        assert!(near(rgb(80, 80), [255, 0, 255]), "outer group's red: {:?}", rgb(80, 80));
    }

    /// Non-isolated groups nested past the two-pass bound still render, and
    /// the page reports, once, that the deepest ones lost their backdrop.
    #[test]
    fn test_groups_nested_past_the_backdrop_bound_are_reported_once() {
        let depth = MAX_TWO_PASS_GROUP_DEPTH as usize + 2;
        let stream = |extra: &str, content: &str| {
            format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
        };
        let screen = "<< /Type /ExtGState /BM /Screen >>";
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /ExtGState << /S {screen} >> /XObject << /G 5 0 R >> >> >>"
            ),
            stream("", "0 0 1 rg 0 0 100 100 re f q /S gs /G Do Q"),
        ];
        // Group k (object 5 + k) paints a square and draws group k + 1.
        for k in 0..depth {
            let inner = if k + 1 < depth {
                format!("/XObject << /G {} 0 R >>", 6 + k)
            } else {
                String::new()
            };
            let call = if k + 1 < depth {
                " q /S gs /G Do Q"
            } else {
                ""
            };
            objects.push(stream(
                &format!(
                    "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Resources << /ExtGState << /S {screen} >> {inner} >> \
                     /Group << /Type /Group /S /Transparency /I false /K false >>"
                ),
                &format!("1 0 0 rg {} 10 5 5 re f{call}", 10 * k),
            ));
        }
        let refs: Vec<&str> = objects.iter().map(String::as_str).collect();
        let doc = doc_from_objects(&refs);
        crate::rendering::render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let reports = doc
            .structured_warnings()
            .into_iter()
            .filter(|w| w.message.contains("nested more than"))
            .count();
        assert_eq!(reports, 1, "one report for the page");
    }

    /// §8.6.7: nonzero overprint mode applies to DeviceCMYK, not to an
    /// ICCBased CMYK space, which keeps standard overprint: its zero
    /// components replace the backdrop under /OPM 1 as under /OPM 0.
    #[test]
    fn test_an_iccbased_cmyk_paint_keeps_standard_overprint() {
        let mut gs = GraphicsState::new();
        gs.fill_overprint = true;
        gs.fill_color_space = "CS1".to_string();
        gs.fill_color_components = smallvec::smallvec![0.0, 0.0, 0.0, 0.3];
        gs.fill_color_cmyk = Some((0.0, 0.0, 0.0, 0.3));
        let profile = Object::Stream {
            dict: HashMap::from([("N".to_string(), Object::Integer(4))]),
            data: bytes::Bytes::new(),
        };
        let spaces = HashMap::from([(
            "CS1".to_string(),
            Object::Array(vec![Object::Name("ICCBased".into()), profile]),
        )]);
        let source = source_for_overprint(&gs, true, &spaces).expect("overprint is on");
        assert_eq!(source.class, SourceCsClass::OtherProcess);
        // A zero cyan replaces a backdrop cyan of 0.8 under /OPM 1.
        let c = compose_overprint_channel(source.class, 0.0, 0.8, 1, 1.0);
        assert_eq!(c, 0.0);
        // DeviceCMYK keeps it.
        let c = compose_overprint_channel(SourceCsClass::DeviceCmykDirect, 0.0, 0.8, 1, 1.0);
        assert_eq!(c, 0.8);
    }

    /// A page that sets `/BM /Difference` and fills it with `fill`, rendered
    /// as the separation path renders a page (its CMYK buffer kept), seen at
    /// the page's centre.
    fn centre_of_a_blended_separation_render(bm: &str, fill: &str) -> [u8; 4] {
        let content = format!("/B gs {fill}");
        let page = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
             /Resources << /ExtGState << /B << /BM /{bm} >> >> >> >>"
        );
        let stream = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
        let doc = doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            &page,
            &stream,
        ]);
        let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72).as_raw());
        renderer.force_cmyk_sidecar = true;
        let img = renderer.render_page(&doc, 0).expect("render");
        let i = (10 * img.width as usize + 10) * 4;
        [
            img.data[i],
            img.data[i + 1],
            img.data[i + 2],
            img.data[i + 3],
        ]
    }

    #[test]
    fn test_a_blend_mode_over_bare_page_blends_with_nothing_on_the_separation_path() {
        for fill in ["0 1 1 0 k 0 0 20 20 re f", "1 0 0 rg 0 0 20 20 re f"] {
            let normal = centre_of_a_blended_separation_render("Normal", fill);
            assert_eq!(normal[3], 255);
            assert_eq!(
                centre_of_a_blended_separation_render("Difference", fill),
                normal,
                "{fill}: not blended with the paper"
            );
        }
    }

    #[test]
    fn test_an_overprint_over_nothing_leaves_the_other_channels_clear() {
        // A K-only source under OPM 1 over a backdrop with no alpha: C, M and
        // Y have nothing to preserve, so they stay 0, not full ink.
        let k = |ink_b: f32, a_b: f32| {
            let class = SourceCsClass::DeviceCmykDirect;
            (
                overprint_channel_over(class, 0.0, ink_b, a_b, 1, 1.0),
                overprint_channel_over(class, 1.0, ink_b, a_b, 1, 1.0),
            )
        };
        assert_eq!(k(0.0, 0.0), (0.0, 1.0));
        // Half-covered backdrop holding half a unit of cyan: it keeps its
        // cyan under the source's zero, weighted as it was.
        let (c, _) = k(0.5, 0.5);
        assert!((c - 0.5).abs() < 1e-6, "{c}");
        // An opaque backdrop is the opaque page's composition.
        let class = SourceCsClass::DeviceCmykDirect;
        assert_eq!(
            overprint_channel_over(class, 0.0, 0.8, 1.0, 1, 0.5),
            compose_overprint_channel(class, 0.0, 0.8, 1, 0.5)
        );
    }

    #[test]
    fn test_the_paint_alpha_over_a_translucent_pixel_is_read_from_its_alpha() {
        // after = s + before (1 - s)
        let s = paint_alpha_over_translucent(0.5, 0.75, 1.0);
        assert!((s - 0.5).abs() < 1e-6, "{s}");
        assert_eq!(paint_alpha_over_translucent(0.0, 1.0, 0.3), 1.0);
        // Nothing changed, or the pixel was opaque: the paint's own alpha.
        assert_eq!(paint_alpha_over_translucent(0.5, 0.5, 0.3), 0.3);
        assert_eq!(paint_alpha_over_translucent(1.0, 1.0, 0.3), 0.3);
    }

    #[test]
    fn test_a_composed_colour_is_stored_premultiplied_by_the_pixels_alpha() {
        let mut opaque = [9, 9, 9, 255];
        store_premultiplied_rgb(&mut opaque, [200, 100, 50]);
        assert_eq!(opaque, [200, 100, 50, 255]);
        let mut half = [0, 0, 0, 128];
        store_premultiplied_rgb(&mut half, [200, 100, 50]);
        assert_eq!(half, [100, 50, 25, 128]);
        // Ink over the paper is unpremultiplied back to the pixel's colour.
        let back = unpremultiply_ink([0.25, 0.0, 0.5, 0.0], 128)[0];
        assert!((back - 0.25 * 255.0 / 128.0).abs() < 1e-5, "{back}");
        assert_eq!(unpremultiply_ink([0.5; 4], 0), [0.0; 4]);
    }

    /// Table 91: the /OC that makes an alternate visible is the alternate
    /// dictionary's; the alternate image's own /OC is read only when the
    /// dictionary has none.
    #[test]
    fn test_an_alternate_is_chosen_by_the_oc_on_its_alternate_dictionary() {
        let doc = doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [3 0 R 4 0 R] \
             /D << /OFF [3 0 R] >> >> >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "<< /Type /OCG /Name (Off) >>",
            "<< /Type /OCG /Name (On) >>",
            "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Length 3 >>\nstream\nabc\nendstream",
        ]);
        let reference = |n: u32| Object::Reference(ObjectRef::new(n, 0));
        let base = |alternate: HashMap<String, Object>| {
            Object::Dictionary(HashMap::from([
                ("Subtype".to_string(), Object::Name("Image".into())),
                ("OC".to_string(), reference(3)),
                ("Alternates".to_string(), Object::Array(vec![Object::Dictionary(alternate)])),
            ]))
        };
        let mut renderer = PageRenderer::new(RenderOptions::default());
        // The groups the document's default configuration turns off, as a
        // page render takes them before drawing.
        renderer.excluded_layers_snapshot =
            Some(std::sync::Arc::new(crate::optional_content::default_off_groups(&doc)));
        let resources = Object::Dictionary(HashMap::new());

        // The dictionary names the ON group; image 5 has no /OC of its own.
        let on = base(HashMap::from([
            ("Image".to_string(), reference(5)),
            ("OC".to_string(), reference(4)),
        ]));
        let chosen = renderer.visible_image_alternate(&on, &resources, &doc);
        assert_eq!(chosen.and_then(|(_, r)| r), Some(ObjectRef::new(5, 0)));

        // The dictionary names the OFF group: not shown.
        let off = base(HashMap::from([
            ("Image".to_string(), reference(5)),
            ("OC".to_string(), reference(3)),
        ]));
        assert!(renderer
            .visible_image_alternate(&off, &resources, &doc)
            .is_none());

        // No /OC anywhere: not shown.
        let none = base(HashMap::from([("Image".to_string(), reference(5))]));
        assert!(renderer
            .visible_image_alternate(&none, &resources, &doc)
            .is_none());
    }

    fn image_mask_dict(width: i64, height: i64) -> HashMap<String, Object> {
        HashMap::from([
            ("Width".to_string(), Object::Integer(width)),
            ("Height".to_string(), Object::Integer(height)),
        ])
    }

    fn ccitt_mask_dict(
        width: i64,
        height: i64,
        columns: i64,
        rows: i64,
    ) -> HashMap<String, Object> {
        let mut dict = image_mask_dict(width, height);
        dict.insert("Filter".to_string(), Object::Name("CCITTFaxDecode".to_string()));
        dict.insert(
            "DecodeParms".to_string(),
            Object::Dictionary(HashMap::from([
                ("K".to_string(), Object::Integer(-1)),
                ("Columns".to_string(), Object::Integer(columns)),
                ("Rows".to_string(), Object::Integer(rows)),
            ])),
        );
        dict
    }

    #[test]
    fn image_mask_layout_rejects_non_positive_dimensions_before_allocation() {
        let negative = PageRenderer::image_mask_layout(&image_mask_dict(-1, 1));
        assert!(matches!(negative, Err(Error::Image(message)) if message.contains("positive")));

        let zero = PageRenderer::image_mask_layout(&image_mask_dict(1, 0));
        assert!(matches!(zero, Err(Error::Image(message)) if message.contains("positive")));
    }

    #[test]
    fn image_mask_layout_accepts_large_valid_dimensions_without_allocating() {
        let layout =
            PageRenderer::image_mask_layout(&image_mask_dict(5_000, 4_000)).expect("valid layout");
        assert_eq!(layout, (5_000, 4_000, 625, 2_500_000, 80_000_000));
    }

    #[test]
    fn ccitt_image_mask_rejects_width_beyond_decoder_limit() {
        let dict = ccitt_mask_dict(65_536, 1, 65_536, 1);
        let doc = minimal_pdf_doc();
        let result = PageRenderer::image_mask_ccitt_params(&dict, 65_536, 1, &doc);
        assert!(matches!(result, Err(Error::Image(message)) if message.contains("decoder limit")));
    }

    #[test]
    fn ccitt_image_mask_rejects_dimension_mismatches() {
        let columns = ccitt_mask_dict(8, 1, 7, 1);
        let doc = minimal_pdf_doc();
        let result = PageRenderer::image_mask_ccitt_params(&columns, 8, 1, &doc);
        assert!(matches!(result, Err(Error::Image(message)) if message.contains("/Columns 7")));

        let rows = ccitt_mask_dict(8, 1, 8, 2);
        let result = PageRenderer::image_mask_ccitt_params(&rows, 8, 1, &doc);
        assert!(matches!(result, Err(Error::Image(message)) if message.contains("/Rows 2")));
    }

    #[test]
    fn ccitt_image_mask_rejects_invalid_k_and_accepts_all_negative_k_values() {
        let doc = minimal_pdf_doc();
        let mut invalid = ccitt_mask_dict(8, 1, 8, 1);
        let Some(Object::Dictionary(invalid_params)) = invalid.get_mut("DecodeParms") else {
            panic!("decode parameters must be a dictionary");
        };
        invalid_params.insert("K".to_string(), Object::Name("invalid".to_string()));
        let result = PageRenderer::image_mask_ccitt_params(&invalid, 8, 1, &doc);
        assert!(
            matches!(result, Err(Error::Image(message)) if message.contains("/K must be an integer"))
        );

        let mut negative = ccitt_mask_dict(8, 1, 8, 1);
        let Some(Object::Dictionary(negative_params)) = negative.get_mut("DecodeParms") else {
            panic!("decode parameters must be a dictionary");
        };
        negative_params.insert("K".to_string(), Object::Integer(-2));
        let params = PageRenderer::image_mask_ccitt_params(&negative, 8, 1, &doc)
            .expect("valid parameters")
            .expect("CCITT parameters");
        assert!(params.is_group_4());
        assert_eq!(params.k, -2);
    }

    #[test]
    fn ccitt_image_mask_rejects_dangling_and_wrong_type_decode_params_references() {
        let mut dangling = ccitt_mask_dict(8, 1, 8, 1);
        dangling.insert("DecodeParms".to_string(), Object::Reference(ObjectRef::new(99, 0)));
        let error = PageRenderer::image_mask_ccitt_params(&dangling, 8, 1, &minimal_pdf_doc())
            .expect_err("dangling reference must fail");
        assert!(
            matches!(&error, Error::Image(message) if message.contains("Unable to resolve")),
            "unexpected dangling-reference error: {error:?}"
        );

        let mut dangling_array = ccitt_mask_dict(8, 1, 8, 1);
        dangling_array.insert(
            "Filter".to_string(),
            Object::Array(vec![
                Object::Name("ASCIIHexDecode".to_string()),
                Object::Name("CCITTFaxDecode".to_string()),
            ]),
        );
        dangling_array.insert(
            "DecodeParms".to_string(),
            Object::Array(vec![Object::Null, Object::Reference(ObjectRef::new(99, 0))]),
        );
        let error =
            PageRenderer::image_mask_ccitt_params(&dangling_array, 8, 1, &minimal_pdf_doc())
                .expect_err("dangling array entry must fail");
        assert!(
            matches!(&error, Error::Image(message) if message.contains("array entry")),
            "unexpected dangling array-entry error: {error:?}"
        );

        let mut wrong_type = ccitt_mask_dict(8, 1, 8, 1);
        wrong_type.insert("DecodeParms".to_string(), Object::Reference(ObjectRef::new(4, 0)));
        let doc = pdf_doc_with_extra_object(Some(b"42"));
        let result = PageRenderer::image_mask_ccitt_params(&wrong_type, 8, 1, &doc);
        assert!(
            matches!(result, Err(Error::Image(message)) if message.contains("must be a dictionary"))
        );
    }

    #[test]
    fn ccitt_image_mask_rejects_non_final_filter() {
        let mut dict = ccitt_mask_dict(8, 1, 8, 1);
        dict.insert(
            "Filter".to_string(),
            Object::Array(vec![
                Object::Name("CCITTFaxDecode".to_string()),
                Object::Name("ASCIIHexDecode".to_string()),
            ]),
        );
        let result = PageRenderer::image_mask_ccitt_params(&dict, 8, 1, &minimal_pdf_doc());
        assert!(matches!(result, Err(Error::Image(message)) if message.contains("final")));
    }

    #[test]
    fn test_color_key_mask_range_logic() {
        // Two-component (e.g. grayscale-with-alpha style) sanity of the range
        // check: a component in [lo, hi] inclusive is masked.
        let ranges = [(10u32, 20u32), (100u32, 150u32)];

        // Both components in range -> masked (transparent).
        assert!(color_key_pixel_masked(&[15, 120], &ranges));
        // Boundaries are inclusive.
        assert!(color_key_pixel_masked(&[10, 100], &ranges));
        assert!(color_key_pixel_masked(&[20, 150], &ranges));
        // One component out of range -> not masked.
        assert!(!color_key_pixel_masked(&[9, 120], &ranges));
        assert!(!color_key_pixel_masked(&[15, 151], &ranges));
        // Length mismatch never masks.
        assert!(!color_key_pixel_masked(&[15], &ranges));
        assert!(!color_key_pixel_masked(&[], &ranges));

        // RGB color-key: only pixels equal to the exact keyed colour drop out.
        let rgb = [(255u32, 255u32), (0, 0), (0, 0)]; // pure red is transparent
        assert!(color_key_pixel_masked(&[255, 0, 0], &rgb));
        assert!(!color_key_pixel_masked(&[254, 0, 0], &rgb));
        assert!(!color_key_pixel_masked(&[255, 1, 0], &rgb));
    }

    /// An image's `/Intent` is used for it; without one, the graphics
    /// state's intent is, not the initial RelativeColorimetric.
    #[test]
    fn test_an_image_takes_its_own_intent_or_the_graphics_states() {
        use crate::color::RenderingIntent;
        let image = |intent: Option<&str>| {
            let mut dict = HashMap::new();
            if let Some(i) = intent {
                dict.insert("Intent".to_string(), Object::Name(i.to_string()));
            }
            Object::Stream {
                dict,
                data: Vec::new().into(),
            }
        };
        assert_eq!(
            image_rendering_intent(&image(Some("Saturation")), "Perceptual"),
            RenderingIntent::Saturation
        );
        assert_eq!(image_rendering_intent(&image(None), "Perceptual"), RenderingIntent::Perceptual);
        assert_eq!(
            image_rendering_intent(&image(None), "AbsoluteColorimetric"),
            RenderingIntent::AbsoluteColorimetric
        );
    }

    #[test]
    fn test_parse_color_key_mask() {
        // Well-formed 3-component array.
        let arr = vec![
            Object::Integer(0),
            Object::Integer(10),
            Object::Integer(20),
            Object::Integer(30),
            Object::Integer(40),
            Object::Integer(50),
        ];
        assert_eq!(parse_color_key_mask(&arr, 3), Some(vec![(0, 10), (20, 30), (40, 50)]));

        // Wrong length for ncomp -> None.
        assert_eq!(parse_color_key_mask(&arr, 2), None);
        // ncomp == 0 -> None.
        assert_eq!(parse_color_key_mask(&arr, 0), None);
        // min > max -> None.
        let bad = vec![Object::Integer(30), Object::Integer(10)];
        assert_eq!(parse_color_key_mask(&bad, 1), None);
        // Negative bound -> None.
        let neg = vec![Object::Integer(-1), Object::Integer(10)];
        assert_eq!(parse_color_key_mask(&neg, 1), None);
        // Non-integer entry -> None.
        let non_int = vec![Object::Real(1.5), Object::Integer(10)];
        assert_eq!(parse_color_key_mask(&non_int, 1), None);
    }

    #[test]
    fn tiling_pattern_axis_tile_range_covers_region() {
        // A 10-px cell anchored at device x=0, stepping every 10 px, must
        // cover the region [5, 45] with tiles i = 0..=4.
        let (lo, hi) = axis_tile_range(5.0, 45.0, 0.0, 10.0, 10.0);
        assert!(lo <= 0, "lo {lo} should include tile 0");
        assert!(hi >= 4, "hi {hi} should include tile 4");
        for i in 0..=4 {
            assert!(lo <= i && i <= hi, "tile {i} must be in [{lo},{hi}]");
        }
        assert!(hi < 100 && lo > -100);
    }

    #[test]
    fn tiling_pattern_axis_tile_range_negative_step() {
        // A flipped pattern axis (negative device step) must still yield a
        // valid, region-covering range.
        let (lo, hi) = axis_tile_range(0.0, 30.0, 0.0, 10.0, -10.0);
        assert!(lo <= hi);
        assert!(lo <= -3 && hi >= 0, "range [{lo},{hi}] must cover i in [-3,0]");
    }

    #[test]
    fn tiling_pattern_axis_tile_range_offset_anchor() {
        // Non-zero cell anchor: cell width 20, anchored at x=100, step 20,
        // region [130, 175] → tiles i=1,2,3 all included.
        let (lo, hi) = axis_tile_range(130.0, 175.0, 100.0, 20.0, 20.0);
        for i in 1..=3 {
            assert!(lo <= i && i <= hi, "tile {i} must be in [{lo},{hi}]");
        }
    }

    #[test]
    fn test_cmyk_to_rgb_white() {
        let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 0.0);
        assert!((r - 1.0).abs() < 0.001);
        assert!((g - 1.0).abs() < 0.001);
        assert!((b - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_cmyk_to_rgb_black() {
        // Process inks (not additive): 100% K is the K ink #231F20, NOT #000000.
        let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
        let q = |v: f32| (v * 255.0).round() as u8;
        assert_eq!([q(r), q(g), q(b)], [0x23, 0x1F, 0x20]);
    }

    #[test]
    fn test_cmyk_to_rgb_pure_cyan() {
        // Process inks (not additive): 100% cyan is #00ADEF, NOT #00FFFF.
        let (r, g, b) = cmyk_to_rgb(1.0, 0.0, 0.0, 0.0);
        let q = |v: f32| (v * 255.0).round() as u8;
        assert_eq!([q(r), q(g), q(b)], [0x00, 0xAD, 0xEF]);
    }

    #[test]
    fn test_negative_rect_normalization() {
        // Negative height: re 100 200 50 -30 → should normalize to (100, 170, 50, 30)
        let x: f32 = 100.0;
        let y: f32 = 200.0;
        let w: f32 = 50.0;
        let h: f32 = -30.0;
        let (nx, nw) = if w < 0.0 { (x + w, -w) } else { (x, w) };
        let (ny, nh) = if h < 0.0 { (y + h, -h) } else { (y, h) };
        assert!((nx - 100.0).abs() < 0.001);
        assert!((ny - 170.0).abs() < 0.001);
        assert!((nw - 50.0).abs() < 0.001);
        assert!((nh - 30.0).abs() < 0.001);
    }

    #[test]
    fn test_negative_rect_both_negative() {
        let x: f32 = 100.0;
        let y: f32 = 200.0;
        let w: f32 = -50.0;
        let h: f32 = -30.0;
        let (nx, nw) = if w < 0.0 { (x + w, -w) } else { (x, w) };
        let (ny, nh) = if h < 0.0 { (y + h, -h) } else { (y, h) };
        assert!((nx - 50.0).abs() < 0.001);
        assert!((ny - 170.0).abs() < 0.001);
        assert!((nw - 50.0).abs() < 0.001);
        assert!((nh - 30.0).abs() < 0.001);
    }

    // -----------------------------------------------------------------
    // WS1.5b — text render modes 4–7 "add to clip" (ISO 32000-1 §9.4.1 /
    // §9.3.6 Table 106).
    // -----------------------------------------------------------------

    /// The crux of the ET application: the accumulated glyph silhouette is
    /// converted to an alpha `Mask` and AND-ed into the current clip, so
    /// subsequent content survives only where it falls inside BOTH the text
    /// shape and the pre-existing clip. This exercises the exact
    /// `Mask::from_pixmap(Alpha)` + `intersect_with_inherited` path the `ET`
    /// arm runs, minus glyph shaping (which the coverage rasteriser handles).
    #[test]
    fn text_clip_intersects_glyph_silhouette_within_existing_clip() {
        use tiny_skia::{
            Color, FillRule, Mask, MaskType, Paint, PathBuilder, Pixmap, Rect, Transform,
        };

        let w = 20u32;
        let h = 20u32;

        // Simulated accumulated text-clip silhouette: an opaque-black square
        // covering the page's centre (x,y in 5..15). This is what
        // `accumulate_text_clip_*` leaves in the scratch pixmap after a
        // mode-≥4 show.
        let mut scratch = Pixmap::new(w, h).unwrap();
        let mut paint = Paint::default();
        paint.set_color(Color::BLACK);
        paint.anti_alias = false;
        let sil = Rect::from_xywh(5.0, 5.0, 10.0, 10.0).unwrap();
        scratch.fill_rect(sil, &paint, Transform::identity(), None);

        // Degenerate guard: a silhouette WITH coverage reports true.
        let has_coverage = scratch
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[3] != 0);
        assert!(has_coverage, "painted silhouette must report coverage");

        // Existing clip: top half of the page (y in 0..10) fully inside.
        let mut existing = Mask::new(w, h).unwrap();
        let mut pb = PathBuilder::new();
        pb.push_rect(Rect::from_xywh(0.0, 0.0, 20.0, 10.0).unwrap());
        existing.fill_path(&pb.finish().unwrap(), FillRule::Winding, false, Transform::identity());

        // ET path: alpha mask from the silhouette, AND-ed with the clip.
        let text_mask = Mask::from_pixmap(scratch.as_ref(), MaskType::Alpha);
        let result = super::intersect_with_inherited(text_mask, Some(&existing));

        let at = |x: u32, y: u32| result.data()[(y * w + x) as usize];
        // Inside silhouette AND inside clip -> kept.
        assert_eq!(at(7, 7), 255, "kept where text ∩ clip");
        // Inside silhouette but BELOW the clip (y=12) -> removed by the clip.
        assert_eq!(at(7, 12), 0, "clip must not be widened past its bound");
        // Inside clip but OUTSIDE the silhouette (x=2) -> removed by the text.
        assert_eq!(at(2, 2), 0, "content outside the glyph shape is clipped away");
        // Corner outside both -> background.
        assert_eq!(at(18, 18), 0, "corner outside the glyph stays background");
    }

    /// An accumulator that saw only whitespace / outline-less glyphs is fully
    /// transparent; the `ET` arm must treat that as degenerate and leave the
    /// clip untouched rather than collapsing it to an empty region.
    #[test]
    fn text_clip_empty_accumulator_is_degenerate() {
        use tiny_skia::Pixmap;
        let scratch = Pixmap::new(16, 16).unwrap(); // fresh -> fully transparent
        let has_coverage = scratch
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[3] != 0);
        assert!(!has_coverage, "empty accumulator must be treated as no clip change");
    }

    /// The coverage graphics state used to rasterise the clip silhouette must
    /// force fill mode 0 (so clip-only mode-7 / invisible mode-3 glyphs still
    /// rasterise their outline — the text rasteriser paints those modes with
    /// transparent paint, which would otherwise yield an empty silhouette and
    /// silently drop the clip) while forcing opaque paint (so alpha == coverage).
    #[test]
    fn coverage_gs_forces_fill_mode_for_clip_silhouette() {
        use crate::content::graphics_state::GraphicsState;
        for visible_mode in [3u8, 4, 5, 6, 7] {
            let mut gs = GraphicsState::default();
            gs.render_mode = visible_mode;
            gs.fill_alpha = 0.3;
            let cov = super::PageRenderer::coverage_only_gs(&gs);
            assert_eq!(
                cov.render_mode, 0,
                "coverage must fill regardless of visible mode {visible_mode}"
            );
            assert_eq!(cov.fill_alpha, 1.0, "coverage must be opaque");
            assert!(cov.smask.is_none(), "coverage must strip SMask");
        }
    }

    // ---------------------------------------------------------------------
    // Helper-level pins for the text-resolution splice.
    //
    // The text-side integration tests in
    // `tests/test_render_resolution_pipeline_qa_wave*.rs` exercise the
    // full renderer end-to-end, but two properties are not directly
    // observable from there today:
    //
    //   * Stroke-side resolution. The text rasteriser does not currently
    //     paint stroked glyphs, so the spliced stroke colour never reaches
    //     the pixmap. We probe it here by inspecting the
    //     `GraphicsState` the helper returns.
    //
    //   * Helper-returns-`None` on the no-op-splice path. The
    //     integration test asserts the rendered output is unchanged when
    //     the resolved RGBA equals the GS field already set, which holds
    //     whether the helper returns `None` or `Some(clone)`. We probe
    //     the return value directly here.
    //
    // Both probes call `pipeline_resolve_text_colors` directly. The
    // wider integration coverage stays untouched.
    // ---------------------------------------------------------------------

    use crate::content::graphics_state::GraphicsState;
    use crate::rendering::resolution::test_support::fixture_doc;
    use smallvec::smallvec;
    use std::collections::HashMap;

    fn type4_magenta_separation_space() -> Object {
        // `{ 0.0 exch 0.0 0.0 }` — at full tint this yields CMYK(0,1,0,0),
        // which the colour resolver converts to RGB ≈ (1, 0, 1) (magenta).
        // Same shape as the colour-stage and pipeline regression tests.
        let program = b"{ 0.0 exch 0.0 0.0 }";
        let mut func_dict: HashMap<String, Object> = HashMap::new();
        func_dict.insert("FunctionType".into(), Object::Integer(4));
        func_dict
            .insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
        func_dict.insert(
            "Range".into(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
                Object::Integer(0),
                Object::Integer(1),
            ]),
        );
        let func_obj = Object::Stream {
            dict: func_dict,
            data: program.to_vec().into(),
        };
        Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("MagentaSpot".into()),
            Object::Name("DeviceCMYK".into()),
            func_obj,
        ])
    }

    /// Table 165, NoRotate: the rectangle's upper-left corner stays where the
    /// page puts it, and the space around it is upright at the page's scale.
    #[test]
    fn unrotated_about_keeps_the_corner_and_drops_the_rotation() {
        // A 200 × 200 page turned 90° at 2× scale: (x, y) → (2y, 2x).
        let page = Transform::from_row(0.0, 2.0, 2.0, 0.0, 0.0, 0.0);
        let t = unrotated_about(page, 100.0, 50.0);
        let mut p = [
            tiny_skia::Point::from_xy(100.0, 50.0),
            tiny_skia::Point::from_xy(110.0, 50.0),
            tiny_skia::Point::from_xy(100.0, 40.0),
        ];
        t.map_points(&mut p);
        assert_eq!((p[0].x, p[0].y), (100.0, 200.0), "the corner stays");
        assert_eq!((p[1].x, p[1].y), (120.0, 200.0), "x runs right");
        assert_eq!((p[2].x, p[2].y), (100.0, 220.0), "y runs down the image");
    }

    /// §7.3.10: an appearance's /BBox and /Matrix, and their entries, may
    /// be indirect; the fit reads them direct.
    #[test]
    fn appearance_geometry_is_resolved_before_the_fit() {
        let doc = fixture_doc();
        let mut dict = std::collections::HashMap::new();
        dict.insert(
            "BBox".to_string(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(20),
                Object::Integer(20),
            ]),
        );
        let direct = with_direct_geometry(&dict, &doc);
        assert!(matches!(
            appearance_fit_matrix(&direct, &[0.0, 0.0, 100.0, 100.0]),
            AppearanceFit::Fit(t) if (t.sx - 5.0).abs() < 1e-6
        ));
        assert!(crate::annotation_types::is_standard_annotation_subtype("Widget"));
        assert!(!crate::annotation_types::is_standard_annotation_subtype("Unregistered"));
    }

    /// A glyph that reaches the edge of its declared box is painted directly, not
    /// knocked out, but the scratch rasters were made and the glyph rendered twice
    /// to find that out: the budget is charged for them either way, or a font whose
    /// box is always too small would make them for every glyph of a long text.
    #[test]
    fn type3_knockout_charges_its_budget_for_a_glyph_that_outgrows_its_box() {
        let doc = fixture_doc();
        let mut renderer = PageRenderer::new(RenderOptions::default());
        let mut pixmap = Pixmap::new(100, 100).unwrap();
        let mut gs = GraphicsState::default();
        gs.fill_alpha = 0.5;
        // A text object under /TK true: the backdrop the knockout reads.
        let _knockout = crate::rendering::text_rasterizer::TextKnockoutGuard::begin(true);
        let colours = Type3Colours {
            fill: (0.0, 0.0, 0.0),
            stroke: (0.0, 0.0, 0.0),
            fill_alpha: 0.5,
            stroke_alpha: 0.5,
        };
        // The glyph fills far more than the 50 x 50 box it is given.
        let proc: &[u8] = b"100 0 0 0 100 100 d1 -100000 -100000 200000 200000 re f";
        let before = renderer.type3_knockout_pixels;
        let knocked_out = renderer.knock_out_type3_glyph(
            &mut pixmap,
            proc,
            Transform::identity(),
            &doc,
            0,
            &Object::Dictionary(std::collections::HashMap::new()),
            colours,
            &gs,
            (25, 25, 75, 75),
        );
        assert!(!knocked_out, "the glyph is larger than its box: painted directly");
        assert_eq!(before - renderer.type3_knockout_pixels, 2500, "the 50 x 50 scratch is charged");
        assert!(renderer.type3_knockout_reported, "and the fallback is reported");
    }

    /// §9.6.5, Table 113: a `d1` glyph is painted in the text's colours; a
    /// stroke colour it sets itself is ignored, while a `d0` glyph keeps it.
    #[test]
    fn type3_d1_glyph_strokes_in_the_texts_colour() {
        let doc = fixture_doc();
        let blue = Type3Colours {
            fill: (0.0, 0.0, 1.0),
            stroke: (0.0, 0.0, 1.0),
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
        };
        let stroke_at_centre = |proc: &[u8]| {
            let mut renderer = PageRenderer::new(RenderOptions::default());
            let mut pixmap = Pixmap::new(20, 20).unwrap();
            renderer
                .render_type3_glyph(
                    &mut pixmap,
                    proc,
                    Transform::identity(),
                    &doc,
                    0,
                    &Object::Dictionary(HashMap::new()),
                    blue,
                )
                .unwrap();
            let p = pixmap.pixel(10, 10).unwrap().demultiply();
            (p.red(), p.green(), p.blue())
        };
        assert_eq!(
            stroke_at_centre(b"20 0 0 0 20 20 d1 1 0 0 RG 4 w 0 10 m 20 10 l S"),
            (0, 0, 255)
        );
        assert_eq!(stroke_at_centre(b"20 0 d0 1 0 0 RG 4 w 0 10 m 20 10 l S"), (255, 0, 0));
    }

    #[test]
    fn pipeline_resolve_text_colors_strokes_magenta_under_tr1() {
        // T-1 stroke-side resolution probe.
        //
        // Construct a `PageRenderer` with a Separation/DeviceCMYK/Type-4
        // colour space attached to the stroke side. Under Tr=1 the
        // helper must resolve the stroke side through the pipeline and
        // yield the Type-4-evaluated RGB on the `stroke` channel of the
        // returned `ResolvedColors`. The legacy `1.0 - tint = 0`
        // fallback would put black on the stroke channel; the pipeline
        // must produce magenta (R high, G low, B high).
        let mut renderer = PageRenderer::new(RenderOptions::default());
        renderer
            .color_spaces
            .insert("SpotMagenta".to_string(), type4_magenta_separation_space());

        let mut gs = GraphicsState::new();
        gs.render_mode = 1; // Stroke-only text.
        gs.stroke_color_space = "SpotMagenta".to_string();
        gs.stroke_color_components = smallvec![1.0]; // full tint
                                                     // Leave fill side at the GraphicsState default (DeviceGray, no
                                                     // components) so a stray fill-side resolve attempt would fail
                                                     // out — keeping the assertion focused on the stroke channel.

        let doc = fixture_doc();
        let colors = renderer
            .pipeline_resolve_text_colors(&doc, &gs)
            .expect("Tr=1 stroke side must produce ResolvedColors");

        let (r, g, b, _a) = colors.stroke.expect("Tr=1 must populate the stroke side");
        // Process-ink magenta corner #EC008C = (0.9255, 0, 0.5490); the
        // legacy 1-tint=0 fallback would put black on the stroke channel.
        assert!(
            (r - 0.9255).abs() < 0.02 && g < 0.02 && (b - 0.5490).abs() < 0.02,
            "stroke side must be process-ink magenta (Type-4 evaluated), \
             not the legacy 1-tint=0 black; got ({r}, {g}, {b})"
        );
        // The fill channel must not have been resolved — the helper
        // selects only the side(s) the Tr mode names.
        assert!(colors.fill.is_none(), "Tr=1 must not touch the fill side");
    }

    #[test]
    fn pipeline_resolve_paint_gs_short_circuits_when_resolved_matches_gs() {
        // D-3 short-circuit. With a DeviceRGB fill already set on `gs`,
        // the pipeline resolves to the same (r, g, b, alpha) as
        // `gs.fill_color_rgb` / `gs.fill_alpha`. The helper must skip
        // the GraphicsState clone in that case and return `None` — the
        // caller borrows `gs` directly. This keeps the Device-family
        // path (the common case) allocation-free.
        let renderer = PageRenderer::new(RenderOptions::default());

        let mut gs = GraphicsState::new();
        gs.fill_color_space = "DeviceRGB".to_string();
        gs.fill_color_components = smallvec![0.25, 0.5, 0.75];
        // The dispatcher's inline path keeps `gs.fill_color_rgb` in
        // sync with the components; mirror that here so the
        // short-circuit comparison sees a true no-op.
        gs.fill_color_rgb = (0.25, 0.5, 0.75);
        gs.fill_alpha = 1.0;

        let doc = fixture_doc();
        assert!(
            renderer
                .pipeline_resolve_paint_gs(&doc, &gs, PipelinePaintKind::PathFill)
                .is_none(),
            "Device-family fill that resolves to the same RGBA as gs must short-circuit"
        );
    }

    #[test]
    fn pipeline_resolve_paint_gs_image_mask_short_circuits_same_as_path_fill() {
        // Wave 3 pin. `PipelinePaintKind::ImageMask` must follow the
        // same fill-only resolve-and-short-circuit rules as
        // `PipelinePaintKind::PathFill`: a Device-family fill whose
        // resolved RGBA already matches `gs.fill_color_rgb` returns
        // `None` (no clone), and the stroke side is never touched.
        let renderer = PageRenderer::new(RenderOptions::default());

        let mut gs = GraphicsState::new();
        gs.fill_color_space = "DeviceRGB".to_string();
        gs.fill_color_components = smallvec![0.25, 0.5, 0.75];
        gs.fill_color_rgb = (0.25, 0.5, 0.75);
        gs.fill_alpha = 1.0;

        let doc = fixture_doc();
        assert!(
            renderer
                .pipeline_resolve_paint_gs(&doc, &gs, PipelinePaintKind::ImageMask)
                .is_none(),
            "ImageMask Device-family fill matching gs must short-circuit"
        );
    }

    #[test]
    fn pipeline_resolve_paint_gs_image_mask_resolves_type4_separation_fill() {
        // ImageMask capability pin. With a Separation/DeviceCMYK Type 4
        // colour space on the fill side, the `ImageMask` variant must
        // produce a spliced `GraphicsState` whose `fill_color_rgb` is
        // the Type 4 program output (magenta), NOT the legacy
        // `1 - tint = 0` black. Same helper, same colour-stage path,
        // just driven by the ImageMask variant.
        let mut renderer = PageRenderer::new(RenderOptions::default());
        renderer
            .color_spaces
            .insert("SpotMagenta".to_string(), type4_magenta_separation_space());

        let mut gs = GraphicsState::new();
        gs.fill_color_space = "SpotMagenta".to_string();
        gs.fill_color_components = smallvec![1.0]; // full tint
        gs.fill_color_rgb = (0.0, 0.0, 0.0); // legacy 1-tint=0 black
        gs.fill_alpha = 1.0;

        let doc = fixture_doc();
        let spliced = renderer
            .pipeline_resolve_paint_gs(&doc, &gs, PipelinePaintKind::ImageMask)
            .expect("Type 4 Separation fill must splice through ImageMask variant");

        let (r, g, b) = spliced.fill_color_rgb;
        // Process-ink magenta corner #EC008C = (0.9255, 0, 0.5490).
        assert!(
            (r - 0.9255).abs() < 0.02 && g < 0.02 && (b - 0.5490).abs() < 0.02,
            "ImageMask fill must be process-ink magenta (Type 4 evaluated), not legacy black; got ({r}, {g}, {b})"
        );
        // Stroke side must remain untouched — the variant is fill-only.
        assert_eq!(
            spliced.stroke_color_rgb, gs.stroke_color_rgb,
            "ImageMask variant must not touch the stroke channel"
        );
    }

    #[test]
    fn pipeline_resolve_text_colors_short_circuits_when_resolved_matches_gs() {
        // Same short-circuit on the text-side helper, Tr=0 fill-only:
        // a DeviceRGB whose resolved value equals the current gs fields
        // must produce no override (no per-element paint.set_color in
        // the rasteriser).
        let renderer = PageRenderer::new(RenderOptions::default());

        let mut gs = GraphicsState::new();
        gs.render_mode = 0;
        gs.fill_color_space = "DeviceRGB".to_string();
        gs.fill_color_components = smallvec![0.1, 0.2, 0.3];
        gs.fill_color_rgb = (0.1, 0.2, 0.3);
        gs.fill_alpha = 1.0;

        let doc = fixture_doc();
        assert!(
            renderer.pipeline_resolve_text_colors(&doc, &gs).is_none(),
            "Device-family text fill that resolves to the same RGBA as gs must short-circuit"
        );
    }

    #[test]
    fn rgba_matches_within_epsilon() {
        // The tolerance must absorb single-ulp drift from intermediate
        // computations but reject any real colour change.
        assert!(rgba_matches((0.25, 0.5, 0.75, 1.0), (0.25, 0.5, 0.75), 1.0));
        // Sub-epsilon drift on every channel still matches.
        let drift = RGBA_MATCH_EPSILON * 0.5;
        assert!(rgba_matches(
            (0.25 + drift, 0.5 + drift, 0.75 + drift, 1.0 + drift),
            (0.25, 0.5, 0.75),
            1.0
        ));
        // Anything beyond the epsilon is a real change and must not
        // short-circuit — single-channel mismatch is enough.
        assert!(!rgba_matches((0.26, 0.5, 0.75, 1.0), (0.25, 0.5, 0.75), 1.0));
        assert!(!rgba_matches((0.25, 0.5, 0.75, 0.5), (0.25, 0.5, 0.75), 1.0));
    }

    // ---------------------------------------------------------------------
    // `pipeline_resolve_components` helper unit pins.
    //
    // The shading integration tests in
    // `tests/test_render_resolution_pipeline_qa_wave*.rs` probe the
    // helper through the renderer. These unit pins probe the helper's
    // own contract directly, so a regression in routing (e.g.
    // Device-family short-circuit vs Spaced dispatch) shows up at the
    // helper level before any pixel-comparison machinery is involved.
    // ---------------------------------------------------------------------

    #[test]
    fn pipeline_resolve_components_resolves_type4_separation_to_correct_rgba() {
        // Capability pin. The Separation/DeviceCMYK/Type-4 space at
        // full tint must come out as magenta after the pipeline runs
        // the PostScript program — the same regression case the
        // colour-stage and full-pipeline unit tests pin at lower
        // levels, here verified via the wave-4 shading-endpoint
        // overload.
        let renderer = PageRenderer::new(RenderOptions::default());

        let space = type4_magenta_separation_space();
        let doc = fixture_doc();
        let color_spaces: HashMap<String, Object> = HashMap::new();

        let rgba = renderer
            .pipeline_resolve_components(&doc, &color_spaces, &space, &[1.0], 1.0)
            .expect("Type 4 Separation full-tint must resolve to Some(rgba)");
        let (r, g, b, a) = rgba;
        assert!(
            (r - 0.9255).abs() < 1.0e-3
                && g.abs() < 1.0e-3
                && (b - 0.5490).abs() < 1.0e-3
                && (a - 1.0).abs() < 1.0e-3,
            "Type 4 Separation at tint=1 must produce process-ink magenta RGBA \
             (#EC008C ≈ 0.9255, 0, 0.5490, 1); got ({r}, {g}, {b}, {a})"
        );
    }

    /// §8.7.3.3: an uncoloured pattern's colour is its operands in the
    /// underlying space, through that space's own conversion — a
    /// Separation's tint transform, Lab's CIE conversion — not read as RGB
    /// or as grey from the first operand.
    #[test]
    fn test_uncoloured_pattern_rgb_resolves_in_the_underlying_space() {
        let renderer = PageRenderer::new(RenderOptions::default());
        let doc = fixture_doc();
        let (r, g, b) = renderer
            .uncoloured_pattern_rgb(&doc, &type4_magenta_separation_space(), &[1.0])
            .unwrap();
        assert!(r > 0.9 && g < 0.05 && b > 0.5 && b < 0.6, "({r}, {g}, {b})");

        let lab = Object::Array(vec![
            Object::Name("Lab".into()),
            Object::Dictionary(HashMap::from([(
                "WhitePoint".to_string(),
                Object::Array(vec![Object::Real(0.9505), Object::Real(1.0), Object::Real(1.089)]),
            )])),
        ]);
        let (r, g, b) = renderer
            .uncoloured_pattern_rgb(&doc, &lab, &[50.0, 0.0, 0.0])
            .unwrap();
        assert!(
            (r - g).abs() < 0.05 && (g - b).abs() < 0.05 && (0.35..0.65).contains(&r),
            "({r}, {g}, {b})"
        );
    }

    fn lab_dict(white_point: Option<&[f64]>, range: Option<&[f64]>) -> Object {
        let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
        let mut dict = HashMap::new();
        if let Some(w) = white_point {
            dict.insert("WhitePoint".to_string(), reals(w));
        }
        if let Some(r) = range {
            dict.insert("Range".to_string(), reals(r));
        }
        Object::Dictionary(dict)
    }

    /// §8.6.5.4, Table 65: L* is 0..100 and a*, b* are bounded by /Range
    /// (default -100..100); "component values falling outside the specified
    /// range shall be adjusted to the nearest valid value without error
    /// indication" (§8.6.5.1). The projection itself does this, for every
    /// caller (a backdrop, an uncoloured pattern, a DeviceN alternate).
    #[test]
    fn test_lab_projection_clamps_components_to_l_star_and_range() {
        let dict = lab_dict(Some(&[0.9505, 1.0, 1.089]), Some(&[-50.0, 60.0, -20.0, 30.0]));
        let at = |l: f32, a: f32, b: f32| project_lab_to_rgb(&dict, &[l, a, b]).unwrap();
        assert_eq!(at(150.0, 0.0, 0.0), at(100.0, 0.0, 0.0), "L* above 100");
        assert_eq!(at(-20.0, 0.0, 0.0), at(0.0, 0.0, 0.0), "L* below 0");
        assert_eq!(at(50.0, 500.0, 0.0), at(50.0, 60.0, 0.0), "a* above /Range");
        assert_eq!(at(50.0, -500.0, 0.0), at(50.0, -50.0, 0.0), "a* below /Range");
        assert_eq!(at(50.0, 0.0, 400.0), at(50.0, 0.0, 30.0), "b* above /Range");
        assert_eq!(at(50.0, 0.0, -400.0), at(50.0, 0.0, -20.0), "b* below /Range");
        // Inside the range nothing moves.
        assert_ne!(at(50.0, 10.0, 0.0), at(50.0, 20.0, 0.0));
        // The default /Range is -100..100.
        let plain = lab_dict(Some(&[0.9505, 1.0, 1.089]), None);
        assert_eq!(
            project_lab_to_rgb(&plain, &[50.0, 300.0, 0.0]),
            project_lab_to_rgb(&plain, &[50.0, 100.0, 0.0])
        );
    }

    /// §8.6.5.4, Table 65: /WhitePoint needs Xw > 0, Yw = 1 and Zw > 0.
    /// Anything else is reported with a structured warning and the default
    /// white (D65) is used in its place, rather than rendering colour from a
    /// white that cannot exist.
    #[test]
    fn test_lab_with_an_invalid_white_point_warns_and_uses_the_default_white() {
        let default = lab_dict(Some(&[0.9505, 1.0, 1.089]), None);
        let expected = project_lab_to_rgb(&default, &[60.0, 20.0, -10.0]);
        for bad in [
            Some(&[0.9505, 0.5, 1.089][..]),
            Some(&[-0.9505, 1.0, 1.089][..]),
            Some(&[0.9505, 1.0, 0.0][..]),
            Some(&[0.9505, 1.0][..]),
            None,
        ] {
            let _ = crate::extractors::warnings::drain_global_warnings();
            let dict = lab_dict(bad, None);
            assert_eq!(project_lab_to_rgb(&dict, &[60.0, 20.0, -10.0]), expected, "{bad:?}");
            let warnings = crate::extractors::warnings::drain_global_warnings();
            assert!(
                warnings.iter().any(|w| w.message.contains("WhitePoint")),
                "{bad:?} is reported: {warnings:?}"
            );
        }
        // A valid white point is neither replaced nor reported.
        let _ = crate::extractors::warnings::drain_global_warnings();
        let d50 = lab_dict(Some(&[0.9642, 1.0, 0.8249]), None);
        assert_ne!(project_lab_to_rgb(&d50, &[60.0, 20.0, -10.0]), expected);
        assert!(!crate::extractors::warnings::drain_global_warnings()
            .iter()
            .any(|w| w.message.contains("WhitePoint")));
    }

    /// §8.6.5.4, Table 70: a CalRGB backdrop's D50 white is carried to the
    /// output's white, as a CalRGB fill's is, not read through the D65
    /// matrix as a yellowish white.
    #[test]
    fn test_cal_rgb_backdrop_adapts_its_white_point() {
        // A diagonal /Matrix takes (1, 1, 1) to the D50 white itself.
        let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
        let dict = Object::Dictionary(HashMap::from([
            ("WhitePoint".to_string(), reals(&[0.9642, 1.0, 0.8249])),
            (
                "Matrix".to_string(),
                reals(&[0.9642, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8249]),
            ),
        ]));
        let (x, y, z) = crate::color::CalRgb::from_dict(dict.as_dict()).to_xyz(1.0, 1.0, 1.0);
        let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
        assert!(r > 0.98 && g > 0.98 && b > 0.98, "({r}, {g}, {b})");
    }

    #[test]
    fn pipeline_resolve_components_short_circuits_for_device_families() {
        // Parity pin. For DeviceRGB / DeviceGray / DeviceCMYK the
        // pipeline must produce the same RGBA the inline shading
        // path would compute (modulo the inline path's
        // long-standing DeviceCMYK truncation bug, which is the
        // entire reason wave 4 exists). The pin here is on the
        // resolver's behaviour, not on the inline path: for each
        // device family the resolved RGBA must equal the
        // mathematically-correct device→RGB conversion.
        let renderer = PageRenderer::new(RenderOptions::default());
        let doc = fixture_doc();
        let color_spaces: HashMap<String, Object> = HashMap::new();

        // DeviceRGB: components pass through verbatim.
        let rgb_space = Object::Name("DeviceRGB".to_string());
        let rgba = renderer
            .pipeline_resolve_components(&doc, &color_spaces, &rgb_space, &[0.5, 0.25, 0.75], 0.8)
            .expect("DeviceRGB must resolve");
        let (r, g, b, a) = rgba;
        assert!(
            (r - 0.5).abs() < 1.0e-6
                && (g - 0.25).abs() < 1.0e-6
                && (b - 0.75).abs() < 1.0e-6
                && (a - 0.8).abs() < 1.0e-6,
            "DeviceRGB must pass components through verbatim with alpha folded; got ({r}, {g}, {b}, {a})"
        );

        // DeviceGray: single component expanded to (g, g, g).
        let gray_space = Object::Name("DeviceGray".to_string());
        let rgba = renderer
            .pipeline_resolve_components(&doc, &color_spaces, &gray_space, &[0.42], 1.0)
            .expect("DeviceGray must resolve");
        let (r, g, b, _a) = rgba;
        assert!(
            (r - 0.42).abs() < 1.0e-6 && (g - 0.42).abs() < 1.0e-6 && (b - 0.42).abs() < 1.0e-6,
            "DeviceGray must expand the single component to (g, g, g); got ({r}, {g}, {b})"
        );

        // DeviceCMYK: process-ink conversion (tetralinear over the 16
        // measured ink corners). Pure cyan (1, 0, 0, 0) lands on the
        // measured cyan corner #00ADEF = (0, 0.6784, 0.9373).
        let cmyk_space = Object::Name("DeviceCMYK".to_string());
        let rgba = renderer
            .pipeline_resolve_components(
                &doc,
                &color_spaces,
                &cmyk_space,
                &[1.0, 0.0, 0.0, 0.0],
                1.0,
            )
            .expect("DeviceCMYK must resolve");
        let (r, g, b, _a) = rgba;
        assert!(
            r.abs() < 1.0e-3 && (g - 0.6784).abs() < 1.0e-3 && (b - 0.9373).abs() < 1.0e-3,
            "DeviceCMYK pure cyan must map to process-ink #00ADEF (0, 0.6784, 0.9373); got ({r}, {g}, {b})"
        );
    }

    // Perf-regression probe: apply_pending_clip's only expensive work is the
    // path-rasterization branch that runs when `pending_clip` is Some. A naive
    // refactor (e.g. dropping the `Option::take` short-circuit, or treating
    // every paint op as a fresh clip) would explode the materialization count
    // to O(paint ops). This test pins the contract by driving the function
    // directly with K paint-op-style invocations and N clip-state changes, and
    // asserting the materialization count equals N — not K.
    //
    // The probe is serialized via `APC_PROBE_LOCK` because it reads / resets a
    // process-wide AtomicU64. No other test in this mod calls
    // `apply_pending_clip`, but the lock keeps the contract safe under future
    // additions and under `cargo test -- --test-threads=1` parity.
    static APC_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn apply_pending_clip_materializes_only_per_clip_state_change() {
        use crate::content::GraphicsStateStack;
        use std::sync::atomic::Ordering;
        use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

        let _guard = APC_PROBE_LOCK.lock().unwrap();

        let pixmap = Pixmap::new(200, 200).expect("pixmap");
        let gs_stack = GraphicsStateStack::new();
        let base_transform = Transform::identity();

        let make_clip_path = || {
            let mut pb = PathBuilder::new();
            pb.push_rect(Rect::from_xywh(10.0, 10.0, 50.0, 50.0).unwrap());
            pb.finish().unwrap()
        };

        // Scenario A: 1 clip-state change followed by K paint-op-style calls
        // with no pending clip. Only the first call should materialize.
        const K: usize = 100;
        APC_MATERIALIZED.store(0, Ordering::Relaxed);
        let mut clip_stack: Vec<Option<Arc<tiny_skia::Mask>>> = vec![None];
        let mut pending: Option<(tiny_skia::Path, FillRule)> =
            Some((make_clip_path(), FillRule::Winding));
        for _ in 0..K {
            apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);
        }
        let after_one_clip = APC_MATERIALIZED.load(Ordering::Relaxed);
        assert_eq!(
            after_one_clip, 1,
            "1 W operator followed by {K} paint ops must materialize the clip \
             mask exactly once (got {after_one_clip})"
        );

        // Scenario B: N clip-state changes each followed by K paint ops.
        // Materialization count must equal N, not K*N.
        const N: usize = 5;
        APC_MATERIALIZED.store(0, Ordering::Relaxed);
        let mut clip_stack: Vec<Option<Arc<tiny_skia::Mask>>> = vec![None];
        for _ in 0..N {
            let mut pending: Option<(tiny_skia::Path, FillRule)> =
                Some((make_clip_path(), FillRule::Winding));
            for _ in 0..K {
                apply_pending_clip(
                    &mut pending,
                    &mut clip_stack,
                    &pixmap,
                    base_transform,
                    &gs_stack,
                );
            }
        }
        let after_n_clips = APC_MATERIALIZED.load(Ordering::Relaxed);
        assert_eq!(
            after_n_clips, N as u64,
            "{N} W operators each followed by {K} paint ops must materialize \
             exactly {N} times (got {after_n_clips})"
        );
    }

    /// `q` shares the clip mask with its parent, and a write un-shares
    /// it — the two halves of the claim, asserted together because either
    /// alone is satisfied by the wrong implementation.
    ///
    /// Sharing without copy-on-write is fast and corrupts the parent. Copying
    /// on every `q` is correct and is the cost being removed. Only the pair
    /// distinguishes them, so this test counts the copies *and* checks the
    /// parent's mask, and `tests/test_nested_clip_does_not_leak_into_the_
    /// enclosing_scope.rs` asserts the rendered consequence.
    /// A path paint whose device bounds miss the canvas is rejected
    /// before it is colour-resolved and handed to the rasteriser, and the
    /// crop it was rejected from is still that crop of the full render.
    ///
    /// Four squares, one per quadrant with a margin, and a diagonal stroke in
    /// the top-right one. Rendering the bottom-left quadrant as a region can
    /// reach only the bottom-left square: the other three fills and the
    /// stroke miss the crop pixmap and must be counted as rejected. The
    /// full-page render rejects nothing, which is the control — a predicate
    /// that fired on an on-canvas paint would be a visible bug elsewhere but
    /// here shows up as a count. The region is then compared pixel for pixel
    /// with the same rectangle of the full render, the property the region render's
    /// image half is already pinned to in `tests/`.
    #[test]
    fn a_path_that_cannot_reach_the_canvas_is_rejected_and_the_crop_is_unchanged() {
        use std::sync::atomic::Ordering;

        let pdf = quadrant_squares_pdf();
        let doc = crate::document::PdfDocument::from_bytes(pdf).expect("open");
        let mut opts = crate::rendering::RenderOptions::default();
        opts.dpi = 72;

        let _guard = OFF_CANVAS_PROBE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        PATHS_REJECTED_OFF_CANVAS.store(0, Ordering::Relaxed);
        let full = crate::rendering::render_page(&doc, 0, &opts).expect("render");
        assert_eq!(
            PATHS_REJECTED_OFF_CANVAS.load(Ordering::Relaxed),
            0,
            "every paint on the page reaches the full canvas; none may be rejected"
        );

        PATHS_REJECTED_OFF_CANVAS.store(0, Ordering::Relaxed);
        let region = crate::rendering::render_page_region(&doc, 0, (0.0, 0.0, 100.0, 100.0), &opts)
            .expect("render region");
        let rejected = PATHS_REJECTED_OFF_CANVAS.load(Ordering::Relaxed);
        assert_eq!(
            rejected, 4,
            "three squares and the stroke lie wholly outside the bottom-left quadrant and \
             must be rejected before they are painted (rejected {rejected})"
        );

        let full = image::load_from_memory(&full.data)
            .expect("decode png")
            .to_rgba8();
        let region = image::load_from_memory(&region.data)
            .expect("decode png")
            .to_rgba8();
        assert_eq!((region.width(), region.height()), (100, 100));
        // The bottom-left quadrant of a 200-row page is rows 100..200.
        let differing = (0..100)
            .flat_map(|y| (0..100).map(move |x| (x, y)))
            .filter(|&(x, y)| region.get_pixel(x, y) != full.get_pixel(x, 100 + y))
            .count();
        assert_eq!(differing, 0, "the region must be that crop of the full render");
        // And the one square that does reach the crop was painted: its centre
        // is (50, 50) in PDF space, row 50 of the region.
        let blue = region.get_pixel(50, 50).0;
        assert!(
            blue[2] > 240 && blue[0] < 16,
            "the bottom-left square is on the crop and must paint (got {blue:?})"
        );
    }

    /// Serialises the off-canvas probe: it resets and reads a process-wide
    /// counter that any other test's render would also advance.
    static OFF_CANVAS_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A 200x200 page with a 60x60 square in each quadrant — blue at the
    /// bottom left, red at the bottom right, green at the top left, black at
    /// the top right — and a diagonal stroke across the top-right one. Each
    /// square keeps a 20 pt margin from the quadrant edges so that a crop to
    /// one quadrant leaves the other three strictly outside it. The stroke
    /// keeps 30 pt: its ink may reach `width / 2 * miter_limit` past its
    /// path (4 pt wide, the default limit of 10), which is 20 pt, and the
    /// reject must not be asked to cut that closer than the outline can go.
    fn quadrant_squares_pdf() -> Vec<u8> {
        let content: &[u8] = b"0 0 1 rg 20 20 60 60 re f \
                               1 0 0 rg 120 20 60 60 re f \
                               0 1 0 rg 20 120 60 60 re f \
                               0 0 0 rg 120 120 60 60 re f \
                               1 1 0 RG 4 w 130 130 m 180 180 l S";
        let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        o4.extend_from_slice(content);
        o4.extend_from_slice(b"\nendstream");
        let objs: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
            o4,
        ];
        assemble_pdf(&objs)
    }

    /// Serialises the two soft-mask probes below: each resets and reads a
    /// process-wide counter that the other's render would also advance.
    static SMASK_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The soft-mask modulation visits only the pixels the paint
    /// touched.
    ///
    /// The rendered page is identical either way — `m * d + (1 - m) * d` is
    /// `d` — so the saving is unobservable in the output and is asserted here
    /// instead. `tests/test_a_soft_mask_modulates_only_what_the_paint_
    /// touched.rs` asserts the behaviour that must not change.
    #[test]
    fn a_soft_mask_skips_the_pixels_the_paint_did_not_touch() {
        use std::sync::atomic::Ordering;

        // A 200x200 page whose only masked paint is a 200x40 band: 8,000 of
        // the 40,000 pixels are touched, so at least three quarters of the
        // canvas must never be visited.
        let pdf = masked_band_pdf();
        let doc = crate::document::PdfDocument::from_bytes(pdf).expect("open");
        let mut opts = crate::rendering::RenderOptions::default();
        opts.dpi = 72;

        // Both soft-mask counters are process-wide; the sibling test below
        // renders under the same lock so neither reads the other's skips.
        let _guard = SMASK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SMASK_PIXELS_SKIPPED.store(0, Ordering::Relaxed);
        crate::rendering::render_page(&doc, 0, &opts).expect("render");
        let skipped = SMASK_PIXELS_SKIPPED.load(Ordering::Relaxed);

        // The band is 40 of 200 rows. Everything above and below it is
        // untouched by the paint and must be skipped; the bound is stated
        // loosely because antialiasing at the band edges legitimately marks
        // a row either side.
        assert!(
            skipped >= 30_000,
            "a 200x40 band on a 200x200 page leaves at least 30,000 of the 40,000 \
             pixels untouched, and the modulation must not visit them (skipped {skipped})"
        );
        assert!(
            skipped < 40_000,
            "the band itself is painted, so the modulation must still visit those \
             pixels — skipping all 40,000 would mean the mask was never applied \
             (skipped {skipped})"
        );
    }

    /// The `/BC` backdrop is pre-filled only where the paint landed.
    ///
    /// The backdrop is read by the modulation, and the modulation skips every
    /// pixel the paint did not touch, so a backdrop written there is written
    /// for nobody. The output is identical either way, which the assertions on
    /// the pixels check by hand: `/BC [1]` is white, so the mask is 1 wherever
    /// the group painted nothing and the band shows; the group paints the left
    /// half black, so the mask is 0 there and the band is hidden.
    #[test]
    fn a_soft_mask_backdrop_is_prefilled_only_where_the_paint_landed() {
        use std::sync::atomic::Ordering;

        let pdf = masked_band_pdf_with("/BC [1]", b"0 0 0 rg 0 0 100 200 re f");
        let doc = crate::document::PdfDocument::from_bytes(pdf).expect("open");
        let mut opts = crate::rendering::RenderOptions::default();
        opts.dpi = 72;

        let _guard = SMASK_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SMASK_BACKDROP_PIXELS_SKIPPED.store(0, Ordering::Relaxed);
        let png = crate::rendering::render_page(&doc, 0, &opts)
            .expect("render")
            .data;
        let skipped = SMASK_BACKDROP_PIXELS_SKIPPED.load(Ordering::Relaxed);

        // Same bounds as the modulation test: the band is 40 of 200 rows, and
        // antialiasing may legitimately widen it by a row either side.
        assert!(
            skipped >= 30_000,
            "a 200x40 band on a 200x200 page leaves at least 30,000 of the 40,000 pixels \
             untouched, and the /BC pre-fill must not write them (skipped {skipped})"
        );
        assert!(
            skipped < 40_000,
            "the band itself is painted and reads the backdrop, so the pre-fill must still \
             cover it — skipping all 40,000 would mean no backdrop at all (skipped {skipped})"
        );

        // Output identity, derived from the fixture rather than from a second
        // render: the band is PDF y 80..120, image rows 80..120.
        let img = image::load_from_memory(&png)
            .expect("decode png")
            .to_rgba8();
        let shown = img.get_pixel(150, 100).0;
        let hidden = img.get_pixel(50, 100).0;
        let above = img.get_pixel(150, 40).0;
        assert!(
            shown[0] < 16 && shown[1] < 16 && shown[2] < 16,
            "right half: the group painted nothing, the white /BC backdrop gives mask 1, \
             the black band shows (got {shown:?})"
        );
        assert!(
            hidden[0] > 240 && hidden[1] > 240 && hidden[2] > 240,
            "left half: the group painted black, mask 0, the band is hidden (got {hidden:?})"
        );
        assert!(
            above[0] > 240 && above[1] > 240 && above[2] > 240,
            "above the band nothing was painted (got {above:?})"
        );
    }

    /// A 200x200 page with a luminosity soft mask over a 200x40 black band.
    /// Shared by the tests above; kept beside them rather than in the fixture
    /// file because the counters they drive are crate-private.
    fn masked_band_pdf() -> Vec<u8> {
        masked_band_pdf_with("/BC [0]", b"1 1 1 rg 0 0 100 200 re f")
    }

    /// [`masked_band_pdf`] with the soft mask's `/BC` entry (`""` for none)
    /// and the mask group's content stream chosen by the caller.
    fn masked_band_pdf_with(backdrop: &str, mask_form: &[u8]) -> Vec<u8> {
        let content: &[u8] = b"/GS1 gs 0 0 0 rg 0 80 200 40 re f";
        let mut objs: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /Resources << /ExtGState << /GS1 5 0 R >> >> >>"
                .to_vec(),
        ];
        let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        o4.extend_from_slice(content);
        o4.extend_from_slice(b"\nendstream");
        objs.push(o4);
        objs.push(
            format!(
                "<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R {backdrop} >> >>"
            )
            .into_bytes(),
        );
        let mut o6 = format!(
            "<< /Type /XObject /Subtype /Form /FormType 1 /BBox [0 0 200 200] \
             /Resources << >> /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
             /Length {} >>\nstream\n",
            mask_form.len()
        )
        .into_bytes();
        o6.extend_from_slice(mask_form);
        o6.extend_from_slice(b"\nendstream");
        objs.push(o6);
        assemble_pdf(&objs)
    }

    /// Lay `objs` out as objects 1..=n of a PDF whose catalog is object 1.
    fn assemble_pdf(objs: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offs = Vec::new();
        for (i, body) in objs.iter().enumerate() {
            offs.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(body);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offs {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
                objs.len() + 1,
                xref
            )
            .as_bytes(),
        );
        out
    }

    #[test]
    fn test_a_turned_oversized_image_hands_the_blit_its_footprint_not_its_samples() {
        // 600 x 600 grey samples, a quarter turn round, on 72 x 72 device
        // pixels at 72 dpi.
        let side = 600usize;
        let samples = vec![128u8; side * side];
        let content: &[u8] = b"q 0 72 -72 0 72 0 cm /Im0 Do Q";
        let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        o4.extend_from_slice(content);
        o4.extend_from_slice(b"\nendstream");
        let mut o5 = format!(
            "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n",
            samples.len()
        )
        .into_bytes();
        o5.extend_from_slice(&samples);
        o5.extend_from_slice(b"\nendstream");
        let pdf = assemble_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Contents 4 0 R \
              /Resources << /XObject << /Im0 5 0 R >> >> >>"
                .to_vec(),
            o4,
            o5,
        ]);
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        BLIT_SOURCE_PIXELS.with(|n| n.set(0));
        let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72));
        renderer.render_page(&doc, 0).unwrap();
        let handed = BLIT_SOURCE_PIXELS.with(|n| n.get());
        assert_eq!(handed, 72 * 72, "a 600 x 600 image on a 72 x 72 footprint");
    }

    #[test]
    fn nested_clips_share_until_written() {
        use std::sync::atomic::Ordering;
        use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

        let _guard = APC_PROBE_LOCK.lock().unwrap();

        let pixmap = Pixmap::new(64, 64).expect("pixmap");
        let gs_stack = GraphicsStateStack::new();
        let base_transform = Transform::identity();
        let rect_path = |x, y, w, h| {
            let mut pb = PathBuilder::new();
            pb.push_rect(Rect::from_xywh(x, y, w, h).unwrap());
            pb.finish().unwrap()
        };

        // Establish an outer clip covering the left half.
        CLIP_DEEP_COPIES.store(0, Ordering::Relaxed);
        let mut clip_stack: Vec<Option<Arc<tiny_skia::Mask>>> = vec![None];
        let mut pending = Some((rect_path(0.0, 0.0, 32.0, 64.0), FillRule::Winding));
        apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);
        assert_eq!(
            CLIP_DEEP_COPIES.load(Ordering::Relaxed),
            0,
            "establishing the first clip allocates a mask; it must not also copy one"
        );

        // `q`: share the parent's handle, exactly as the operator loop does.
        let parent = clip_stack
            .last()
            .cloned()
            .flatten()
            .expect("outer clip present");
        clip_stack.push(Some(Arc::clone(&parent)));
        assert_eq!(
            Arc::strong_count(&parent),
            3,
            "the mask must be SHARED across the save, not copied: the parent slot, \
             the child slot and this local handle are the three owners"
        );

        // A sample the outer clip admits and the inner one will not.
        let probe = |m: &tiny_skia::Mask| m.data()[32 * 64 + 8];
        let before = probe(&parent);
        assert!(before > 0, "the outer clip must admit the probe point to begin with");

        // Clip further inside the scope. This is the write, and it must copy.
        let mut pending = Some((rect_path(0.0, 0.0, 4.0, 64.0), FillRule::Winding));
        apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);
        assert_eq!(
            CLIP_DEEP_COPIES.load(Ordering::Relaxed),
            1,
            "the one write to a shared mask must un-share it exactly once"
        );

        // The child narrowed; the parent did not.
        let child = clip_stack
            .last()
            .and_then(|c| c.as_deref())
            .expect("child clip");
        assert_eq!(
            probe(child),
            0,
            "the inner clip excludes the probe point, so the child's mask must be closed there"
        );
        assert_eq!(
            probe(&parent),
            before,
            "the parent's mask must be byte-for-byte what it was before the child clipped — \
             this is the assertion an in-place mutation of the shared allocation fails"
        );

        // `Q`: the child's copy is dropped and the parent is sole owner again.
        clip_stack.pop();
        assert_eq!(
            Arc::strong_count(&parent),
            2,
            "after the restore only the depth-0 slot and this local handle hold the mask"
        );
    }

    /// A clip path intersected into an existing mask must produce, byte for
    /// byte, what `tiny_skia::Mask::intersect_path` produces.
    ///
    /// That library call rasterises the path into a second page-sized mask
    /// and multiplies every pixel of the two, so a `re W n` inside a `q`
    /// costs three passes over the page however small the rectangle. The
    /// renderer is free to do less work than that, but not to paint a
    /// different pixel: the antialiased edge of a rotated clip, a clip that
    /// reaches past the page, and one that misses the page entirely are the
    /// cases where a shortcut would show, so each is pinned here against the
    /// library's answer on a copy of the same mask.
    #[test]
    fn clip_intersection_matches_the_library_byte_for_byte() {
        use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

        let _guard = APC_PROBE_LOCK.lock().unwrap();

        let (w, h) = (97u32, 61u32);
        let pixmap = Pixmap::new(w, h).expect("pixmap");
        let gs_stack = GraphicsStateStack::new();
        let rect_path = |x, y, rw, rh| {
            let mut pb = PathBuilder::new();
            pb.push_rect(Rect::from_xywh(x, y, rw, rh).unwrap());
            pb.finish().unwrap()
        };
        let mut circle = PathBuilder::new();
        circle.push_circle(40.3, 30.7, 17.9);
        let circle = circle.finish().unwrap();

        // An outer clip with an antialiased, non-axis-aligned edge so that the
        // existing mask holds partial coverage the multiply has to honour.
        let outer = rect_path(3.4, 2.6, 80.2, 50.9);
        let outer_transform = Transform::from_rotate_at(7.0, 48.0, 30.0);

        let cases: Vec<(&str, tiny_skia::Path, FillRule, Transform)> = vec![
            (
                "axis-aligned fractional rect",
                rect_path(10.25, 8.75, 30.5, 20.5),
                FillRule::Winding,
                Transform::identity(),
            ),
            (
                "rotated rect",
                rect_path(20.0, 10.0, 40.0, 25.0),
                FillRule::Winding,
                Transform::from_rotate_at(31.0, 40.0, 22.0),
            ),
            ("circle, even-odd", circle.clone(), FillRule::EvenOdd, Transform::identity()),
            (
                "rect reaching past every page edge",
                rect_path(-20.0, -10.0, 140.0, 90.0),
                FillRule::Winding,
                Transform::identity(),
            ),
            (
                "rect hanging off the right and bottom",
                rect_path(70.5, 40.5, 60.0, 60.0),
                FillRule::Winding,
                Transform::identity(),
            ),
            (
                "rect wholly off the page",
                rect_path(200.0, 200.0, 10.0, 10.0),
                FillRule::Winding,
                Transform::identity(),
            ),
            (
                "scaled and translated ctm",
                rect_path(1.0, 1.0, 5.0, 3.0),
                FillRule::Winding,
                Transform::from_row(6.3, 0.0, 0.0, -6.3, 12.7, 55.2),
            ),
        ];

        for (name, path, rule, transform) in cases {
            // The renderer's answer: an outer clip, a `q` that shares it, then
            // the inner clip written into the shared handle.
            let mut clip_stack: Vec<Option<Arc<tiny_skia::Mask>>> = vec![None];
            let mut pending = Some((outer.clone(), FillRule::Winding));
            apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, outer_transform, &gs_stack);
            let parent = clip_stack.last().cloned().flatten().expect("outer clip");
            clip_stack.push(Some(Arc::clone(&parent)));
            let mut pending = Some((path.clone(), rule));
            apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, transform, &gs_stack);
            let child = clip_stack
                .last()
                .and_then(|c| c.as_deref())
                .expect("inner clip");

            // The library's answer on a copy of the same outer mask.
            let mut expected = (*parent).clone();
            expected.intersect_path(&path, rule, true, transform);

            assert_eq!(child.width(), w);
            assert_eq!(child.height(), h);
            let first_diff = child
                .data()
                .iter()
                .zip(expected.data())
                .position(|(a, b)| a != b);
            assert!(
                first_diff.is_none(),
                "{name}: the renderer's clip differs from the library's at pixel index {:?} \
                 (ours {}, library {})",
                first_diff,
                first_diff.map(|i| child.data()[i]).unwrap_or(0),
                first_diff.map(|i| expected.data()[i]).unwrap_or(0),
            );
        }
    }

    /// The intersection touches only the clip's own footprint. The
    /// rendered mask is identical either way — the test above says so — so
    /// the saving is asserted through the pixel counter.
    #[test]
    fn clip_intersection_works_only_within_the_path_bounds() {
        use std::sync::atomic::Ordering;
        use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

        let _guard = APC_PROBE_LOCK.lock().unwrap();

        let pixmap = Pixmap::new(400, 300).expect("pixmap");
        let gs_stack = GraphicsStateStack::new();
        let rect_path = |x, y, w, h| {
            let mut pb = PathBuilder::new();
            pb.push_rect(Rect::from_xywh(x, y, w, h).unwrap());
            pb.finish().unwrap()
        };
        let mut clip_stack: Vec<Option<Arc<tiny_skia::Mask>>> = vec![None];
        let mut pending = Some((rect_path(0.0, 0.0, 400.0, 300.0), FillRule::Winding));
        apply_pending_clip(
            &mut pending,
            &mut clip_stack,
            &pixmap,
            Transform::identity(),
            &gs_stack,
        );
        clip_stack.push(clip_stack.last().cloned().flatten());

        // A 20 x 10 field box, as a form widget clips to.
        CLIP_PIXELS_MULTIPLIED.store(0, Ordering::Relaxed);
        let mut pending = Some((rect_path(100.5, 50.25, 20.0, 10.0), FillRule::Winding));
        apply_pending_clip(
            &mut pending,
            &mut clip_stack,
            &pixmap,
            Transform::identity(),
            &gs_stack,
        );
        let multiplied = CLIP_PIXELS_MULTIPLIED.load(Ordering::Relaxed);
        assert!(
            (200..=(20 + 4) * (10 + 4)).contains(&multiplied),
            "a 20 x 10 clip on a 400 x 300 page must multiply about 20 x 10 pixels, \
             not the whole page; got {multiplied}"
        );
    }

    /// §8.9.5.3: an upscale is smoothed only under /Interpolate; a
    /// downscale is averaged either way.
    #[test]
    fn image_blit_quality_follows_interpolate_on_an_upscale() {
        use tiny_skia::FilterQuality;
        let up = Transform::from_scale(20.0, 20.0);
        let down = Transform::from_scale(0.5, 0.5);
        assert_eq!(image_blit_quality(up, false), FilterQuality::Nearest);
        assert_eq!(image_blit_quality(up, true), FilterQuality::Bicubic);
        assert_eq!(image_blit_quality(down, false), FilterQuality::Bilinear);
    }

    /// §8.7.4.5.4: unextended, a radial shading covers the blend circles
    /// between its end circles — a disk when they shrink, a capsule when
    /// they move at one radius, a ring when the start sits inside the end —
    /// and a point takes the largest painted circle through it.
    #[test]
    fn test_radial_blend_covers_the_blend_circles() {
        let s_at = |circles, x, y| RadialBlend::new(circles, false, false).unwrap().s_at(x, y);
        let shrinking = [(50.0, 50.0, 40.0), (50.0, 50.0, 0.0)];
        assert_eq!(s_at(shrinking, 50.0, 50.0), Some(1.0));
        assert!(s_at(shrinking, 80.0, 50.0).is_some());
        assert_eq!(s_at(shrinking, 95.0, 50.0), None);
        let capsule = [(10.0, 50.0, 10.0), (90.0, 50.0, 10.0)];
        assert!(s_at(capsule, 50.0, 55.0).is_some());
        assert!(s_at(capsule, 3.0, 50.0).is_some());
        assert_eq!(s_at(capsule, 50.0, 65.0), None);
        let ring = [(50.0, 50.0, 10.0), (50.0, 50.0, 40.0)];
        assert_eq!(s_at(ring, 50.0, 50.0), None);
        assert!(s_at(ring, 75.0, 50.0).is_some());
        // A start point outside the end circle: through the end circle's
        // centre pass s = 55/85 and s = 2.2; only the first is painted
        // unextended, the second once the end is extended.
        let cone = [(5.0, 50.0, 0.0), (60.0, 50.0, 30.0)];
        let s = s_at(cone, 60.0, 50.0).unwrap();
        assert!((s - 55.0 / 85.0).abs() < 1e-9, "{s}");
        let extended = RadialBlend::new(cone, false, true)
            .unwrap()
            .s_at(60.0, 50.0)
            .unwrap();
        assert!((extended - 2.2).abs() < 1e-9, "{extended}");
        assert!(RadialBlend::new([(0.0, 0.0, 0.0), (9.0, 9.0, 0.0)], false, false).is_none());
    }

    /// The unextended shading is worked out in shading space, so an
    /// anisotropic matrix shades an ellipse.
    #[test]
    fn test_radial_blend_follows_an_anisotropic_matrix() {
        let mut pixmap = Pixmap::new(100, 100).unwrap();
        let blend =
            RadialBlend::new([(25.0, 50.0, 0.0), (25.0, 50.0, 20.0)], false, false).unwrap();
        let ramp = [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))];
        let stretched = Transform::from_row(2.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        paint_radial_blend_circles(
            &mut pixmap,
            &blend,
            stretched,
            &ramp,
            tiny_skia::BlendMode::SourceOver,
            None,
        );
        let alpha = |x: u32, y: u32| pixmap.data()[((y * 100 + x) * 4 + 3) as usize];
        assert_eq!(alpha(85, 50), 255);
        assert_eq!(alpha(50, 75), 0);
    }

    /// §8.10.1–8.10.2, §11.4.6: each element of a knockout group is
    /// painted inside the clip at Do and in the state it inherits — a fill
    /// with no colour of its own takes the inherited red, and nothing lands
    /// outside the clip.
    #[test]
    fn test_knockout_group_paints_inside_the_clip_in_the_inherited_state() {
        let mut renderer = PageRenderer::new(RenderOptions::default());
        let doc = fixture_doc();
        let mut pixmap = Pixmap::new(40, 40).unwrap();
        pixmap.fill(tiny_skia::Color::WHITE);
        let mut clip = tiny_skia::Mask::new(40, 40).unwrap();
        clip.data_mut()[..40 * 20].fill(255);
        let mut inherited = GraphicsState::new();
        inherited.fill_color_space = "DeviceRGB".to_string();
        inherited.fill_color_components = smallvec![1.0, 0.0, 0.0];
        inherited.fill_color_rgb = (1.0, 0.0, 0.0);
        let ops = [
            Operator::Rectangle {
                x: 0.0,
                y: 0.0,
                width: 40.0,
                height: 40.0,
            },
            Operator::Fill,
        ];
        renderer
            .execute_knockout_group(
                &mut pixmap,
                Transform::identity(),
                &ops,
                &doc,
                0,
                &Object::Dictionary(HashMap::new()),
                Some(&clip),
                Some(&inherited),
            )
            .unwrap();
        let px = |x: u32, y: u32| {
            let o = ((y * 40 + x) * 4) as usize;
            (pixmap.data()[o], pixmap.data()[o + 1], pixmap.data()[o + 2])
        };
        assert_eq!(px(20, 5), (255, 0, 0), "inside the clip, the inherited red");
        assert_eq!(px(20, 35), (255, 255, 255), "outside the clip, untouched");
    }

    /// Table 146: a /Matte pre-blend is undone — 0.5 grey at α 0.5 over a
    /// white matte is stored as 0.75 and comes back as 0.5 — and a pixel
    /// the mask hides entirely, or a mask of another size, is left alone.
    #[test]
    fn test_unpremultiply_matte_undoes_the_pre_blend() {
        let mut rgba = image::RgbaImage::from_pixel(2, 1, image::Rgba([191, 191, 191, 255]));
        let mask = image::GrayImage::from_raw(2, 1, vec![128, 0]).unwrap();
        unpremultiply_matte(&mut rgba, &mask, (1.0, 1.0, 1.0));
        assert!(rgba.get_pixel(0, 0)[0].abs_diff(128) <= 2, "{:?}", rgba.get_pixel(0, 0));
        assert_eq!(rgba.get_pixel(1, 0)[0], 191);
        let small = image::GrayImage::from_raw(1, 1, vec![128]).unwrap();
        unpremultiply_matte(&mut rgba, &small, (1.0, 1.0, 1.0));
        assert_eq!(rgba.get_pixel(1, 0)[0], 191);
    }

    /// Table 58: /TR as a function serves every component; /Identity and
    /// /Default are the identity; an array gives one function per
    /// component, an /Identity entry leaving its component alone.
    #[test]
    fn test_transfer_tables_read_a_function_names_and_an_array() {
        let doc = fixture_doc();
        let invert = Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(2)),
            (
                "Domain".to_string(),
                Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
            ),
            ("C0".to_string(), Object::Array(vec![Object::Integer(1)])),
            ("C1".to_string(), Object::Array(vec![Object::Integer(0)])),
            ("N".to_string(), Object::Integer(1)),
        ]));
        let t = transfer_tables(&doc, &invert).expect("a function is a table");
        assert_eq!(t.map_bytes([0, 0, 0]), [255, 255, 255]);
        assert!(transfer_tables(&doc, &Object::Name("Identity".into())).is_none());
        assert!(transfer_tables(&doc, &Object::Name("Default".into())).is_none());
        let identity = Object::Name("Identity".into());
        let array = Object::Array(vec![invert, identity.clone(), identity.clone(), identity]);
        let t = transfer_tables(&doc, &array).expect("one inverting component");
        assert_eq!(t.map_bytes([0, 0, 0]), [255, 0, 0]);
    }

    /// §11.6.7: a pattern cell blends with the page when its graphics states
    /// set a blend mode other than Normal or Compatible.
    #[test]
    fn test_resources_set_a_blend_mode_reads_the_graphics_states() {
        let doc = fixture_doc();
        let resources = |mode: Object| {
            Object::Dictionary(HashMap::from([(
                "ExtGState".to_string(),
                Object::Dictionary(HashMap::from([(
                    "G0".to_string(),
                    Object::Dictionary(HashMap::from([("BM".to_string(), mode)])),
                )])),
            )]))
        };
        assert!(resources_set_a_blend_mode(&resources(Object::Name("Multiply".into())), &doc));
        assert!(!resources_set_a_blend_mode(&resources(Object::Name("Normal".into())), &doc));
        assert!(!resources_set_a_blend_mode(&resources(Object::Name("Compatible".into())), &doc));
        let array = Object::Array(vec![Object::Name("Screen".into())]);
        assert!(resources_set_a_blend_mode(&resources(array), &doc));
        assert!(!resources_set_a_blend_mode(&Object::Dictionary(HashMap::new()), &doc));
    }

    /// Table 95: a /BBox of zero area clips the whole form away.
    #[test]
    fn form_bbox_clip_of_zero_area_hides_everything() {
        let pixmap = Pixmap::new(20, 20).unwrap();
        let bbox = |b: [i64; 4]| {
            HashMap::from([(
                "BBox".to_string(),
                Object::Array(b.iter().map(|&v| Object::Integer(v)).collect()),
            )])
        };
        let mask = form_bbox_clip_padded(&bbox([0, 0, 0, 10]), &pixmap, Transform::identity(), 0.0)
            .expect("a clip, not no clip");
        assert!(mask.data().iter().all(|&a| a == 0));
        let mask =
            form_bbox_clip_padded(&bbox([0, 0, 10, 10]), &pixmap, Transform::identity(), 0.0)
                .unwrap();
        assert!(mask.data().iter().any(|&a| a > 0));
    }

    /// §7.3.10: an indirect /Matrix and /BBox, and indirect elements of
    /// them, are read as direct arrays.
    #[test]
    fn with_direct_geometry_resolves_indirect_entries() {
        let pdf = {
            let objects = [
                "<< /Type /Catalog /Pages 2 0 R >>",
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
                "[2 0 0 2 100 50]",
                "7",
            ];
            let mut pdf = b"%PDF-1.4\n".to_vec();
            let mut offsets = Vec::new();
            for (i, o) in objects.iter().enumerate() {
                offsets.push(pdf.len());
                pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
            }
            let xref = pdf.len();
            pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
            for off in &offsets {
                pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            pdf.extend_from_slice(
                format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                    .as_bytes(),
            );
            pdf
        };
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let r = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
        let dict = HashMap::from([
            ("Matrix".to_string(), r(4)),
            (
                "BBox".to_string(),
                Object::Array(vec![Object::Integer(0), Object::Integer(0), r(5), r(5)]),
            ),
        ]);
        let out = with_direct_geometry(&dict, &doc);
        assert_eq!(out.get("Matrix").and_then(Object::as_array).map(Vec::len), Some(6));
        assert_eq!(
            out.get("BBox")
                .and_then(Object::as_array)
                .and_then(|a| a[2].as_integer()),
            Some(7)
        );
    }

    /// `type3_font_matrix` returns the explicit `/FontMatrix` when well-formed,
    /// and falls back to the Type 1 default for missing / malformed entries.
    #[test]
    fn type3_font_matrix_parse() {
        // Explicit, well-formed matrix is honoured.
        let mut d: HashMap<String, Object> = HashMap::new();
        d.insert(
            "FontMatrix".into(),
            Object::Array(vec![
                Object::Real(0.01),
                Object::Integer(0),
                Object::Integer(0),
                Object::Real(0.02),
                Object::Integer(5),
                Object::Integer(6),
            ]),
        );
        let m = type3_font_matrix(&d);
        assert!((m.sx - 0.01).abs() < 1e-9 && (m.sy - 0.02).abs() < 1e-9);
        assert!((m.tx - 5.0).abs() < 1e-6 && (m.ty - 6.0).abs() < 1e-6);

        // Missing entry → 1/1000 default.
        let empty: HashMap<String, Object> = HashMap::new();
        let def = type3_font_matrix(&empty);
        assert!((def.sx - 0.001).abs() < 1e-9 && (def.sy - 0.001).abs() < 1e-9);

        // Wrong arity → default.
        let mut bad: HashMap<String, Object> = HashMap::new();
        bad.insert("FontMatrix".into(), Object::Array(vec![Object::Real(0.5)]));
        let badm = type3_font_matrix(&bad);
        assert!((badm.sx - 0.001).abs() < 1e-9);
    }

    /// Build a minimal single-page PDF with a Type 3 font whose only glyph
    /// (`/rect`, code 65) is a `d1` stencil that fills a 700×700 glyph-space
    /// rectangle. The page shows it once, at font size 100, after setting the
    /// fill colour to red.
    fn build_type3_rect_pdf() -> Vec<u8> {
        let mut pdf = Vec::new();
        let mut offsets: Vec<usize> = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"3 0 obj\n\
              << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
                 /Contents 4 0 R\n\
                 /Resources << /Font << /T3 5 0 R >> >>\n\
              >>\nendobj\n\n",
        );

        // Page content: red fill, then show code 65 at size 100 near (10,10).
        let content = b"BT /T3 100 Tf 1 0 0 rg 10 10 Td (A) Tj ET";
        offsets.push(pdf.len());
        let hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
        pdf.extend_from_slice(hdr.as_bytes());
        pdf.extend_from_slice(content);
        pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

        // Type 3 font dictionary.
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"5 0 obj\n\
              << /Type /Font /Subtype /Type3 /FontBBox [0 0 750 750]\n\
                 /FontMatrix [0.001 0 0 0.001 0 0]\n\
                 /FirstChar 65 /LastChar 65 /Widths [700]\n\
                 /Encoding 6 0 R /CharProcs 7 0 R >>\nendobj\n\n",
        );

        // Encoding: code 65 → glyph name /rect.
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"6 0 obj\n<< /Type /Encoding /Differences [65 /rect] >>\nendobj\n\n",
        );

        // CharProcs: /rect → glyph stream 8.
        offsets.push(pdf.len());
        pdf.extend_from_slice(b"7 0 obj\n<< /rect 8 0 R >>\nendobj\n\n");

        // Glyph description: d1 stencil filling a 700×700 glyph-space rect.
        let glyph = b"700 0 0 0 700 700 d1 0 0 700 700 re f";
        offsets.push(pdf.len());
        let ghdr = format!("8 0 obj\n<< /Length {} >>\nstream\n", glyph.len());
        pdf.extend_from_slice(ghdr.as_bytes());
        pdf.extend_from_slice(glyph);
        pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

        let xref_offset = pdf.len();
        let n_obj = offsets.len() + 1;
        let mut xref = format!("xref\n0 {}\n", n_obj);
        xref.push_str("0000000000 65535 f \n");
        for off in &offsets {
            xref.push_str(&format!("{:010} 00000 n \n", off));
        }
        pdf.extend_from_slice(xref.as_bytes());
        let trailer = format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            n_obj, xref_offset
        );
        pdf.extend_from_slice(trailer.as_bytes());
        pdf
    }

    /// The Type 3 `d1` glyph paints a filled rectangle that takes the current
    /// (red) fill colour, producing non-blank red pixels in the glyph cell.
    #[test]
    fn type3_d1_glyph_renders_filled_rect() {
        use crate::document::PdfDocument;

        let pdf = build_type3_rect_pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("parse Type3 PDF");

        let opts = RenderOptions {
            format: ImageFormat::RawRgba8,
            ..RenderOptions::with_dpi(150)
        };
        let mut renderer = PageRenderer::new(opts);
        let img = renderer.render_page(&doc, 0).expect("render page");

        assert_eq!(img.format, ImageFormat::RawRgba8);
        assert_eq!(img.data.len(), (img.width * img.height * 4) as usize);

        // Count red pixels: R high, G/B low. A blank page (glyph not painted)
        // yields zero; the d1 stencil taking the current fill colour yields a
        // solid red rectangle.
        let mut red = 0usize;
        for px in img.data.as_chunks::<4>().0 {
            if px[0] > 200 && px[1] < 80 && px[2] < 80 {
                red += 1;
            }
        }
        assert!(
            red > 200,
            "expected a red Type3 d1 glyph rectangle, found {red} red pixels \
             in a {}x{} image",
            img.width,
            img.height
        );
    }

    /// Build a minimal single-page PDF whose only content is a `Do` of an
    /// image XObject declaring `/Height 0`. The image decodes to an empty
    /// buffer, so the blit dimensions computed by `render_image` are
    /// degenerate.
    fn build_zero_height_image_pdf() -> Vec<u8> {
        let mut pdf = Vec::new();
        let mut offsets: Vec<usize> = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"3 0 obj\n\
              << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
                 /Contents 4 0 R\n\
                 /Resources << /XObject << /Im0 5 0 R >> >>\n\
              >>\nendobj\n\n",
        );

        let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
        offsets.push(pdf.len());
        let hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
        pdf.extend_from_slice(hdr.as_bytes());
        pdf.extend_from_slice(content);
        pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

        offsets.push(pdf.len());
        pdf.extend_from_slice(
            b"5 0 obj\n\
              << /Type /XObject /Subtype /Image /Width 4 /Height 0\n\
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 0 >>\n\
              stream\n\nendstream\nendobj\n\n",
        );

        let xref_offset = pdf.len();
        let n_obj = offsets.len() + 1;
        let mut xref = format!("xref\n0 {}\n", n_obj);
        xref.push_str("0000000000 65535 f \n");
        for off in &offsets {
            xref.push_str(&format!("{:010} 00000 n \n", off));
        }
        pdf.extend_from_slice(xref.as_bytes());
        let trailer = format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            n_obj, xref_offset
        );
        pdf.extend_from_slice(trailer.as_bytes());
        pdf
    }

    /// `IntSize::from_wh` rejects a zero dimension, so a degenerate image must
    /// take the same quiet-skip path as any other pixmap that cannot be built.
    #[test]
    fn zero_dimension_image_blit_is_skipped() {
        use crate::document::PdfDocument;

        let pdf = build_zero_height_image_pdf();
        let doc = PdfDocument::from_bytes(pdf).expect("parse degenerate-image PDF");

        let opts = RenderOptions {
            format: ImageFormat::RawRgba8,
            ..RenderOptions::with_dpi(72)
        };
        let mut renderer = PageRenderer::new(opts);
        let img = renderer.render_page(&doc, 0).expect("render page");

        assert_eq!(img.data.len(), (img.width * img.height * 4) as usize);
    }

    // ========================================================================
    // A validity failure and a budget are different questions
    // ========================================================================

    /// A `/TR` sampled function with `size` samples, all mid-grey.
    fn transfer_function(size: usize) -> Object {
        use std::collections::HashMap;
        let mut dict: HashMap<String, Object> = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(0));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
        );
        dict.insert(
            "Range".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
        );
        dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(size as i64)]));
        dict.insert("BitsPerSample".to_string(), Object::Integer(8));
        Object::Stream {
            dict: dict.clone(),
            data: bytes::Bytes::from(vec![128u8; size]),
        }
    }

    /// The `/TR` function `transfer_function(size)` parsed against a document
    /// that holds nothing else.
    fn parse_tr(size: usize) -> SMaskTransfer {
        let doc = pdf_doc_with_extra_object(None);
        parse_transfer_function(&doc, &transfer_function(size)).expect("a transfer function")
    }

    /// The validity half, and the specification states it: ISO 32000-1:2008
    /// Table 39 requires `/Size` to be "an array of m **positive** integers",
    /// so a zero-sample table is malformed and the transfer is the identity.
    #[test]
    fn test_zero_sample_transfer_function_is_the_identity() {
        assert!(matches!(parse_tr(0), SMaskTransfer::Identity));
    }

    /// A legal large `/Size` is accepted; no cap set here rejects it.
    #[test]
    fn test_legal_large_transfer_function_is_accepted() {
        let parsed = parse_tr(131_072);
        assert!(matches!(parsed, SMaskTransfer::Sampled { .. }), "{parsed:?}");
        assert!((parsed.eval(0.3) - 128.0 / 255.0).abs() < 1e-3);
    }

    /// The allocation is bounded by the data that exists: a `/Size` larger
    /// than the stream does not evaluate, and the transfer is the identity.
    #[test]
    fn test_transfer_function_larger_than_its_stream_is_the_identity() {
        let doc = pdf_doc_with_extra_object(None);
        let Object::Stream { mut dict, data } = transfer_function(16) else {
            unreachable!()
        };
        dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(1_000_000)]));
        let obj = Object::Stream { dict, data };
        assert!(matches!(parse_transfer_function(&doc, &obj), Some(SMaskTransfer::Identity)));
    }

    /// An ordinary size evaluates to its samples.
    #[test]
    fn test_ordinary_transfer_function_evaluates_its_samples() {
        let parsed = parse_tr(256);
        assert!((parsed.eval(0.0) - 128.0 / 255.0).abs() < 1e-3);
        assert!((parsed.eval(1.0) - 128.0 / 255.0).abs() < 1e-3);
    }

    /// §7.10: `/Encode` and a `/BitsPerSample` other than 8 are honoured.
    /// Two 16-bit samples, 0 and 65535, read in reverse through /Encode.
    #[test]
    fn test_transfer_function_honours_encode_and_16_bit_samples() {
        use std::collections::HashMap;
        let doc = pdf_doc_with_extra_object(None);
        let mut dict: HashMap<String, Object> = HashMap::new();
        dict.insert("FunctionType".to_string(), Object::Integer(0));
        dict.insert(
            "Domain".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
        );
        dict.insert(
            "Range".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
        );
        dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(2)]));
        dict.insert("BitsPerSample".to_string(), Object::Integer(16));
        dict.insert(
            "Encode".to_string(),
            Object::Array(vec![Object::Integer(1), Object::Integer(0)]),
        );
        let obj = Object::Stream {
            dict,
            data: bytes::Bytes::from(vec![0u8, 0, 0xFF, 0xFF]),
        };
        let tr = parse_transfer_function(&doc, &obj).unwrap();
        assert!((tr.eval(0.0) - 1.0).abs() < 1e-3, "{tr:?}");
        assert!(tr.eval(1.0).abs() < 1e-3, "{tr:?}");
    }

    /// A soft mask folded into an image's alpha is the per-pixel mean of the
    /// mask samples each image pixel covers, scaled into the alpha it had —
    /// written out here as the plainest loop that says so, and the function
    /// must match it byte for byte on a mask at the image's own grid, on a
    /// coarser mask, and on a finer one.
    ///
    /// The mask on the image's own grid is the case that costs: a 3498 x 2298
    /// figure with a same-sized `/SMask` is 8 M pixels, and three of them on
    /// one arXiv page took the fold from 0.76 s to 1.3 s when each pixel began
    /// paying two 64-bit divisions for a span that is always one sample wide.
    /// Whatever the fold does to earn that back, this is what it must equal.
    #[test]
    fn folding_a_mask_into_alpha_is_the_mean_of_the_samples_each_pixel_covers() {
        fn reference(rgba: &image::RgbaImage, mask: &image::GrayImage) -> image::RgbaImage {
            let (iw, ih) = (rgba.width(), rgba.height());
            let (mw, mh) = (mask.width(), mask.height());
            let mut out = rgba.clone();
            for y in 0..ih {
                let my0 = (y as u64 * mh as u64 / ih as u64) as u32;
                let my1 = (((y + 1) as u64 * mh as u64 / ih as u64) as u32).max(my0 + 1);
                for x in 0..iw {
                    let mx0 = (x as u64 * mw as u64 / iw as u64) as u32;
                    let mx1 = (((x + 1) as u64 * mw as u64 / iw as u64) as u32).max(mx0 + 1);
                    let (mut acc, mut n) = (0u32, 0u32);
                    for my in my0.min(mh - 1)..my1.min(mh) {
                        for mx in mx0.min(mw - 1)..mx1.min(mw) {
                            acc += u32::from(mask.get_pixel(mx, my)[0]);
                            n += 1;
                        }
                    }
                    let p = out.get_pixel_mut(x, y);
                    p[3] = ((p[3] as u32 * (acc / n)) / 255) as u8;
                }
            }
            out
        }
        // Deterministic pseudo-random samples: an LCG so the fixture needs no
        // dependency and every run sees the same bytes.
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u8
        };
        let (iw, ih) = (37u32, 23u32);
        let rgba =
            image::RgbaImage::from_fn(iw, ih, |_, _| image::Rgba([next(), next(), next(), next()]));
        for (mw, mh, name) in [
            (37u32, 23u32, "mask on the image's own grid"),
            (7, 5, "coarser mask"),
            (37, 5, "same width, coarser height"),
        ] {
            let mask = image::GrayImage::from_fn(mw, mh, |_, _| image::Luma([next()]));
            let expected = reference(&rgba, &mask);
            let mut got = rgba.clone();
            // No device target: the image is never upsampled here, so the fold
            // runs on the image's grid and the reference applies as written.
            assert!(fold_mask_into_alpha(&mut got, &mask, None), "{name}: the mask applies");
            assert_eq!(got.dimensions(), expected.dimensions(), "{name}");
            assert!(
                got.as_raw() == expected.as_raw(),
                "{name}: the fold must equal the per-pixel mean of the covered samples"
            );
        }
    }

    /// The Lab conversion a Lab fill is painted with and the one a Lab image
    /// sample is decoded with give one colour for the same L*a*b*, white point
    /// and black point (§8.6.5.4): within a step of 8-bit rounding.
    #[test]
    fn test_lab_fills_and_lab_images_convert_alike() {
        let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
        for (white, black) in [
            ([0.9505, 1.0, 1.089], [0.0, 0.0, 0.0]),
            ([0.9642, 1.0, 0.8249], [0.0, 0.0, 0.0]),
            ([0.9642, 1.0, 0.8249], [0.02, 0.02, 0.015]),
        ] {
            let dict = Object::Dictionary(std::collections::HashMap::from([
                ("WhitePoint".to_string(), reals(&white)),
                ("BlackPoint".to_string(), reals(&black)),
            ]));
            for lab in [
                [0.0f32, 0.0, 0.0],
                [50.0, 0.0, 0.0],
                [62.0, 20.0, -35.0],
                [90.0, -60.0, 70.0],
            ] {
                let (r, g, b) = project_lab_to_rgb(&dict, &lab).unwrap();
                let image = crate::extractors::images::lab_star_to_rgb(
                    f64::from(lab[0]),
                    f64::from(lab[1]),
                    f64::from(lab[2]),
                    white,
                    black.map(|v| v as f32),
                );
                for (fill, img) in [r, g, b].iter().zip(image) {
                    let fill = (fill * 255.0).round();
                    assert!(
                        (fill - f32::from(img)).abs() <= 1.0,
                        "{lab:?} white {white:?}: fill {fill}, image {img}"
                    );
                }
            }
        }
    }

    /// A transparency group's `/Group` naming a two-ink DeviceN over
    /// DeviceRGB whose tint transform is `function`.
    fn devicen_group_form(function: Object) -> std::collections::HashMap<String, Object> {
        let cs = Object::Array(vec![
            Object::Name("DeviceN".into()),
            Object::Array(vec![Object::Name("A".into()), Object::Name("B".into())]),
            Object::Name("DeviceRGB".into()),
            function,
        ]);
        let group = std::collections::HashMap::from([("CS".to_string(), cs)]);
        std::collections::HashMap::from([("Group".to_string(), Object::Dictionary(group))])
    }

    fn two_input_sampled(bits: i64, data: &[u8]) -> Object {
        let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
        Object::Stream {
            dict: std::collections::HashMap::from([
                ("FunctionType".to_string(), Object::Integer(0)),
                ("Domain".to_string(), reals(&[0.0, 1.0, 0.0, 1.0])),
                ("Range".to_string(), reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
                ("Size".to_string(), Object::Array(vec![Object::Integer(2), Object::Integer(2)])),
                ("BitsPerSample".to_string(), Object::Integer(bits)),
            ]),
            data: data.to_vec().into(),
        }
    }

    /// A soft mask's DeviceN backdrop runs its tint transform through the
    /// function evaluator every other colour uses: the backdrop is the
    /// colour the shared evaluator gives for the same tints.
    #[test]
    fn test_a_devicen_backdrop_agrees_with_the_shared_function_evaluator() {
        let doc = crate::rendering::resolution::test_support::fixture_doc();
        let function = two_input_sampled(8, &[0, 0, 0, 255, 0, 0, 0, 255, 0, 40, 80, 255]);
        let form = devicen_group_form(function.clone());
        for bc in [[0.0f32, 0.0], [0.25, 0.5], [1.0, 0.3], [0.6, 1.0]] {
            let want = crate::functions::pdf_function::eval_pdf_function(
                &function,
                &doc,
                &bc,
                &crate::functions::pdf_function::PreparedFunction::Nothing,
            )
            .expect("the shared evaluator evaluates it");
            let want = (
                (want[0] * 255.0).round() as u8,
                (want[1] * 255.0).round() as u8,
                (want[2] * 255.0).round() as u8,
            );
            assert_eq!(evaluate_devicen_bc_to_rgb(&form, &bc, &doc), Some(want), "at {bc:?}");
        }
    }

    /// Table 39 allows a sampled function samples of 16 bits as much as of
    /// 8; a DeviceN backdrop whose tint transform has them is evaluated, not
    /// dropped to black.
    #[test]
    fn test_a_devicen_backdrop_with_sixteen_bit_samples_is_evaluated() {
        let doc = crate::rendering::resolution::test_support::fixture_doc();
        // Corner (1,1) is white; the others black.
        let mut data = vec![0u8; 24];
        data[18..24].fill(0xFF);
        let form = devicen_group_form(two_input_sampled(16, &data));
        assert_eq!(evaluate_devicen_bc_to_rgb(&form, &[1.0, 1.0], &doc), Some((255, 255, 255)));
        assert_eq!(evaluate_devicen_bc_to_rgb(&form, &[0.5, 0.5], &doc), Some((64, 64, 64)));
    }
}

#[cfg(test)]
mod knockout_pass_tests {
    use super::*;

    fn solid(pixmap: &mut Pixmap, r: PixelRect, rgba: [u8; 4]) {
        let w = pixmap.width();
        let data = pixmap.data_mut();
        for y in r.y0..r.y1 {
            for x in r.x0..r.x1 {
                let i = ((y * w + x) * 4) as usize;
                data[i..i + 4].copy_from_slice(&rgba);
            }
        }
    }

    /// Two overlapping elements: each composites against the backdrop, the
    /// later wins where they overlap, and the first is set back to the
    /// backdrop before the second is painted.
    #[test]
    fn test_each_knockout_element_starts_from_the_backdrop() {
        let mut pixmap = Pixmap::new(10, 10).expect("pixmap");
        let mut pass = KnockoutPass::new(&pixmap, None);
        let first = PixelRect {
            x0: 0,
            y0: 0,
            x1: 6,
            y1: 6,
        };
        let second = PixelRect {
            x0: 4,
            y0: 4,
            x1: 10,
            y1: 10,
        };
        pass.begin_element(first, None, &mut pixmap, None);
        solid(&mut pixmap, first, [255, 0, 0, 255]);
        pass.take_element(&pixmap, None);
        pass.begin_element(second, None, &mut pixmap, None);
        assert_eq!(&pixmap.data()[0..4], &[0, 0, 0, 0], "the first element is set back");
        solid(&mut pixmap, second, [0, 0, 255, 255]);
        pass.finish(&mut pixmap, None);
        let at = |x: u32, y: u32| {
            let i = ((y * 10 + x) * 4) as usize;
            pixmap.data()[i..i + 4].to_vec()
        };
        assert_eq!(at(1, 1), vec![255, 0, 0, 255]);
        assert_eq!(at(5, 5), vec![0, 0, 255, 255], "the later element wins");
        assert_eq!(at(9, 9), vec![0, 0, 255, 255]);
        assert_eq!(at(9, 0), vec![0, 0, 0, 0], "untouched");
    }

    /// A later element replaces the earlier in proportion to its shape: a
    /// half-covered pixel keeps half of what the earlier element left.
    #[test]
    fn test_a_knockout_element_replaces_in_proportion_to_its_shape() {
        let mut pixmap = Pixmap::new(4, 1).expect("pixmap");
        let whole = PixelRect {
            x0: 0,
            y0: 0,
            x1: 4,
            y1: 1,
        };
        let mut pass = KnockoutPass::new(&pixmap, None);
        pass.begin_element(whole, None, &mut pixmap, None);
        solid(&mut pixmap, whole, [200, 0, 0, 255]);
        pass.take_element(&pixmap, None);
        // The second element paints blue over the backdrop: full shape at
        // pixel 0, half at pixel 1, none at pixel 2.
        pass.begin_element(whole, Some((whole, vec![255, 128, 0, 0])), &mut pixmap, None);
        let blue_full = [0u8, 0, 255, 255];
        let blue_half = [0u8, 0, 128, 128];
        pixmap.data_mut()[0..4].copy_from_slice(&blue_full);
        pixmap.data_mut()[4..8].copy_from_slice(&blue_half);
        pass.finish(&mut pixmap, None);
        let at = |x: usize| pixmap.data()[x * 4..x * 4 + 4].to_vec();
        assert_eq!(at(0), vec![0, 0, 255, 255], "whole shape replaces");
        assert_eq!(at(2), vec![200, 0, 0, 255], "no shape leaves the earlier");
        // Half shape: post + (1 - 128/255)(prev - backdrop) = blue_half + ~half red.
        let mixed = at(1);
        assert!((i32::from(mixed[0]) - 100).abs() <= 2, "{mixed:?}");
        assert!(mixed[0] > 0 && mixed[2] > 0, "{mixed:?}");
    }

    /// A path element's shape is its fill coverage through the clip, scaled
    /// by the alpha constant when `/AIS` makes it shape; text has none.
    #[test]
    fn test_a_path_elements_shape_is_its_coverage_scaled_by_ais() {
        let pixmap = Pixmap::new(8, 8).expect("pixmap");
        let mut path = PathBuilder::new();
        path.push_rect(tiny_skia::Rect::from_xywh(2.0, 2.0, 4.0, 4.0).expect("rect"));
        let mut gs = GraphicsState::new();
        gs.fill_alpha = 0.5;
        let whole = PixelRect {
            x0: 0,
            y0: 0,
            x1: 8,
            y1: 8,
        };
        let t = Transform::identity();
        let shape = |gs: &GraphicsState, op: &Operator, budget: u64| {
            knockout_element_coverage(op, &path, gs, t, None, &pixmap, whole, budget, false)
        };
        let plain = shape(&gs, &Operator::Fill, u64::MAX).expect("shape").1;
        assert_eq!(plain[3 * 8 + 3], 255, "opacity is not shape");
        assert_eq!(plain[0], 0);
        gs.alpha_is_shape = true;
        let ais = shape(&gs, &Operator::Fill, u64::MAX).expect("shape").1;
        assert!((i32::from(ais[3 * 8 + 3]) - 128).abs() <= 1, "AIS: alpha is shape");
        assert!(shape(&gs, &Operator::Fill, 10).is_none(), "over the budget");
        assert!(shape(
            &gs,
            &Operator::PaintShading {
                name: String::new()
            },
            u64::MAX
        )
        .is_none());
    }

    /// A filled path's region is its device box and a pixel of coverage; a
    /// stroke widens it by the line width; text takes the whole raster.
    #[test]
    fn test_a_knockout_element_region_is_the_device_box_of_its_path() {
        let pixmap = Pixmap::new(100, 100).expect("pixmap");
        let mut path = PathBuilder::new();
        path.push_rect(tiny_skia::Rect::from_xywh(10.0, 20.0, 30.0, 10.0).expect("rect"));
        let mut gs = GraphicsState::new();
        gs.line_width = 4.0;
        gs.miter_limit = 1.0;
        let t = Transform::identity();
        let fill = knockout_element_region(&Operator::Fill, &path, &gs, t, &pixmap);
        assert_eq!(
            fill,
            PixelRect {
                x0: 8,
                y0: 18,
                x1: 42,
                y1: 32
            }
        );
        let stroke = knockout_element_region(&Operator::Stroke, &path, &gs, t, &pixmap);
        assert_eq!(
            stroke,
            PixelRect {
                x0: 4,
                y0: 14,
                x1: 46,
                y1: 36
            }
        );
        let text = knockout_element_region(
            &Operator::Tj {
                text: b"a".to_vec(),
            },
            &path,
            &gs,
            t,
            &pixmap,
        );
        assert_eq!(
            text,
            PixelRect {
                x0: 0,
                y0: 0,
                x1: 100,
                y1: 100
            }
        );
    }

    #[test]
    fn test_clip_mask_depth_scales_with_page_size_and_never_drops_below_the_floor() {
        // A small page keeps far more levels than a large one, and no page
        // keeps fewer than the nesting a reader must accommodate.
        assert!(max_clip_mask_depth(100, 100) > 1000);
        assert!(max_clip_mask_depth(1275, 1650) >= 40);
        assert!(max_clip_mask_depth(1275, 1650) < max_clip_mask_depth(612, 792));
        assert_eq!(max_clip_mask_depth(60_000, 60_000), MIN_CLIP_MASK_DEPTH);
    }
}

#[cfg(test)]
mod axial_slab_tests {
    use super::*;

    fn covered(mask: &tiny_skia::Mask, x: u32, y: u32) -> bool {
        mask.data()[(y * mask.width() + x) as usize] > 127
    }

    /// The `/Extend` slab of an axial shading is bounded by lines
    /// perpendicular to the axis in shading space; a matrix that scales the
    /// axes unevenly turns them into slanted lines on the page.
    #[test]
    fn test_axial_extend_slab_is_perpendicular_in_shading_space() {
        let pixmap = Pixmap::new(200, 100).unwrap();
        // The unit square drawn 200 x 100; pixel (x, y) is shading (x/200, y/100).
        let transform = Transform::from_row(200.0, 0.0, 0.0, 100.0, 0.0, 0.0);
        let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
        let p1 = tiny_skia::Point { x: 0.5, y: 0.5 };
        // Start extended, end not. Here t' = sx + sy, so t' <= 1 is inside.
        let AxialSlab::Clip(mask) =
            build_axial_extend_clip(&pixmap, transform, p0, p1, true, false, None)
        else {
            panic!("the slab must be built");
        };
        // (0.45, 0.45): t' = 0.9.
        assert!(covered(&mask, 90, 45));
        // (0.55, 0.55): t' = 1.1.
        assert!(!covered(&mask, 110, 55));
        // (0.9, 0.01): t' = 0.91, inside; its device-space projection onto the
        // mapped axis is 1.44, which is what the old slab cut at.
        assert!(covered(&mask, 180, 1));
        // (0.2, 0.95): t' = 1.15.
        assert!(!covered(&mask, 40, 95));
    }

    #[test]
    fn test_axial_extend_slab_without_an_inverse_matrix_is_not_built() {
        let pixmap = Pixmap::new(10, 10).unwrap();
        let singular = Transform::from_row(1.0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
        let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
        assert!(matches!(
            build_axial_extend_clip(&pixmap, singular, p0, p1, true, false, None),
            AxialSlab::Unbuildable
        ));
    }

    #[test]
    fn test_axial_extend_slab_with_a_near_singular_matrix_is_unbuildable() {
        let pixmap = Pixmap::new(10, 10).unwrap();
        let tiny = Transform::from_row(1.0e-30, 0.0, 0.0, 1.0e-30, 0.0, 0.0);
        let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
        let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
        assert!(matches!(
            build_axial_extend_clip(&pixmap, tiny, p0, p1, false, false, None),
            AxialSlab::Unbuildable
        ));
    }

    #[test]
    fn test_axial_extend_slab_with_non_finite_coordinates_is_unbuildable() {
        let pixmap = Pixmap::new(10, 10).unwrap();
        let p0 = tiny_skia::Point {
            x: f32::NAN,
            y: 0.0,
        };
        let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
        assert!(matches!(
            build_axial_extend_clip(&pixmap, Transform::identity(), p0, p1, true, false, None),
            AxialSlab::Unbuildable
        ));
    }

    #[test]
    fn test_axial_extend_slab_is_not_needed_when_both_ends_extend() {
        let pixmap = Pixmap::new(10, 10).unwrap();
        let tiny = Transform::from_row(1.0e-30, 0.0, 0.0, 1.0e-30, 0.0, 0.0);
        let p0 = tiny_skia::Point { x: 0.0, y: 0.0 };
        let p1 = tiny_skia::Point { x: 1.0, y: 1.0 };
        assert!(matches!(
            build_axial_extend_clip(&pixmap, tiny, p0, p1, true, true, None),
            AxialSlab::NotNeeded
        ));
    }
}
