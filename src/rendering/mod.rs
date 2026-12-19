//! Page rendering module for converting PDF pages to images.
//!
//! This module provides functionality to render PDF pages to raster images
//! using the pure-Rust `tiny-skia` library.
//!
//! ## Features
//!
//! - Render pages to PNG/JPEG images
//! - Configurable DPI and image quality
//! - Support for text, paths, and images
//! - Transparency and blend modes
//!
//! ## Example
//!
//! ```ignore
//! use pdf_oxide::api::Pdf;
//! use pdf_oxide::rendering::{RenderOptions, ImageFormat};
//!
//! let mut pdf = Pdf::open("document.pdf")?;
//! let image = pdf.render_page(0, &RenderOptions::default())?;
//! image.save("page1.png")?;
//! ```
//!
//! ## Architecture
//!
//! The rendering pipeline:
//!
//! 1. Parse page content stream into operators
//! 2. Execute operators against graphics state machine
//! 3. Rasterize paths, text, and images to tiny-skia pixmap
//! 4. Convert to output format (PNG/JPEG)

pub(crate) mod annotation_appearance;
pub(crate) mod blend_nonsep;
pub(crate) mod ext_gstate;
mod ink_limit;
pub(crate) mod mesh_shading;
pub(crate) mod page_renderer;
mod path_rasterizer;
pub(crate) mod resolution;
pub(crate) mod separation_renderer;
/// CMYK + spot-ink compositing sidecar used by the page renderer to
/// hold the §11.4 transparency-composite state during a page render.
///
/// Public so integration tests can drive the §11.7.4.2 dispatch
/// classifier ([`crate::rendering::sidecar::BlendModeClass`]) directly
/// without going through a rendered pixmap. Internal storage types
/// (`CmykSidecar`) remain `pub(crate)`.
pub mod sidecar;
mod text_rasterizer;

pub use ink_limit::{
    limit_total_area_coverage, render_separations_within_tac, tac_report, total_area_coverage,
    TacMap, TacReport,
};
pub use page_renderer::{
    ImageFormat, PageRenderer, RenderIntent, RenderOptions, RenderedImage,
    DEFAULT_MAX_OUTPUT_PIXELS,
};
pub use separation_renderer::{render_separation, render_separations, SeparationPlate};

use crate::content::GraphicsState;
use crate::error::Result;
use tiny_skia::{Color, Paint};

/// Create a Paint configured for fill operations from graphics state.
pub(crate) fn create_fill_paint(gs: &GraphicsState, blend_mode: &str) -> Paint<'static> {
    let (r, g, b) = gs.fill_color_rgb;
    let mut paint = Paint::default();

    // Note: render_mode == 3 (invisible text) is handled in the text rendering path,
    // not here, since this paint is also used for non-text fills (paths, shapes).
    paint.set_color(
        Color::from_rgba(r, g, b, ext_gstate::clamp_opacity(gs.fill_alpha)).unwrap_or(Color::BLACK),
    );

    paint.anti_alias = true;

    if blend_mode != "Normal" {
        paint.blend_mode = pdf_blend_mode_to_skia(blend_mode);
    }

    paint
}

/// Create a Paint configured for stroke operations from graphics state.
pub(crate) fn create_stroke_paint(gs: &GraphicsState, blend_mode: &str) -> Paint<'static> {
    let (r, g, b) = gs.stroke_color_rgb;
    let mut paint = Paint::default();
    paint.set_color(
        Color::from_rgba(r, g, b, ext_gstate::clamp_opacity(gs.stroke_alpha))
            .unwrap_or(Color::BLACK),
    );
    paint.anti_alias = true;

    if blend_mode != "Normal" {
        paint.blend_mode = pdf_blend_mode_to_skia(blend_mode);
    }

    paint
}

/// Convert PDF blend mode to tiny-skia.
pub(crate) fn pdf_blend_mode_to_skia(mode: &str) -> tiny_skia::BlendMode {
    match mode {
        "Normal" => tiny_skia::BlendMode::SourceOver,
        "Multiply" => tiny_skia::BlendMode::Multiply,
        "Screen" => tiny_skia::BlendMode::Screen,
        "Overlay" => tiny_skia::BlendMode::Overlay,
        "Darken" => tiny_skia::BlendMode::Darken,
        "Lighten" => tiny_skia::BlendMode::Lighten,
        "ColorDodge" => tiny_skia::BlendMode::ColorDodge,
        "ColorBurn" => tiny_skia::BlendMode::ColorBurn,
        "HardLight" => tiny_skia::BlendMode::HardLight,
        "SoftLight" => tiny_skia::BlendMode::SoftLight,
        "Difference" => tiny_skia::BlendMode::Difference,
        "Exclusion" => tiny_skia::BlendMode::Exclusion,
        _ => tiny_skia::BlendMode::SourceOver,
    }
}

/// Largest device-space coordinate a path may reach and still be handed to
/// tiny_skia. 2^24 is where f32 stops representing adjacent integers, but it
/// is not the operative bound: tiny_skia clips edges against the pixmap
/// (`edge_clipper.rs`, engaged whenever a path is not contained in the clip)
/// and keeps rasterizing well past that. The bound that matters is where the
/// rasterizer actually gives up — beyond it the antialiased run accounting
/// desynchronizes and panics (`alpha_runs.rs` `unwrap` on a run past the
/// accumulated buffer).
///
/// Measured against tiny_skia 0.12 at 72 dpi: fills and cubics alike still
/// rasterize correctly at 5e8 device units and produce nothing at 7e8, so
/// the bound is the last value confirmed to work. Only 5e8..7e8 is
/// unmeasured, and a draw landing in it is dropped although the rasterizer
/// would have coped. The decade below was measured too, because a real
/// document turned out to live there: a page in the corpus fills to 1.3e8
/// device units, which an earlier 1e8 bound discarded.
const MAX_DEVICE_COORD: f64 = 5.0e8;

/// The rectangle a page is rendered to: its `/CropBox` clipped to the
/// `/MediaBox`, or the media box when no crop box is given.
///
/// ISO 32000-1:2008 Table 30 on `/CropBox`: "A rectangle ... that shall define
/// the visible region of default user space. When the page is displayed or
/// printed, its contents **shall be clipped (cropped) to this rectangle** ...
/// Default value: the value of MediaBox."
///
/// The crop box was parsed onto `PageInfo` and then never consulted by either
/// renderer, so a cropped scan rendered at full media size showing the margins
/// the file asked to have cropped away. §14.11.2 also has the crop box taken as
/// its intersection with the media box, so a crop box larger than the medium
/// does not enlarge the page.
pub(crate) fn page_render_box(
    media_box: &crate::geometry::Rect,
    crop_box: Option<&crate::geometry::Rect>,
) -> crate::geometry::Rect {
    let Some(crop) = crop_box else {
        return *media_box;
    };
    let x0 = crop.x.max(media_box.x);
    let y0 = crop.y.max(media_box.y);
    let x1 = (crop.x + crop.width).min(media_box.x + media_box.width);
    let y1 = (crop.y + crop.height).min(media_box.y + media_box.height);
    // A crop box that does not overlap the medium describes nothing to show;
    // fall back to the media box rather than rendering an empty page.
    if x1 <= x0 || y1 <= y0 {
        return *media_box;
    }
    crate::geometry::Rect::from_points(x0, y0, x1, y1)
}

/// The page extent in points after the `/Rotate` turn, as `(width, height)`.
///
/// ISO 32000-1:2008 §7.7.3.3 Table 30: `/Rotate` is clockwise and a multiple
/// of 90, so a quarter turn swaps the axes.
pub(crate) fn rotated_page_extent(media_box: &crate::geometry::Rect, rotation: i32) -> (f32, f32) {
    if rotation.rem_euclid(360) == 90 || rotation.rem_euclid(360) == 270 {
        (media_box.height, media_box.width)
    } else {
        (media_box.width, media_box.height)
    }
}

/// The page's base transform: PDF user space to device pixels, including the
/// `/Rotate` turn and the y-up to y-down flip.
///
/// **Every case here has a negative determinant.** The flip from PDF's y-up
/// user space to the raster's y-down rows contributes one reflection, and a
/// quarter turn contributes none — so a matrix with a *positive* determinant
/// is a mirror image, not a rotation. That is a cheap invariant to check and
/// it is the one that failed: the composite renderer's 270° case was
/// corrected to `from_row(0, -s, -s, 0, …)` (determinant −s²) and the
/// separation renderer's copy was left as `from_row(0, s, -s, 0, …)`
/// (determinant +s²), so every ink plate of a `/Rotate 270` page came out
/// mirrored while the composite of the same page did not. Two renderers of
/// one page disagreed, which is why this lives in one place now.
///
/// `rotation` may be negative — `/Rotate -90` is legal and means 270 — so it
/// is normalised here rather than at each call site.
pub(crate) fn page_base_transform(
    media_box: &crate::geometry::Rect,
    rotation: i32,
    scale: f32,
) -> tiny_skia::Transform {
    use tiny_skia::Transform;
    let origin = Transform::from_translate(-media_box.x, -media_box.y);
    let (_, page_h) = rotated_page_extent(media_box, rotation);
    match rotation.rem_euclid(360) {
        // 90° CW: PDF (x, y) -> device (y·s, x·s).
        90 => origin.post_concat(Transform::from_row(0.0, scale, scale, 0.0, 0.0, 0.0)),
        180 => origin
            .post_scale(-scale, scale)
            .post_translate(media_box.width * scale, 0.0),
        // 270° CW: PDF (x, y) -> device ((H − y)·s, (W − x)·s).
        270 => origin.post_concat(Transform::from_row(
            0.0,
            -scale,
            -scale,
            0.0,
            media_box.height * scale,
            media_box.width * scale,
        )),
        _ => origin
            .post_scale(scale, -scale)
            .post_translate(0.0, page_h * scale),
    }
}

/// How far a stroke's outline may reach from its centerline, in device
/// units, before the width is narrowed. Measured separately from
/// [`MAX_DEVICE_COORD`] because it is a separate failure: a 10x10 rect
/// strokes correctly at width 1e9 (outline reach 5e9) and aborts the process
/// at 1e10 (5e10), even though the centerline is only ten units across. 5e8
/// keeps every width measured to rasterize, and its interior 5e8..5e10 is
/// likewise unmeasured.
const MAX_DEVICE_STROKE_REACH: f64 = 5.0e8;

/// Device-space bounds of `path` as `[min_x, min_y, max_x, max_y]`. `None`
/// when a corner is not finite — geometry we cannot place on the pixmap at
/// all.
fn device_bounds(path: &tiny_skia::Path, transform: tiny_skia::Transform) -> Option<[f64; 4]> {
    let (sx, kx, ky, sy, tx, ty) = (
        f64::from(transform.sx),
        f64::from(transform.kx),
        f64::from(transform.ky),
        f64::from(transform.sy),
        f64::from(transform.tx),
        f64::from(transform.ty),
    );
    let b = path.bounds();
    let (left, top) = (f64::from(b.left()), f64::from(b.top()));
    let (right, bottom) = (f64::from(b.right()), f64::from(b.bottom()));
    let mut out = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for (x, y) in [(left, top), (right, top), (left, bottom), (right, bottom)] {
        let dx = sx * x + kx * y + tx;
        let dy = ky * x + sy * y + ty;
        if !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        out[0] = out[0].min(dx);
        out[1] = out[1].min(dy);
        out[2] = out[2].max(dx);
        out[3] = out[3].max(dy);
    }
    Some(out)
}

/// Whether a path's device-space bounds are representable enough to
/// rasterize. Used at the clip sites, which have no pixmap to cull against.
pub(crate) fn device_bounds_rasterizable(
    path: &tiny_skia::Path,
    transform: tiny_skia::Transform,
) -> bool {
    device_bounds(path, transform).is_some_and(|b| b.iter().all(|c| c.abs() <= MAX_DEVICE_COORD))
}

/// Whether a path's device bounds lie wholly outside a `width` x `height`
/// pixmap — i.e. the region it describes contains none of the page.
///
/// Used to tell two very different unrasterizable clips apart. A clip with
/// enormous coordinates that still *encloses* the page restricts nothing that
/// is visible, so discarding it is harmless. A clip placed far off-page
/// excludes everything, and discarding it paints the entire page that the file
/// asked to be hidden — ISO 32000-1:2008 §8.5.4 says content outside the
/// clipping path shall not be painted, and a blank page is the correct output
/// there. Annex C.1 licenses *having* an arithmetic limit; it does not license
/// resolving past one in the direction that paints more.
///
/// `None` bounds (a non-finite corner) are not "outside" — nothing can be
/// concluded about them, so they are left to the caller's fallback.
pub(crate) fn device_bounds_miss_pixmap(
    path: &tiny_skia::Path,
    transform: tiny_skia::Transform,
    width: u32,
    height: u32,
) -> bool {
    device_bounds_miss_pixmap_by(path, transform, 0.0, width, height)
}

/// [`device_bounds_miss_pixmap`] for a paint whose ink reaches `reach` device
/// pixels past the path itself: a stroke's outline, or nothing for a fill.
/// A non-finite `reach` rejects nothing.
pub(crate) fn device_bounds_miss_pixmap_by(
    path: &tiny_skia::Path,
    transform: tiny_skia::Transform,
    reach: f64,
    width: u32,
    height: u32,
) -> bool {
    device_bounds(path, transform).is_some_and(|[min_x, min_y, max_x, max_y]| {
        max_x + reach < 0.0
            || max_y + reach < 0.0
            || min_x - reach > f64::from(width)
            || min_y - reach > f64::from(height)
    })
}

/// An upper bound, in device pixels, on how far a stroke's ink can reach past
/// its path under `transform`.
///
/// In path space the outline reaches at most `width / 2 * miter_limit`
/// (§8.4.3.5: a miter join extends to that length before it is bevelled; a
/// square or round cap reaches `width / 2`, which the limit's floor of 1
/// covers). The transform can stretch a path-space distance by at most its
/// spectral norm, which its Frobenius norm bounds from above, so the product
/// is never less than the true reach. The floor of one pixel covers a
/// sub-pixel width being drawn as a hairline (`stroke_width_at_least_a_
/// hairline`). This is deliberately not `clamp_stroke_reach`'s figure: that
/// one narrows a stroke to what the rasteriser can carry, this one asks
/// whether any of it can land on the pixmap, and over-estimating here only
/// keeps a stroke.
pub(crate) fn stroke_device_reach_bound(
    line_width: f32,
    miter_limit: f32,
    transform: tiny_skia::Transform,
) -> f64 {
    let path_reach = f64::from(line_width.abs()) / 2.0 * f64::from(miter_limit.max(1.0));
    (path_reach * stretch_bound(transform)).max(1.0)
}

/// The most `transform` stretches any direction: its spectral norm, the
/// largest singular value of its linear part. Under a scale and turn it is
/// the scale; under `1e11 0 0 1e-13` it is 1e11, where the mean scale (the
/// square root of the determinant) is 0.1.
pub(crate) fn largest_stretch(transform: tiny_skia::Transform) -> f64 {
    // The largest singular value of the linear part [[a, b], [c, d]], in the
    // form that keeps its precision when the two singular values are close
    // (a scale and turn): half the sum of the norms of (a + d, c - b) and
    // (a - d, c + b).
    let [a, b, c, d] = [transform.sx, transform.kx, transform.ky, transform.sy].map(f64::from);
    ((a + d).hypot(c - b) + (a - d).hypot(c + b)) / 2.0
}

/// An upper bound on how far `transform` stretches any direction: its
/// Frobenius norm, which bounds [`largest_stretch`] from above and costs no
/// square root of a difference. A stroke's outline reaches out across its
/// path in every direction, so its device reach is bounded by this, not by
/// the transform's mean scale.
pub(crate) fn stretch_bound(transform: tiny_skia::Transform) -> f64 {
    let [sx, kx, ky, sy] = [transform.sx, transform.kx, transform.ky, transform.sy].map(f64::from);
    (sx * sx + kx * kx + ky * ky + sy * sy).sqrt()
}

/// Whether a draw is worth handing to tiny_skia for a `width` x `height`
/// pixmap. Two independent questions that must not be conflated:
///
/// * Can the ink reach the pixmap? `device_reach` is how far the paint
///   spreads past the path itself (nothing for a fill, the outline reach for
///   a stroke). If it still misses, the draw paints nothing and dropping it
///   is free. This is the only test the untrimmed bounds are entitled to
///   fail — a box that runs off the page says nothing about whether the
///   shape covers the page, and `0 0 1e8 1e8 re f` on a 100 x 100 page
///   covers it completely.
/// * Is the path itself inside [`MAX_DEVICE_COORD`]? Past that there is
///   nothing the rasterizer can do with it. `device_reach` is deliberately
///   NOT folded in here: it is bounded separately by
///   [`MAX_DEVICE_STROKE_REACH`], and adding it would let a large CTM
///   multiply a two-unit line width into a rejection of the whole draw.
fn rasterizable_on(
    path: &tiny_skia::Path,
    transform: tiny_skia::Transform,
    device_reach: f64,
    width: u32,
    height: u32,
) -> bool {
    let Some([x0, y0, x1, y1]) = device_bounds(path, transform) else {
        return false;
    };
    if x1 + device_reach < 0.0
        || y1 + device_reach < 0.0
        || x0 - device_reach > f64::from(width)
        || y0 - device_reach > f64::from(height)
    {
        return false;
    }
    x0.abs().max(x1.abs()) <= MAX_DEVICE_COORD && y0.abs().max(y1.abs()) <= MAX_DEVICE_COORD
}

/// Uniform scale factor `transform` applies, for converting a path-space
/// line width into device units.
pub(crate) fn device_scale(transform: tiny_skia::Transform) -> f64 {
    let det = f64::from(transform.sx) * f64::from(transform.sy)
        - f64::from(transform.kx) * f64::from(transform.ky);
    det.abs().sqrt()
}

/// The most `transform` stretches any direction: an upper bound on how far
/// a point a unit from another can land from it in device space.
pub(crate) fn device_stretch(t: tiny_skia::Transform) -> f32 {
    (t.sx.abs() + t.kx.abs()).max(t.ky.abs() + t.sy.abs())
}

/// The device box of `bounds` (in path space) under `transform`, widened by
/// `margin` device pixels: `(x0, y0, x1, y1)`, or `None` when it is not
/// finite. Used where a paint's reach must be over-estimated, never under.
pub(crate) fn device_box(
    bounds: tiny_skia::Rect,
    transform: tiny_skia::Transform,
    margin: f32,
) -> Option<(f32, f32, f32, f32)> {
    let t = transform;
    let (mut x0, mut y0, mut x1, mut y1) =
        (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (x, y) in [
        (bounds.left(), bounds.top()),
        (bounds.right(), bounds.top()),
        (bounds.left(), bounds.bottom()),
        (bounds.right(), bounds.bottom()),
    ] {
        let (dx, dy) = (t.sx * x + t.kx * y + t.tx, t.ky * x + t.sy * y + t.ty);
        x0 = x0.min(dx);
        y0 = y0.min(dy);
        x1 = x1.max(dx);
        y1 = y1.max(dy);
    }
    let b = (x0 - margin, y0 - margin, x1 + margin, y1 + margin);
    (b.0.is_finite() && b.1.is_finite() && b.2.is_finite() && b.3.is_finite()).then_some(b)
}

/// How far a stroke's outline reaches from its centerline, in path-space
/// units. tiny_skia strokes in path space before applying the transform and
/// expands the outline by up to `width/2 · miter_limit` at miter joins.
fn stroke_reach(stroke: &tiny_skia::Stroke) -> f64 {
    f64::from(stroke.width.abs()) / 2.0 * f64::from(stroke.miter_limit.max(1.0))
}

/// Narrows a stroke whose outline would reach past
/// [`MAX_DEVICE_STROKE_REACH`], returning `None` when it already fits. A
/// line that wide covers everything the pixmap can show anyway, so the width
/// is capped rather than the stroke dropped: the only pixels this changes
/// are further from the centerline than any pixmap reaches. The reach is
/// bounded by the transform's largest stretch, so a crafted transform that
/// squeezes one axis a billion times harder than the other cannot carry an
/// outline past the bound; under such a transform the narrowing also thins
/// the stroke along the squeezed axis.
fn clamp_stroke_reach(
    stroke: &tiny_skia::Stroke,
    transform: tiny_skia::Transform,
) -> Option<tiny_skia::Stroke> {
    let reach = stroke_reach(stroke) * stretch_bound(transform);
    if !reach.is_finite() || reach <= MAX_DEVICE_STROKE_REACH {
        return None;
    }
    let mut clamped = stroke.clone();
    clamped.width = (f64::from(stroke.width.abs()) * MAX_DEVICE_STROKE_REACH / reach) as f32;
    Some(clamped)
}

/// The width to stroke with, given a `/w` of `user_width` painted under
/// `transform`: `user_width` itself, or `0.0` when that would come out thinner
/// than one device pixel.
///
/// ISO 32000-1:2008 §8.4.3.2 (`docs/spec/pdf.md:8928`): *"A line width of 0
/// shall denote the thinnest line that can be rendered at device resolution."*
/// tiny_skia spells that width `0.0`, and honours it — so the clause was
/// already implemented, and implementing it produced a **non-monotonicity**.
/// Measured on an A0 page of 1 pt lines:
///
/// | `/w` | darkest value |
/// |---|---|
/// | `0 w` | 127 |
/// | `0.1 w` | **243** |
/// | `0.5 w` | 191 |
/// | `1 w` | 127 |
///
/// An author asking for a thin *positive* width got less ink than one asking
/// for zero, which the standard defines as the thinnest renderable. Below one
/// device pixel tiny_skia falls back to a coverage-modulated hairline — a
/// 0.3 px stroke is drawn as a hairline at 30% opacity, which is honest
/// antialiasing and loses the drawing exactly when the reader zooms out. At
/// scale 1.0 a default-width line straddling a pixel boundary rendered
/// mid-grey; PDFium renders the same content near-black.
///
/// **This is on by default**, `RenderOptions::thin_lines_at_least_one_pixel`.
/// ISO 32000-1 §10.6.4 paints every pixel a shape touches, "no matter how
/// small the intersection is", for fills and for strokes of nonzero width, so
/// that no shape disappears through its placement on the pixel grid; a
/// sub-pixel stroke drawn as the thinnest line the device makes is that rule
/// with antialiasing. With the option unset a stroke is drawn at its width,
/// lighter. At and above one device pixel in the stroke's widest direction
/// the returned width is `user_width` unchanged, so no stroke already a pixel
/// wide moves. The limit: under a transform that squeezes one axis far more
/// than the other, a stroke thin along the squeezed axis but a pixel or more
/// along the other is drawn at its width, lighter where it runs thin. Drawing
/// such a stroke at its width and also as a hairline would keep it visible
/// there; that is not done.
fn stroke_width_at_least_a_hairline(user_width: f32, transform: tiny_skia::Transform) -> f32 {
    // A stroke is under a pixel only if it is under a pixel across every
    // direction it can run: its widest device extent is the width times the
    // transform's largest stretch. Under a scale and turn that is the scale;
    // under `10 0 0 .01` a vertical line one unit wide is ten pixels across,
    // though the mean scale (the root of the determinant) is a third.
    let device = f64::from(user_width.abs()) * largest_stretch(transform);
    if device.is_finite() && device < 1.0 {
        0.0
    } else {
        user_width
    }
}

/// Choke point for handing a fill to tiny_skia: skips the draw when it
/// misses the pixmap or its device-space bounds are beyond what the
/// rasterizer can carry. All content-derived fills must route through here
/// (or the mask/stroke siblings) rather than calling tiny_skia directly.
/// True when `path` encloses no area, and therefore marks no pixel under
/// either winding rule — so filling it is provably wasted work.
///
/// ISO 32000-1:2008 §8.5.3.3.2 defines the nonzero rule by the crossings of
/// "a ray drawn in any direction from [a] point to infinity" and §8.5.3.3.3
/// the even-odd rule the same way; a zero-area path gives every point a count
/// of zero. An affine map scales area by `|det|`, so this holds under any
/// transform and the test needs no transform to make it.
///
/// **The comparison is with zero exactly, and that is not an oversight.**
/// tiny-skia's own `SCALAR_NEARLY_ZERO` is 1/4096, and applying it here would
/// look like the same optimisation while being a different one: a path 1/4096
/// pt wide under a 4096x CTM is a whole device pixel of ink. The user-space
/// extent bounds the painted extent only once the transform is applied, and
/// the drawings this exists for are exactly the ones with large CTM scales.
/// `tests/test_zero_area_fill_is_skipped_but_a_thin_one_is_not.rs` fails if
/// a tolerance is ever introduced.
///
/// Bounds are control-point bounds, which for a curve can overstate the ink
/// but never understate it, so a zero-extent bound really does mean zero ink.
fn encloses_no_area(path: &tiny_skia::Path) -> bool {
    let b = path.bounds();
    b.width() == 0.0 || b.height() == 0.0
}

/// Counts fills [`encloses_no_area`] routes to the hairline path instead of
/// the rasteriser's fill.
#[cfg(test)]
pub(crate) static DEGENERATE_FILLS_SKIPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) fn guarded_fill_path(
    pixmap: &mut tiny_skia::Pixmap,
    path: &tiny_skia::Path,
    paint: &Paint<'_>,
    fill_rule: tiny_skia::FillRule,
    transform: tiny_skia::Transform,
    clip_mask: Option<&tiny_skia::Mask>,
) {
    // A path enclosing no area has no interior for the rasteriser to fill,
    // but §10.6.4 paints "any pixel whose square region intersects the shape,
    // no matter how small the intersection", and §8.5.3.1 has `f` paint the
    // device pixel under a degenerate subpath. So it is drawn as the
    // thinnest line along the pixels it crosses (a hairline), as poppler
    // paints it, rather than walked by a fill that would mark nothing.
    if encloses_no_area(path) {
        #[cfg(test)]
        DEGENERATE_FILLS_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if !rasterizable_on(path, transform, 1.0, pixmap.width(), pixmap.height()) {
            return;
        }
        let b = path.bounds();
        if b.width() == 0.0 && b.height() == 0.0 {
            // A single point: the one device pixel under it.
            let mut p = tiny_skia::Point::from_xy(b.left(), b.top());
            transform.map_points(std::slice::from_mut(&mut p));
            if let Some(px) = tiny_skia::Rect::from_xywh(p.x.floor(), p.y.floor(), 1.0, 1.0) {
                pixmap.fill_rect(px, paint, tiny_skia::Transform::identity(), clip_mask);
            }
            return;
        }
        let hairline = tiny_skia::Stroke {
            width: 0.0,
            ..tiny_skia::Stroke::default()
        };
        pixmap.stroke_path(path, paint, &hairline, transform, clip_mask);
        return;
    }
    if !rasterizable_on(path, transform, 0.0, pixmap.width(), pixmap.height()) {
        log::debug!("skipping unrasterizable draw: {:?}", path.bounds());
        return;
    }
    pixmap.fill_path(path, paint, fill_rule, transform, clip_mask);
}

/// Stroke sibling of [`guarded_fill_path`]. A line width whose outline runs
/// past the rasterizer's reach is narrowed to one it can carry rather than
/// costing the whole stroke.
pub(crate) fn guarded_stroke_path(
    pixmap: &mut tiny_skia::Pixmap,
    path: &tiny_skia::Path,
    paint: &Paint<'_>,
    stroke: &tiny_skia::Stroke,
    transform: tiny_skia::Transform,
    clip_mask: Option<&tiny_skia::Mask>,
    thin_line_floor: bool,
) {
    let clamped = clamp_stroke_reach(stroke, transform);
    let stroke = clamped.as_ref().unwrap_or(stroke);

    // With `thin_line_floor` (RenderOptions::thin_lines_at_least_one_pixel,
    // the default), a sub-pixel width is drawn as the thinnest renderable
    // line, at full strength: §10.6.4 paints every pixel a stroke of nonzero
    // width touches. Without it a positive width is drawn at its width, its
    // antialiasing making a thin line lighter.
    let hairline = thin_line_floor
        .then(|| {
            let w = stroke_width_at_least_a_hairline(stroke.width, transform);
            (w != stroke.width).then(|| {
                let mut s = stroke.clone();
                s.width = w;
                s
            })
        })
        .flatten();
    let stroke = hairline.as_ref().unwrap_or(stroke);

    let reach = stroke_reach(stroke) * stretch_bound(transform);
    if !rasterizable_on(path, transform, reach, pixmap.width(), pixmap.height()) {
        log::debug!("skipping unrasterizable stroke: {:?}", path.bounds());
        return;
    }
    pixmap.stroke_path(path, paint, stroke, transform, clip_mask);
}

/// Mask sibling of [`guarded_fill_path`]. A skipped path leaves the mask
/// untouched, which for coverage masks means zero coverage — consistent
/// with the paint itself being skipped.
pub(crate) fn guarded_mask_fill_path(
    mask: &mut tiny_skia::Mask,
    path: &tiny_skia::Path,
    fill_rule: tiny_skia::FillRule,
    anti_alias: bool,
    transform: tiny_skia::Transform,
) {
    if !rasterizable_on(path, transform, 0.0, mask.width(), mask.height()) {
        log::debug!("skipping unrasterizable draw: {:?}", path.bounds());
        return;
    }
    mask.fill_path(path, fill_rule, anti_alias, transform);
}

/// Returns `Some(mode)` when the PDF blend mode name is one of the four
/// non-separable modes that tiny_skia cannot express natively. The
/// caller renders the paint into a fresh scratch pixmap with Normal
/// blending, then dispatches per-pixel composition via
/// [`blend_nonsep::compose_in_place`].
pub(crate) fn pdf_blend_mode_is_nonseparable(
    mode: &str,
) -> Option<blend_nonsep::NonSeparableBlend> {
    blend_nonsep::NonSeparableBlend::from_name(mode)
}

/// Run `paint` into a fresh scratch pixmap (same dimensions as `dest`)
/// with Normal blending, then per-pixel compose the scratch onto `dest`
/// using the given non-separable mode per ISO 32000-1:2008 §11.3.5.
///
/// `paint` is a closure that paints into the supplied scratch pixmap
/// using the rasteriser's normal code path; the closure must NOT set
/// the non-separable blend mode on its paint object (the dispatcher
/// substitutes Normal so the scratch captures only the source
/// contribution).
pub(crate) fn paint_with_nonsep_blend<F>(
    dest: &mut tiny_skia::Pixmap,
    mode: blend_nonsep::NonSeparableBlend,
    paint: F,
) where
    F: FnOnce(&mut tiny_skia::Pixmap),
{
    let w = dest.width();
    let h = dest.height();
    let mut scratch = match tiny_skia::Pixmap::new(w, h) {
        Some(p) => p,
        None => {
            // Allocation failed — fall back to direct paint (degraded
            // mode is SourceOver, which is what the legacy dispatch
            // does for non-separable modes). Better than panic.
            paint(dest);
            return;
        },
    };
    paint(&mut scratch);
    blend_nonsep::compose_in_place(dest.data_mut(), scratch.data(), mode);
}

/// Render a PDF page to an image.
///
/// This is a convenience function that creates a PageRenderer and renders
/// a single page.
///
/// # Arguments
///
/// * `doc` - The PDF document
/// * `page_num` - Zero-based page number
/// * `options` - Rendering options (DPI, format, etc.)
///
/// # Returns
///
/// The rendered image as bytes in the specified format.
pub fn render_page(
    doc: &crate::document::PdfDocument,
    page_num: usize,
    options: &RenderOptions,
) -> Result<RenderedImage> {
    let mut renderer = PageRenderer::new(options.clone());
    renderer.render_page(doc, page_num)
}

/// Render each page of `pages`, in page order, as [`render_page`] renders
/// it with `options`, on `threads` threads sharing `doc` (`0`: one per
/// available core, at most eight; never more than the pages). The document
/// is opened once and its caches are shared by every page; each page is
/// rendered by a renderer of its own. The first page in page order that
/// cannot be rendered ends the batch with its error, as a loop over the
/// pages would, and so does a range past the last page.
pub fn render_pages(
    doc: &crate::document::PdfDocument,
    pages: std::ops::Range<usize>,
    options: &RenderOptions,
    threads: usize,
) -> Result<Vec<RenderedImage>> {
    doc.read_page_range(pages, threads, |page| render_page(doc, page, options))
}

/// Render a rectangular region of a page. `crop_rect_pt` is
/// `(x, y, width, height)` in PDF user-space points: origin at the lower left
/// of the page, y increasing upwards, and `(x, y)` the **lower-left** corner
/// of the region, the same space as the bounding boxes of extracted text and
/// tables (a [`Rect`](crate::geometry::Rect) `r` is `(r.x, r.y, r.width,
/// r.height)`). The image is the region's pixels at the requested DPI.
pub fn render_page_region(
    doc: &crate::document::PdfDocument,
    page_num: usize,
    crop_rect_pt: (f32, f32, f32, f32),
    options: &RenderOptions,
) -> Result<RenderedImage> {
    let (_, _, crop_w_pt, crop_h_pt) = crop_rect_pt;
    if crop_w_pt <= 0.0 || crop_h_pt <= 0.0 {
        return Err(crate::Error::InvalidPdf(format!("invalid crop rect: {crop_rect_pt:?}")));
    }

    // Rasterise only the region, mapped to device pixels by the
    // renderer with the page's own transform — its crop box, /Rotate and
    // scale — so the region shows the user space it names. The renderer
    // returns the region in the format asked for; nothing is decoded again.
    let mut renderer = PageRenderer::new(options.clone()).with_crop_user(crop_rect_pt);
    renderer.render_page(doc, page_num)
}

/// Render a page to fit inside a target bounding box (in pixels),
/// preserving aspect ratio. Picks the DPI that makes the larger of
/// the two page dimensions match the smaller bounding-box side.
pub fn render_page_fit(
    doc: &crate::document::PdfDocument,
    page_num: usize,
    fit_w_px: u32,
    fit_h_px: u32,
    options: &RenderOptions,
) -> Result<RenderedImage> {
    if fit_w_px == 0 || fit_h_px == 0 {
        return Err(crate::Error::InvalidPdf("fit width/height must be positive".into()));
    }
    let page_info = doc.get_page_info(page_num)?;
    // The render draws the crop box (Table 30, intersected with the media
    // box), turned by /Rotate (negative values included); the fit scales that
    // same box, not the media box.
    let render_box = page_render_box(&page_info.media_box, page_info.crop_box.as_ref());
    let (page_w_pt, page_h_pt) = rotated_page_extent(&render_box, page_info.rotation);
    let (page_w_pt, page_h_pt) = (page_w_pt.max(1.0), page_h_pt.max(1.0));

    // Compute scale as a float ratio to avoid integer-DPI quantization.
    let scale = (fit_w_px as f32 / page_w_pt).min(fit_h_px as f32 / page_h_pt);
    let mut opts = options.clone();
    opts.scale_override = Some(scale);
    render_page(doc, page_num, &opts)
}

/// Create a flattened PDF where each page is rendered as an image.
///
/// This "burns in" all annotations, form fields, overlays, and text into
/// a flat raster representation. Useful for redaction, archival, or
/// ensuring consistent visual output across viewers.
///
/// Each output page is the page the render shows: the crop box (ISO
/// 32000-1:2008 §14.11.2) turned by `/Rotate` (§7.7.3.3), in points, with no
/// `/Rotate` of its own. The render is an opaque DeviceRGB image drawn over
/// the whole page — an image fills the unit square its CTM maps onto the page
/// (§8.9.4) — and the page declares nothing else: no soft mask, no fonts. The
/// document information dictionary is carried across. Everything is built in
/// memory.
///
/// Returns the flattened PDF as bytes.
pub fn flatten_to_images(doc: &crate::document::PdfDocument, dpi: u32) -> Result<Vec<u8>> {
    use crate::object::Object;
    use std::io::Write;

    let page_count = doc.page_count()?;
    let options = RenderOptions::with_dpi(dpi);
    let serializer = crate::writer::ObjectSerializer::new();

    // Object numbers: 1 catalog, 2 page tree, 3 document information, then
    // three per page (page, content stream, image).
    let page_obj = |i: usize| 4 + 3 * i;
    let mut objects: Vec<Vec<u8>> = Vec::with_capacity(3 + 3 * page_count);
    let kids: String = (0..page_count)
        .map(|i| format!("{} 0 R", page_obj(i)))
        .collect::<Vec<_>>()
        .join(" ");
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    objects.push(format!("<< /Type /Pages /Kids [{kids}] /Count {page_count} >>").into_bytes());
    objects.push(serializer.try_serialize(&Object::Dictionary(flattened_document_info(doc)))?);

    let num = |v: f32| {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    };
    for page_idx in 0..page_count {
        let info = doc.get_page_info(page_idx)?;
        let render_box = page_render_box(&info.media_box, info.crop_box.as_ref());
        let (w, h) = rotated_page_extent(&render_box, info.rotation);

        let rendered = PageRenderer::new(options.clone()).render_page(doc, page_idx)?;
        let rgba = image::load_from_memory(&rendered.data)
            .map_err(|e| {
                crate::error::Error::Image(format!("flatten: decoding page {page_idx}: {e}"))
            })?
            .to_rgba8();
        // Composite over white paper: the page is opaque whatever the render's
        // alpha says, so no soft mask is written.
        let mut rgb = Vec::with_capacity(rgba.width() as usize * rgba.height() as usize * 3);
        for p in rgba.pixels() {
            let a = u16::from(p[3]);
            for c in &p.0[..3] {
                rgb.push(((u16::from(*c) * a + 255 * (255 - a) + 127) / 255) as u8);
            }
        }
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&rgb)?;
        let data = z.finish()?;

        let (content_id, image_id) = (page_obj(page_idx) + 1, page_obj(page_idx) + 2);
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] \
                 /Resources << /XObject << /Im0 {image_id} 0 R >> >> /Contents {content_id} 0 R >>",
                num(w),
                num(h)
            )
            .into_bytes(),
        );
        let content = format!("q {} 0 0 {} 0 0 cm /Im0 Do Q", num(w), num(h));
        objects.push(
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.into_bytes(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
        );
        objects.push(
            [
                format!(
                    "<< /Type /XObject /Subtype /Image /Width {} /Height {} \
                     /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode \
                     /Length {} >>\nstream\n",
                    rgba.width(),
                    rgba.height(),
                    data.len()
                )
                .into_bytes(),
                data,
                b"\nendstream".to_vec(),
            ]
            .concat(),
        );
        debug_assert_eq!(objects.len(), image_id);
    }

    let mut out = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(objects.len());
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 3 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    Ok(out)
}

/// The source's document information dictionary, with every value resolved to
/// a direct object, for the flattened document. Only the value types §14.3.3
/// (Table 317) gives its entries — text strings, dates, the `/Trapped` name —
/// and plain numbers or booleans a producer added are kept; anything that
/// would reference an object the flattened file does not contain is dropped.
fn flattened_document_info(
    doc: &crate::document::PdfDocument,
) -> std::collections::HashMap<String, crate::object::Object> {
    use crate::object::Object;
    let resolve = |o: &Object| match o {
        Object::Reference(r) => doc.load_object(*r).ok(),
        other => Some(other.clone()),
    };
    let Some(info) = doc
        .trailer()
        .as_dict()
        .and_then(|t| t.get("Info"))
        .and_then(resolve)
    else {
        return Default::default();
    };
    let Some(dict) = info.as_dict() else {
        return Default::default();
    };
    dict.iter()
        .filter_map(|(k, v)| {
            let v = resolve(v)?;
            matches!(
                v,
                Object::String(_)
                    | Object::Name(_)
                    | Object::Integer(_)
                    | Object::Real(_)
                    | Object::Boolean(_)
            )
            .then(|| (k.clone(), v))
        })
        .collect()
}

#[cfg(test)]
mod stroke_width_tests {
    use super::*;
    use tiny_skia::Transform;

    /// A transform that squeezes one axis and stretches the other has a small
    /// mean scale and a huge stretch: a stroke's outline, reaching across
    /// its path, is stretched by the larger, so the width is narrowed by it.
    #[test]
    fn test_a_stroke_is_narrowed_by_the_transforms_largest_stretch() {
        let stroke = tiny_skia::Stroke {
            width: 1.0,
            ..Default::default()
        };
        let t = Transform::from_row(1e11, 0.0, 0.0, 1e-13, 0.0, 0.0);
        assert!(device_scale(t) < 1.0, "the mean scale is small");
        let narrowed = clamp_stroke_reach(&stroke, t).expect("a stroke this stretched is narrowed");
        let reach = stroke_reach(&narrowed) * stretch_bound(t);
        assert!(reach <= MAX_DEVICE_STROKE_REACH * 1.0001, "narrowed to the bound, got {reach}");
    }

    /// A stroke is taken as under a pixel only when it is under a pixel in
    /// its widest direction: a transform that squeezes one axis and
    /// stretches the other does not make a wide line a hairline.
    #[test]
    fn test_a_stroke_wide_along_a_stretched_axis_is_not_a_hairline() {
        let t = Transform::from_row(10.0, 0.0, 0.0, 0.01, 0.0, 0.0);
        assert!(device_scale(t) < 1.0, "the mean scale is a third");
        assert_eq!(stroke_width_at_least_a_hairline(1.0, t), 1.0);
        let turned = Transform::from_row(0.0, 2.0, -2.0, 0.0, 0.0, 0.0);
        assert!((largest_stretch(turned) - 2.0).abs() < 1e-9);
        assert_eq!(stroke_width_at_least_a_hairline(0.4, turned), 0.0);
        // A shear: determinant 1, so a mean scale of 1, while it stretches
        // the diagonal by the golden ratio.
        let sheared = Transform::from_row(1.0, 0.0, 1.0, 1.0, 0.0, 0.0);
        assert!((largest_stretch(sheared) - 1.618_034).abs() < 1e-6);
        assert_eq!(stroke_width_at_least_a_hairline(0.7, sheared), 0.7);
    }

    /// The clamp fires exactly where the device width crosses one pixel, and
    /// nowhere else.
    ///
    /// An earlier report's safety half, stated as a sweep rather than at a single scale:
    /// *"the clamp cannot change any document whose strokes already render at
    /// ≥ 1 device px."* Everything at or above the boundary must come back
    /// untouched, or the option is not confined to the sub-pixel case.
    #[test]
    fn sub_pixel_device_width_clamps_to_hairline() {
        // A 1 pt line at a range of scales. 1.0 is the boundary: at exactly one
        // device pixel there is nothing to rescue.
        for (scale, expect_clamp) in [
            (0.297_f32, true),
            (0.593, true),
            (0.999, true),
            (1.0, false),
            (1.187, false),
            (4.0, false),
        ] {
            let t = Transform::from_scale(scale, scale);
            let got = stroke_width_at_least_a_hairline(1.0, t);
            if expect_clamp {
                assert_eq!(got, 0.0, "1 pt at scale {scale} is sub-pixel");
            } else {
                assert_eq!(got, 1.0, "1 pt at scale {scale} is already ≥ 1 px");
            }
        }
    }

    /// The scale is the area scale, so an anisotropic or rotated transform is
    /// measured the same way the reach guard measures it.
    #[test]
    fn test_device_width_uses_the_transform_determinant() {
        // Rotation alone does not change a stroke's device width.
        let rot = Transform::from_row(0.0, 1.0, -1.0, 0.0, 0.0, 0.0);
        assert_eq!(stroke_width_at_least_a_hairline(1.0, rot), 1.0);

        // A 4× scale rescues a 0.3 pt line; a 2× one does not.
        assert_eq!(stroke_width_at_least_a_hairline(0.3, Transform::from_scale(4.0, 4.0)), 0.3);
        assert_eq!(stroke_width_at_least_a_hairline(0.3, Transform::from_scale(2.0, 2.0)), 0.0);
    }

    /// A zero width is already the thinnest renderable line and must stay
    /// exactly that — the clause the whole change rests on.
    #[test]
    fn test_zero_width_is_left_alone() {
        assert_eq!(stroke_width_at_least_a_hairline(0.0, Transform::from_scale(1.0, 1.0)), 0.0);
        assert_eq!(stroke_width_at_least_a_hairline(0.0, Transform::from_scale(100.0, 100.0)), 0.0);
    }

    /// A degenerate transform must not turn a real width into a hairline
    /// through a `NaN` comparison. `0.0 < 1.0` is true, so a collapsed
    /// transform legitimately clamps; a `NaN` scale must not.
    #[test]
    fn test_non_finite_scale_leaves_the_width_alone() {
        let nan = Transform::from_scale(f32::NAN, 1.0);
        assert_eq!(stroke_width_at_least_a_hairline(2.0, nan), 2.0);
    }

    /// A zero-area fill takes the hairline path (§10.6.4) instead of the
    /// rasteriser's fill, and a merely thin one does not; asserted through
    /// the counter, since the thin fill and its hairline can paint alike.
    #[test]
    fn a_zero_area_fill_is_a_hairline_and_a_thin_one_is_filled() {
        use std::sync::atomic::Ordering;
        use tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Transform};

        let mut pixmap = Pixmap::new(64, 64).expect("pixmap");
        let paint = Paint::default();

        // A collinear subpath: two distinct points and back, zero width.
        let mut pb = PathBuilder::new();
        pb.move_to(10.0, 10.0);
        pb.line_to(10.0, 50.0);
        pb.line_to(10.0, 50.0);
        pb.close();
        let degenerate = pb.finish().expect("degenerate path");

        DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
        guarded_fill_path(
            &mut pixmap,
            &degenerate,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        assert_eq!(
            DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
            1,
            "a path with zero width encloses no area and takes the hairline path, \
             not the rasteriser's fill"
        );

        // The same path under a 4096x scale: still zero area, because an
        // affine map scales area by |det|. The rejection must not depend on
        // the transform, which is why the test makes it under one.
        DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
        guarded_fill_path(
            &mut pixmap,
            &degenerate,
            &paint,
            FillRule::Winding,
            Transform::from_scale(4096.0, 1.0),
            None,
        );
        assert_eq!(
            DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
            1,
            "zero area is zero area under any affine map; the 4096x scale does not \
             make it a fill"
        );

        // 1/4096 pt wide — tiny-skia's SCALAR_NEARLY_ZERO as a user-space
        // extent. This is the case a tolerance would swallow, and under a
        // 4096x CTM it is a full device pixel of ink.
        // Written as an expression rather than a decimal literal: 1/4096 is
        // exact in binary but its decimal expansion is longer than f32 can
        // hold, so a literal would be rounded on the way in — and this test
        // is specifically about that value.
        const NEARLY_ZERO: f32 = 1.0 / 4096.0;
        let mut pb = PathBuilder::new();
        pb.move_to(10.0, 10.0);
        pb.line_to(10.0 + NEARLY_ZERO, 10.0);
        pb.line_to(10.0 + NEARLY_ZERO, 50.0);
        pb.line_to(10.0, 50.0);
        pb.close();
        let thin = pb.finish().expect("thin path");

        DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
        guarded_fill_path(
            &mut pixmap,
            &thin,
            &paint,
            FillRule::Winding,
            Transform::from_scale(4096.0, 1.0),
            None,
        );
        assert_eq!(
            DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
            0,
            "a NEAR-zero extent is not a zero extent: under a 4096x CTM this path is \
             a whole device pixel wide and is filled as it stands"
        );

        // The control: an ordinary fill is never counted, without which a
        // build that routed everything would satisfy the first assertion.
        let mut pb = PathBuilder::new();
        pb.push_rect(tiny_skia::Rect::from_xywh(4.0, 4.0, 20.0, 20.0).unwrap());
        let ordinary = pb.finish().expect("ordinary path");
        DEGENERATE_FILLS_SKIPPED.store(0, Ordering::Relaxed);
        guarded_fill_path(
            &mut pixmap,
            &ordinary,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            None,
        );
        assert_eq!(
            DEGENERATE_FILLS_SKIPPED.load(Ordering::Relaxed),
            0,
            "an ordinary 20x20 fill is filled, not routed to the hairline"
        );
    }
}

#[cfg(test)]
mod nonsep_blend_tests {
    use super::*;

    /// Table 137: a paint run through `paint_with_nonsep_blend` composes with
    /// the named mode — blue under Hue over red keeps blue's saturation at
    /// red's luminosity, about (54, 54, 255) — where the paint alone would
    /// have left plain blue.
    #[test]
    fn test_paint_with_nonsep_blend_composes_the_scratch_by_the_mode() {
        let mut dest = tiny_skia::Pixmap::new(4, 4).unwrap();
        dest.fill(tiny_skia::Color::from_rgba8(255, 0, 0, 255));
        let mode = pdf_blend_mode_is_nonseparable("Hue").expect("Hue is non-separable");
        paint_with_nonsep_blend(&mut dest, mode, |scratch| {
            scratch.fill(tiny_skia::Color::from_rgba8(0, 0, 255, 255));
        });
        let p = &dest.data()[..3];
        assert!((35..=75).contains(&p[0]) && (35..=75).contains(&p[1]) && p[2] >= 230, "{p:?}");
        assert!(pdf_blend_mode_is_nonseparable("Multiply").is_none());
    }
}
