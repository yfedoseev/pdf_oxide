//! Text rasterizer - renders PDF text using tiny-skia.
//!
//! Text rendering in PDF is complex because:
//! - Fonts may be embedded or use standard PDF fonts
//! - Character encoding varies (identity-H, MacRoman, custom ToUnicode, etc.)
#![allow(clippy::collapsible_if, clippy::vec_box)]
//! - Glyph positioning is explicit via TJ arrays
//!
//! This module provides a text rendering implementation that:
//! - Uses system fonts as fallback when embedded fonts aren't available
//! - Renders text using harfrust for shaping and tiny-skia for drawing glyph paths

use super::page_buffers::{both_rows, DeviceRows, NO_ROWS};
use super::{create_fill_paint, create_stroke_paint, guarded_fill_path, guarded_stroke_path};
use crate::content::operators::TextElement;
use crate::content::GraphicsState;
use crate::document::PdfDocument;
use crate::error::{Error, Result};
use crate::fonts::unicode_decode::{
    char_codes_with_widths, CharOrigin, DecodePolicy, TextCharIter,
};
use crate::object::Object;
use std::collections::HashMap;
use std::sync::Arc;

use tiny_skia::{Paint, PathBuilder, Pixmap, Transform};
use ttf_parser::OutlineBuilder;

/// Paint one glyph outline according to the text rendering mode.
///
/// ISO 32000-1:2008 Table 106 (`docs/spec/pdf.md`:17140) enumerates the modes:
/// 0 fill, 1 stroke, 2 fill then stroke, 3 invisible, and 4-7 repeat those four
/// while also adding the glyphs to the clipping path. §9.3.6 (:17130) states
/// what they select between:
///
/// > The text rendering mode ... determines whether showing text shall cause
/// > glyph outlines to be stroked, filled, used as a clipping boundary, or
/// > some combination of the three.
///
/// This file had no `stroke_path` call at all, so only the filling half of that
/// sentence existed: modes 1 and 5 painted a solid glyph in the *non-stroking*
/// colour, and modes 2 and 6 painted the fill and dropped the outline. That is
/// wrong for any stroke colour, not only a patterned one.
///
/// `path` is in glyph space while `gs.line_width` is in user space, and
/// `transform` carries the glyph scale between them, so the width is divided
/// back out: a length L in path space paints at `L * path_scale * CTM`, and
/// §8.4.3.2 measures line width in user space.
fn paint_glyph_outline(
    pixmap: &mut Pixmap,
    path: &tiny_skia::Path,
    fill_paint: &Paint<'_>,
    gs: &GraphicsState,
    transform: Transform,
    path_scale: f32,
    clip_mask: Option<&tiny_skia::Mask>,
) {
    let knocked_out = TEXT_KNOCKOUT.with(|k| {
        let mut k = k.borrow_mut();
        if matches!(*k, TextKnockout::Off) {
            return None;
        }
        let place = glyph_box(pixmap, path, gs, transform, path_scale);
        let backdrop = k.backdrop_for(pixmap, gs, place.map_or(0..0, |[_, y0, _, y1]| y0..y1))?;
        paint_glyph_knocked_out(
            pixmap, backdrop, path, fill_paint, gs, transform, path_scale, clip_mask, place?,
        )
    });
    if knocked_out.is_none() {
        paint_glyph_outline_direct(pixmap, path, fill_paint, gs, transform, path_scale, clip_mask);
    }
}

/// The backdrop of the text object being shown, while text knockout applies
/// to it: §9.3.8 makes a text object under `/TK true` (the initial value) a
/// non-isolated knockout group (§11.4.6), so each glyph composites with this
/// backdrop rather than with the glyphs drawn before it in the same object.
pub(crate) struct TextKnockoutBackdrop {
    width: u32,
    height: u32,
    /// The page's bytes, in the rows that are held.
    data: Vec<u8>,
    /// The rows that are held: each from before a glyph was painted on it.
    held: Vec<bool>,
}

impl TextKnockoutBackdrop {
    fn of(pixmap: &Pixmap) -> Self {
        Self {
            width: pixmap.width(),
            height: pixmap.height(),
            data: vec![0; pixmap.data().len()],
            held: vec![false; pixmap.height() as usize],
        }
    }

    /// Hold the `rows` a glyph is about to be painted on.
    fn hold(&mut self, pixmap: &Pixmap, rows: std::ops::Range<usize>) {
        let row_bytes = self.width as usize * 4;
        for row in rows {
            if !std::mem::replace(&mut self.held[row], true) {
                let bytes = row * row_bytes..(row + 1) * row_bytes;
                self.data[bytes.clone()].copy_from_slice(&pixmap.data()[bytes]);
                crate::work::add(crate::work::Work::PaintSnapshotBytes, row_bytes);
            }
        }
    }
}

/// Whether glyphs painted on this thread knock each other out.
enum TextKnockout {
    /// No: outside a text object under `/TK true`, or suspended.
    Off,
    /// Yes, and no glyph has needed the backdrop yet.
    Pending,
    /// Yes, against this backdrop.
    Ready(TextKnockoutBackdrop),
}

impl TextKnockout {
    /// What a glyph painted under `gs` on the `rows` of `pixmap` is knocked out
    /// against; `None` when it is not.
    ///
    /// The backdrop begins at the first glyph that needs it, so a text object of
    /// opaque glyphs copies nothing. Opaque glyphs of the same object drawn before it
    /// are then part of that backdrop — a transparent glyph over one composites with
    /// it rather than replacing it. Those drawn after it are not.
    fn backdrop_for(
        &mut self,
        pixmap: &Pixmap,
        gs: &GraphicsState,
        rows: std::ops::Range<usize>,
    ) -> Option<&TextKnockoutBackdrop> {
        let is_opaque = is_opaque(gs);
        if matches!(self, Self::Pending) && !is_opaque {
            *self = Self::Ready(TextKnockoutBackdrop::of(pixmap));
        }
        let Self::Ready(backdrop) = self else {
            return None;
        };
        if (backdrop.width, backdrop.height) != (pixmap.width(), pixmap.height()) {
            return None;
        }
        backdrop.hold(pixmap, rows);
        (!is_opaque).then_some(backdrop)
    }
}

/// Whether a glyph painted under `gs` hides what is under it.
fn is_opaque(gs: &GraphicsState) -> bool {
    gs.fill_alpha >= 1.0
        && gs.stroke_alpha >= 1.0
        && gs.blend_mode == "Normal"
        && gs.smask.is_none()
}

/// The pixels `[x0, y0, x1, y1]` of `pixmap` a glyph can touch; `None` when there are
/// none.
fn glyph_box(
    pixmap: &Pixmap,
    path: &tiny_skia::Path,
    gs: &GraphicsState,
    transform: Transform,
    path_scale: f32,
) -> Option<[usize; 4]> {
    let (w, h) = (i64::from(pixmap.width()), i64::from(pixmap.height()));
    let bounds = path.clone().transform(transform)?.bounds();
    // A stroked outline reaches past the path by up to half its width, more
    // at a miter; device width is the user-space width under the CTM.
    let stroke_reach = if matches!(gs.render_mode, 1 | 2 | 5 | 6) {
        let tm = &gs.text_matrix;
        let tm_scale = (tm.a * tm.d - tm.b * tm.c).abs().sqrt();
        let glyph_to_user = (path_scale * tm_scale).abs().max(1e-6);
        let device =
            gs.line_width / glyph_to_user * crate::rendering::device_scale(transform) as f32;
        device * gs.miter_limit.max(1.0)
    } else {
        0.0
    };
    let pad = 2.0 + stroke_reach.min(4096.0);
    let x0 = ((bounds.left() - pad).floor() as i64).clamp(0, w);
    let y0 = ((bounds.top() - pad).floor() as i64).clamp(0, h);
    let x1 = ((bounds.right() + pad).ceil() as i64).clamp(0, w);
    let y1 = ((bounds.bottom() + pad).ceil() as i64).clamp(0, h);
    (x1 > x0 && y1 > y0).then_some([x0 as usize, y0 as usize, x1 as usize, y1 as usize])
}

thread_local! {
    static TEXT_KNOCKOUT: std::cell::RefCell<TextKnockout> =
        const { std::cell::RefCell::new(TextKnockout::Off) };
}

/// While alive, glyphs painted on this thread knock each other out (`true`)
/// or not (`false`); the previous setting returns when it is dropped.
pub(crate) struct TextKnockoutGuard {
    previous: Option<TextKnockout>,
}

impl TextKnockoutGuard {
    pub(crate) fn begin(knockout: bool) -> Self {
        let next = if knockout {
            TextKnockout::Pending
        } else {
            TextKnockout::Off
        };
        Self {
            previous: Some(TEXT_KNOCKOUT.with(|k| std::mem::replace(&mut *k.borrow_mut(), next))),
        }
    }
}

impl Drop for TextKnockoutGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            TEXT_KNOCKOUT.with(|k| *k.borrow_mut() = previous);
        }
    }
}

/// Paint one glyph as an element of a knockout group (§11.4.6): composite
/// it with the group's backdrop, then let it replace what the glyphs before
/// it left in proportion to its own coverage. With `b` the backdrop, `cur`
/// the pixel now, `c` the glyph's coverage and `scratch` the glyph painted
/// over `b`, the result is `scratch + (1 - c)·(cur - b)`: where no earlier
/// glyph touched the pixel (`cur = b`) that is exactly the glyph painted, and
/// where one did, the later glyph shows in place of it rather than over it.
/// Only the glyph's device box is touched.
#[allow(clippy::too_many_arguments)]
fn paint_glyph_knocked_out(
    pixmap: &mut Pixmap,
    backdrop: &TextKnockoutBackdrop,
    path: &tiny_skia::Path,
    fill_paint: &Paint<'_>,
    gs: &GraphicsState,
    transform: Transform,
    path_scale: f32,
    clip_mask: Option<&tiny_skia::Mask>,
    [x0, y0, x1, y1]: [usize; 4],
) -> Option<()> {
    let width = pixmap.width() as usize;
    let (bw, bh) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let local = transform.post_translate(-(x0 as f32), -(y0 as f32));
    let local_clip = clip_mask.and_then(|m| {
        let mut sub = tiny_skia::Mask::new(bw, bh)?;
        for row in 0..bh as usize {
            let from = (y0 + row) * width + x0;
            sub.data_mut()[row * bw as usize..(row + 1) * bw as usize]
                .copy_from_slice(&m.data()[from..from + bw as usize]);
        }
        Some(sub)
    });
    if clip_mask.is_some() && local_clip.is_none() {
        return None;
    }
    // The glyph over the backdrop, and the glyph's coverage alone.
    let mut scratch = Pixmap::new(bw, bh)?;
    for row in 0..bh as usize {
        let from = ((y0 + row) * width + x0) * 4;
        scratch.data_mut()[row * bw as usize * 4..(row + 1) * bw as usize * 4]
            .copy_from_slice(&backdrop.data[from..from + bw as usize * 4]);
    }
    paint_glyph_outline_direct(
        &mut scratch,
        path,
        fill_paint,
        gs,
        local,
        path_scale,
        local_clip.as_ref(),
    );
    let mut opaque = gs.clone();
    opaque.fill_alpha = 1.0;
    opaque.stroke_alpha = 1.0;
    opaque.blend_mode = "Normal".to_string();
    opaque.smask = None;
    let mut white = Paint::default();
    white.set_color(tiny_skia::Color::WHITE);
    let mut coverage = Pixmap::new(bw, bh)?;
    paint_glyph_outline_direct(
        &mut coverage,
        path,
        &white,
        &opaque,
        local,
        path_scale,
        local_clip.as_ref(),
    );
    // Table 58 `/AIS true`: the alpha constant is shape, not opacity, so it
    // scales how much of what lies beneath the glyph it knocks out
    // (§11.3.7.2). The glyph painted over the backdrop is the same either way.
    let shape_alpha = text_shape_alpha(gs);
    let dest = pixmap.data_mut();
    for row in 0..bh as usize {
        for col in 0..bw as usize {
            let page = ((y0 + row) * width + x0 + col) * 4;
            let local = (row * bw as usize + col) * 4;
            let c = (u32::from(coverage.data()[local + 3]) * shape_alpha + 127) / 255;
            if c == 0 {
                continue;
            }
            for ch in 0..4 {
                let cur = i32::from(dest[page + ch]);
                let b = i32::from(backdrop.data[page + ch]);
                let s = i32::from(scratch.data()[local + ch]);
                let v = s + ((255 - c as i32) * (cur - b) + 127) / 255;
                dest[page + ch] = v.clamp(0, 255) as u8;
            }
        }
    }
    Some(())
}

/// The share (0..=255) of what lies under a glyph that it knocks out: under
/// `/AIS true` the alpha constant is shape (§11.3.7.2), otherwise the glyph
/// replaces it in full.
pub(crate) fn text_shape_alpha(gs: &GraphicsState) -> u32 {
    if gs.alpha_is_shape {
        let alpha = if matches!(gs.render_mode, 1 | 5) {
            gs.stroke_alpha
        } else {
            gs.fill_alpha
        };
        (alpha.clamp(0.0, 1.0) * 255.0).round() as u32
    } else {
        255
    }
}

/// Whether a glyph painted under `gs` is knocked out against its text object at
/// all: the paint is not opaque, and the text object has knockout on (§9.3.8).
pub(crate) fn text_knockout_applies(gs: &GraphicsState) -> bool {
    !is_opaque(gs) && TEXT_KNOCKOUT.with(|k| !matches!(*k.borrow(), TextKnockout::Off))
}

/// Hold all of `pixmap` that is not held yet, before something other than the outline of a
/// glyph is painted on it: glyphs of the open text object that come later may be knocked out.
pub(crate) fn hold_text_knockout_backdrop(pixmap: &Pixmap) {
    TEXT_KNOCKOUT.with_borrow_mut(|k| {
        if let TextKnockout::Ready(backdrop) = k {
            if (backdrop.width, backdrop.height) == (pixmap.width(), pixmap.height()) {
                backdrop.hold(pixmap, 0..pixmap.height() as usize);
            }
        }
    });
}

/// The backdrop of the open text object over the device box `(x0, y0, bw, bh)`
/// (RGBA, row by row), when text knockout applies to a glyph painted under `gs`
/// onto `pixmap`: `/TK true` is in force and the glyph is not opaque. Taking
/// the backdrop is deferred to the first glyph that needs it, as for outlines.
/// This is how glyphs that are not outlines (a Type 3 font's content streams)
/// join the knockout of their text object.
pub(crate) fn text_knockout_backdrop_region(
    pixmap: &Pixmap,
    gs: &GraphicsState,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
) -> Option<Vec<u8>> {
    let (w, h) = (pixmap.width() as usize, pixmap.height() as usize);
    if x0 + bw > w || y0 + bh > h {
        return None;
    }
    TEXT_KNOCKOUT.with_borrow_mut(|k| {
        let backdrop = k.backdrop_for(pixmap, gs, y0..y0 + bh)?;
        let mut region = Vec::with_capacity(bw * bh * 4);
        for row in 0..bh {
            let from = ((y0 + row) * w + x0) * 4;
            region.extend_from_slice(&backdrop.data[from..from + bw * 4]);
        }
        Some(region)
    })
}

/// Take one glyph into the knockout of its text object: `over` is the glyph
/// painted over the backdrop `backdrop` and `coverage` its coverage alone, both
/// over the device box `(x0, y0, bw, bh)` of `pixmap`. Where no earlier glyph
/// touched a pixel the result is `over`; where one did, this glyph shows in
/// place of it, in proportion to its coverage (§11.4.6).
pub(crate) fn knock_out_region(
    pixmap: &mut Pixmap,
    (x0, y0, bw, bh): (usize, usize, usize, usize),
    backdrop: &[u8],
    over: &Pixmap,
    coverage: &Pixmap,
    shape_alpha: u32,
) {
    let width = pixmap.width() as usize;
    let dest = pixmap.data_mut();
    for row in 0..bh {
        for col in 0..bw {
            let page = ((y0 + row) * width + x0 + col) * 4;
            let local = (row * bw + col) * 4;
            let c = (u32::from(coverage.data()[local + 3]) * shape_alpha + 127) / 255;
            if c == 0 {
                continue;
            }
            for ch in 0..4 {
                let cur = i32::from(dest[page + ch]);
                let b = i32::from(backdrop[local + ch]);
                let s = i32::from(over.data()[local + ch]);
                let v = s + ((255 - c as i32) * (cur - b) + 127) / 255;
                dest[page + ch] = v.clamp(0, 255) as u8;
            }
        }
    }
}

/// A font face parsed by the renderer, counted for the tests that pin how
/// often a run parses its face.
fn parse_render_face(
    data: &[u8],
    index: u32,
) -> std::result::Result<ttf_parser::Face<'_>, ttf_parser::FaceParsingError> {
    crate::work::add(crate::work::Work::RenderFaceParses, 1);
    crate::fonts::cmap_cost::parse_face(data, index)
}

/// [`ttf_parser::Face::outline_glyph`], counted: one outline built for one
/// glyph drawn.
trait CountedOutline {
    fn outline_glyph_counted(
        &self,
        glyph: ttf_parser::GlyphId,
        builder: &mut dyn ttf_parser::OutlineBuilder,
    ) -> Option<ttf_parser::Rect>;
}

impl CountedOutline for ttf_parser::Face<'_> {
    fn outline_glyph_counted(
        &self,
        glyph: ttf_parser::GlyphId,
        builder: &mut dyn ttf_parser::OutlineBuilder,
    ) -> Option<ttf_parser::Rect> {
        crate::work::add(crate::work::Work::GlyphOutlinesBuilt, 1);
        if !crate::fonts::outline_cost::face_glyph_is_affordable(self, glyph.0) {
            return None;
        }
        self.outline_glyph(glyph, builder)
    }
}

fn paint_glyph_outline_direct(
    pixmap: &mut Pixmap,
    path: &tiny_skia::Path,
    fill_paint: &Paint<'_>,
    gs: &GraphicsState,
    transform: Transform,
    path_scale: f32,
    clip_mask: Option<&tiny_skia::Mask>,
) {
    let stroke = matches!(gs.render_mode, 1 | 2 | 5 | 6).then(|| {
        // §8.4.3.2 measures line width in USER space, and `path` is in glyph
        // space. `transform` carries glyph -> device, which is
        //
        //     base_transform . CTM . text_matrix . path_scale
        //
        // so dividing by `path_scale` alone leaves the TEXT MATRIX's scale in
        // the width. The CTM cancels — it scales the desired user-space width
        // and the actual device width equally — but the text matrix does not,
        // because it sits between user space and glyph space.
        //
        // A unit font size under a text matrix of scale 18 gives `path_scale`
        // 0.001, so a `0.3 w` stroke was painted 300 glyph units — 0.3 em,
        // about 5.4 pt — wide. Dividing the text-matrix scale back out gives
        // the width the file states.
        let tm = &gs.text_matrix;
        let tm_scale = (tm.a * tm.d - tm.b * tm.c).abs().sqrt();
        let glyph_to_user = (path_scale * tm_scale).abs().max(1e-6);
        // §9.3.6: the outline is stroked with every line parameter (§8.4.3),
        // the lengths — width and dash — carried into glyph space alike.
        // A dash whose whole period is under a device pixel draws as a
        // solid line, and dashing it would cut the outline into an unbounded
        // number of pieces.
        let device_period = f64::from(gs.dash_pattern.0.iter().sum::<f32>() / glyph_to_user)
            * crate::rendering::device_scale(transform);
        // A NaN period is no period.
        let dash = if gs.dash_pattern.0.is_empty() || device_period.is_nan() || device_period < 1.0
        {
            None
        } else {
            let width = gs.line_width / glyph_to_user;
            let scale = 1.0 / glyph_to_user;
            crate::rendering::path_rasterizer::stroke_dash(gs, scale, path, width, transform)
        };
        tiny_skia::Stroke {
            width: gs.line_width / glyph_to_user,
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
        }
    });
    if !note_inked_rows(path, stroke.as_ref(), transform, pixmap) {
        return;
    }
    if matches!(gs.render_mode, 0 | 2 | 4 | 6) {
        // §11.7.4.4: modes 2 and 6 fill and stroke the glyph as one object;
        // under transparency the stroke knocks out the fill beneath it.
        let knockout = stroke
            .as_ref()
            .filter(|_| {
                gs.fill_alpha < 1.0
                    || gs.stroke_alpha < 1.0
                    || gs.blend_mode != "Normal"
                    || gs.smask.is_some()
            })
            .map(|stroke| {
                fill_knocked_out_by_stroke(pixmap, path, fill_paint, stroke, transform, clip_mask)
            });
        if knockout != Some(true) {
            crate::work::add(crate::work::Work::GlyphFills, 1);
            guarded_fill_path(
                pixmap,
                path,
                fill_paint,
                tiny_skia::FillRule::Winding,
                transform,
                clip_mask,
            );
        }
    }
    if let Some(stroke) = &stroke {
        guarded_stroke_path(
            pixmap,
            path,
            &create_stroke_paint(gs, &gs.blend_mode),
            stroke,
            transform,
            clip_mask,
            false,
        );
    }
}

thread_local! {
    /// The rows [`rows_inked_by`] has seen glyphs drawn in.
    static INKED_ROWS: std::cell::Cell<DeviceRows> = const { std::cell::Cell::new(NO_ROWS) };
    /// Whether glyphs are only looked at for the rows they would mark.
    static IS_LOOKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The device rows the glyphs that `draw` paints on this thread can touch:
/// never too few.
///
/// What `draw` paints on is not the page: there, glyphs are not knocked out, and the
/// backdrop of the page's own takes nothing from it.
pub(crate) fn rows_inked_by(draw: impl FnOnce()) -> DeviceRows {
    let outer = INKED_ROWS.replace(NO_ROWS);
    let no_knockout = TextKnockoutGuard::begin(false);
    draw();
    drop(no_knockout);
    let inked = INKED_ROWS.get();
    INKED_ROWS.set(both_rows(outer, inked));
    inked
}

/// While alive, glyphs are only looked at; also when what draws them unwinds, those after
/// it are painted again.
struct OnlyLooking {
    was_looking: bool,
    /// The dashes are taken by the glyphs that are painted.
    _dashes: super::path_rasterizer::DashesKept,
}

impl OnlyLooking {
    fn begin() -> Self {
        Self {
            was_looking: IS_LOOKING.replace(true),
            _dashes: super::path_rasterizer::DashesKept::begin(),
        }
    }
}

impl Drop for OnlyLooking {
    fn drop(&mut self) {
        IS_LOOKING.set(self.was_looking);
    }
}

/// [`rows_inked_by`] of a `draw` that is still to come: here it paints nothing.
pub(crate) fn rows_to_be_inked_by(draw: impl FnOnce()) -> DeviceRows {
    let outer = INKED_ROWS.replace(NO_ROWS);
    let _looking = OnlyLooking::begin();
    // What knocks out what is for the glyphs that are painted.
    let no_knockout = TextKnockoutGuard::begin(false);
    draw();
    drop(no_knockout);
    INKED_ROWS.replace(outer)
}

/// Note the rows of `canvas` the glyph `path` can touch, for
/// [`rows_inked_by`]. False when there is nothing to paint: the glyph lies wholly
/// outside the canvas, or is only looked at.
fn note_inked_rows(
    path: &tiny_skia::Path,
    stroke: Option<&tiny_skia::Stroke>,
    transform: Transform,
    canvas: &Pixmap,
) -> bool {
    let reach = stroke.map_or(0.0, |stroke| {
        stroke.width.abs()
            * crate::rendering::device_stretch(transform)
            * stroke.miter_limit.max(1.0)
    });
    // Two pixels more for anti-aliasing and the thinnest line.
    let (left, top, right, bottom) = crate::rendering::device_box(
        path.bounds(),
        transform,
        2.0 + reach,
    )
    .unwrap_or((0.0, f32::NEG_INFINITY, 0.0, f32::INFINITY));
    if right < 0.0 || bottom < 0.0 || left > canvas.width() as f32 || top > canvas.height() as f32 {
        return false;
    }
    INKED_ROWS.set(both_rows(INKED_ROWS.get(), (top, bottom)));
    !IS_LOOKING.get()
}

/// The page-sized stroke coverage and fill mask a fill-and-stroke glyph
/// under transparency is drawn with, kept on the thread for the page and
/// reused by every such glyph: each glyph clears only its own device box.
struct StrokeKnockoutScratch {
    coverage: Pixmap,
    mask: tiny_skia::Mask,
    /// Set while a glyph's coverage is on the buffer and not yet cleared; a
    /// glyph that finds it set (an earlier one unwound mid-draw) clears the
    /// whole buffer first.
    dirty: bool,
}

thread_local! {
    static STROKE_KNOCKOUT_SCRATCH: std::cell::RefCell<Option<StrokeKnockoutScratch>> =
        const { std::cell::RefCell::new(None) };
    /// Whether a page render on this thread keeps the buffers between glyphs.
    static KEEP_GLYPH_SCRATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, the stroke-knockout buffers stay on this thread between the
/// glyphs of a page; when the outermost scope ends they are freed. Without a
/// scope (a plate render on a worker thread, a direct rasteriser call) each
/// glyph frees them when it is done, so no buffers outlive their page.
pub(crate) struct GlyphScratchScope {
    outer: bool,
}

impl GlyphScratchScope {
    pub(crate) fn begin() -> Self {
        Self {
            outer: !KEEP_GLYPH_SCRATCH.with(|k| k.replace(true)),
        }
    }
}

impl Drop for GlyphScratchScope {
    fn drop(&mut self) {
        if self.outer {
            KEEP_GLYPH_SCRATCH.with(|k| k.set(false));
            STROKE_KNOCKOUT_SCRATCH.with(|s| s.borrow_mut().take());
        }
    }
}

/// Fill `path` where its own stroke will not cover it (§11.7.4.4: modes 2
/// and 6 fill and stroke the glyph as one object, so under transparency the
/// stroke knocks out the fill beneath it). The stroke's coverage is drawn
/// through the same guard as the stroke itself, so a hostile width or dash
/// costs no more here. `false` when the buffers could not be made and the
/// fill was not drawn.
///
/// The coverage is drawn on a page-sized buffer with the glyph's own
/// transform, as the fill is, so every value matches a buffer made for the
/// glyph alone; only the glyph's device box is read and cleared. The fill
/// paints nowhere outside the path, which lies in the box, so the mask
/// outside the box is never read.
fn fill_knocked_out_by_stroke(
    pixmap: &mut Pixmap,
    path: &tiny_skia::Path,
    fill_paint: &Paint<'_>,
    stroke: &tiny_skia::Stroke,
    transform: Transform,
    clip_mask: Option<&tiny_skia::Mask>,
) -> bool {
    let (w, h) = (pixmap.width(), pixmap.height());
    STROKE_KNOCKOUT_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if !slot
            .as_ref()
            .is_some_and(|s| s.coverage.width() == w && s.coverage.height() == h)
        {
            crate::work::add(crate::work::Work::GlyphPageBuffers, 1);
            let (Some(coverage), Some(mask)) = (Pixmap::new(w, h), tiny_skia::Mask::new(w, h))
            else {
                *slot = None;
                return false;
            };
            *slot = Some(StrokeKnockoutScratch {
                coverage,
                mask,
                dirty: false,
            });
        }
        let Some(scratch) = slot.as_mut() else {
            return false;
        };
        if scratch.dirty {
            scratch.coverage.data_mut().fill(0);
        }
        // The box the stroke can reach: past the path by half the device
        // width, by up to the miter limit at a join, a pixel more for
        // anti-aliasing. Without finite bounds the whole buffer is the box.
        let (wu, hu) = (w as usize, h as usize);
        let reach = stroke.width.abs()
            * crate::rendering::device_stretch(transform)
            * stroke.miter_limit.max(1.0);
        let (x0, y0, x1, y1) = crate::rendering::device_box(path.bounds(), transform, 2.0 + reach)
            .map(|(l, t, r, b)| {
                let lo = |v: f32, n: usize| (v.floor().max(0.0) as usize).min(n);
                let hi = |v: f32, n: usize| (v.ceil().max(0.0) as usize).min(n);
                (lo(l, wu), lo(t, hu), hi(r, wu), hi(b, hu))
            })
            .unwrap_or((0, 0, wu, hu));
        scratch.dirty = true;
        guarded_stroke_path(
            &mut scratch.coverage,
            path,
            &Paint::default(),
            stroke,
            transform,
            None,
            false,
        );
        {
            let alpha = scratch.coverage.data();
            let mask = scratch.mask.data_mut();
            for row in y0..y1 {
                for i in row * wu + x0..row * wu + x1 {
                    let outside = 255 - u16::from(alpha[i * 4 + 3]);
                    let clip = clip_mask.map_or(255, |c| u16::from(c.data()[i]));
                    mask[i] = (clip * outside / 255) as u8;
                }
            }
        }
        crate::work::add(crate::work::Work::GlyphFills, 1);
        guarded_fill_path(
            pixmap,
            path,
            fill_paint,
            tiny_skia::FillRule::Winding,
            transform,
            Some(&scratch.mask),
        );
        let coverage = scratch.coverage.data_mut();
        for row in y0..y1 {
            coverage[(row * wu + x0) * 4..(row * wu + x1) * 4].fill(0);
        }
        scratch.dirty = false;
        if !KEEP_GLYPH_SCRATCH.with(|k| k.get()) {
            *slot = None;
        }
        true
    })
}

/// Outline builder that converts ttf-parser paths to tiny-skia paths.
struct SkiaOutlineBuilder<'a>(&'a mut PathBuilder);

impl<'a> OutlineBuilder for SkiaOutlineBuilder<'a> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.move_to(x, y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.0.line_to(x, y);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.0.quad_to(x1, y1, x, y);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.0.cubic_to(x1, y1, x2, y2, x, y);
    }
    fn close(&mut self) {
        self.0.close();
    }
}

/// Classify an embedded font's cmap tables in a single parse pass.
///
/// Returns `(is_byte_indexed_only, has_unicode_cmap)`:
/// - `is_byte_indexed_only`: only a Macintosh byte-indexed cmap present →
///   use `render_cid_direct` rather than Unicode shaping.
/// - `has_unicode_cmap`: a Unicode/Windows cmap is present → Unicode shaping
///   is likely to produce non-.notdef glyphs; use `render_unicode_text`.
///
/// This is a zero-copy `ttf_parser` table probe (no glyph parsing, no
/// shaping), cheap enough to run per call. It was previously memoised in a
/// process-wide `HashMap` keyed on `Arc::as_ptr(data)`, but that key is
/// unsound under concurrency: when an `Arc<Vec<u8>>` font buffer is dropped
/// (font-cache eviction / per-page renderer reset) and the allocator
/// recycles its address for an unrelated font, the stale entry was returned,
/// flipping the render branch and surfacing as an intermittent
/// `ParseException [1000]` under concurrent rendering.
/// Computing it locally removes the shared mutable state entirely.
fn cmap_kinds(face: &ttf_parser::Face<'_>) -> (bool, bool) {
    (|| {
        let cmap = face.tables().cmap?;
        let mut saw_byte_indexed = false;
        let mut saw_unicode = false;
        for sub in cmap.subtables {
            use ttf_parser::PlatformId;
            match sub.platform_id {
                PlatformId::Unicode => saw_unicode = true,
                PlatformId::Windows if sub.encoding_id == 1 || sub.encoding_id == 10 => {
                    saw_unicode = true;
                },
                // §9.6.6.4: a (1,0) table and a (3,0) symbol table are both
                // read by the character code.
                PlatformId::Macintosh if sub.encoding_id == 0 => saw_byte_indexed = true,
                PlatformId::Windows if sub.encoding_id == 0 => saw_byte_indexed = true,
                _ => {},
            }
        }
        Some((saw_byte_indexed && !saw_unicode, saw_unicode))
    })()
    .unwrap_or((false, false))
}

/// Resolve a single PDF content byte to a GID by consulting the font's
/// own cmap subtables. Prefers a byte-indexed (Macintosh Roman) subtable
/// when present; falls back to ttf-parser's default Unicode resolution
/// for ASCII-range bytes if no byte-indexed subtable exists.
fn cmap_byte_to_gid(face: &ttf_parser::Face, byte: u8) -> Option<u16> {
    if let Some(cmap) = face.tables().cmap {
        for sub in cmap.subtables {
            use ttf_parser::PlatformId;
            if matches!(sub.platform_id, PlatformId::Macintosh) && sub.encoding_id == 0 {
                if let Some(gid) = sub.glyph_index(byte as u32) {
                    return Some(gid.0);
                }
            }
        }
    }
    face.glyph_index(byte as char).map(|g| g.0)
}

/// Process-wide cache for the system font database.
///
/// `fontdb::Database::load_system_fonts()` walks every font directory on
/// the host and parses each face it finds, which typically takes several
/// seconds on first call. Before this cache was introduced, every
/// `TextRasterizer::new()` (and therefore every `PageRenderer::new()`)
/// paid that cost, and callers who constructed a fresh `PageRenderer`
/// per page — which is the obvious first-draft usage from the Python /
/// CLI surface — hit the scan once per page. A cold-cache ORAFOL 5400
/// render took ~4.1 s on a warm machine for a single page because of
/// this.
///
/// Switching to a process-wide `OnceLock<Arc<fontdb::Database>>` loads
/// the database exactly once per process, and every subsequent
/// `TextRasterizer` constructor takes a cheap `Arc::clone`. Wrapping
/// in `Arc` is important so that the cache is still cheaply shareable
/// across `TextRasterizer` instances in different rendering contexts
/// without re-copying the full parsed font metadata. Callers that want
/// a private / modified database can still construct one by hand and
/// bypass this cache via `TextRasterizer::with_fontdb()`.
static SYSTEM_FONTDB: std::sync::OnceLock<std::sync::Arc<fontdb::Database>> =
    std::sync::OnceLock::new();

/// One of the three text families of the standard 14 fonts (ISO 32000-1:2008
/// §9.6.2.2), which a reader is expected to know by name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StandardFamily {
    Times,
    Helvetica,
    Courier,
    Symbol,
    ZapfDingbats,
}

impl StandardFamily {
    /// Installed families with the same metrics, so a substitute keeps the
    /// document's line breaks. The groups are fontconfig's
    /// `30-metric-aliases.conf` — the PostScript name, its TrueType
    /// equivalent, and the free clones of both — and not this crate's
    /// opinion of what looks alike.
    fn metric_compatible(self) -> &'static [&'static str] {
        match self {
            Self::Times => &[
                "Times",
                "Times New Roman",
                "Nimbus Roman",
                "TeX Gyre Termes",
                "Liberation Serif",
                "Tinos",
            ],
            Self::Helvetica => &[
                "Helvetica",
                "Arial",
                "Nimbus Sans",
                "TeX Gyre Heros",
                "Liberation Sans",
                "Arimo",
            ],
            Self::Courier => &[
                "Courier",
                "Courier New",
                "Nimbus Mono PS",
                "TeX Gyre Cursor",
                "Liberation Mono",
                "Cousine",
            ],
            // §9.6.2.2's two symbolic standard fonts. Their glyphs are
            // reached by Unicode through the stand-in's cmap — Annex D.5 and
            // D.6 give every glyph its character — so a face that merely has
            // the code points (a generic sans) would draw them too, but in
            // the wrong metrics and the wrong design; the URW faces are the
            // metric-compatible ones.
            Self::Symbol => &["Symbol", "Standard Symbols PS", "Standard Symbols L"],
            Self::ZapfDingbats => &["ZapfDingbats", "ITC Zapf Dingbats", "D050000L", "Dingbats"],
        }
    }
}

/// Whether a non-embedded font is drawn by its codes rather than its
/// characters: Symbol and ZapfDingbats, the two symbolic standard fonts, whose
/// stand-ins (Standard Symbols PS, D050000L) carry their glyphs under the
/// fonts' built-in codes (§9.6.2.2, Annexes D.5 and D.6).
fn draws_by_built_in_code(base_font: &str) -> bool {
    let clean = base_font
        .split_once('+')
        .map_or(base_font, |(_, rest)| rest);
    matches!(
        standard_family_group(clean),
        Some(StandardFamily::Symbol | StandardFamily::ZapfDingbats)
    )
}

/// Whether a symbolic stand-in face keys its glyphs by the built-in codes:
/// it has a glyph at the code a check mark (`4`, ZapfDingbats) or an alpha
/// (`a`, Symbol) is drawn at, and none for the character itself.
fn keys_symbols_by_code(face: &ttf_parser::Face<'_>) -> bool {
    let has = |c: char| face.glyph_index(c).is_some_and(|g| g.0 != 0);
    (has('4') && !has('\u{2714}')) || (has('a') && !has('\u{03B1}') && !has('\u{2714}'))
}

/// The standard family a font name denotes, if any.
///
/// The name is reduced to its family: the subset tag is already gone, a
/// TrueType style suffix (`Arial,Bold`), a PostScript one (`Times-BoldItalic`)
/// and the `MT` / `PS` / `PSMT` vendor tails (`ArialMT`, `TimesNewRomanPSMT`)
/// are dropped, and spaces are ignored. `Times`, `TimesNewRoman` and
/// `Times-Roman` are one family; so are `Arial` and `Helvetica`, and
/// `Courier` and `CourierNew` — the equivalences fontconfig's metric aliases
/// and pdf.js's standard font map both encode.
fn standard_family_group(clean_name: &str) -> Option<StandardFamily> {
    let family = clean_name.split([',', '-']).next().unwrap_or(clean_name);
    let mut key: String = family
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    for tail in ["psmt", "mt", "ps"] {
        if let Some(stripped) = key.strip_suffix(tail) {
            key = stripped.to_string();
            break;
        }
    }
    match key.as_str() {
        "times" | "timesroman" | "timesnewroman" => Some(StandardFamily::Times),
        "helvetica" | "arial" => Some(StandardFamily::Helvetica),
        "courier" | "couriernew" => Some(StandardFamily::Courier),
        "symbol" => Some(StandardFamily::Symbol),
        "zapfdingbats" | "dingbats" => Some(StandardFamily::ZapfDingbats),
        _ => None,
    }
}

/// The installed faces that cover a CJK character collection (Table 118's
/// Adobe-GB1, Adobe-CNS1, Adobe-Japan1 and Adobe-Korea1), as `(sans, serif)`
/// candidate lists; `None` for a collection that is not one of the four
/// (Identity, or a private ordering), which says nothing about script.
fn character_collection_faces(
    ordering: &str,
) -> Option<(&'static [&'static str], &'static [&'static str])> {
    match ordering {
        "GB1" => Some((
            &[
                "Noto Sans CJK SC",
                "WenQuanYi Micro Hei",
                "Droid Sans Fallback",
            ],
            &["Noto Serif CJK SC", "AR PL UMing CN"],
        )),
        "CNS1" => Some((
            &["Noto Sans CJK TC", "Droid Sans Fallback"],
            &["Noto Serif CJK TC", "AR PL UMing TW"],
        )),
        "Japan1" => Some((
            &[
                "Noto Sans CJK JP",
                "IPAexGothic",
                "IPAGothic",
                "TakaoPGothic",
            ],
            &[
                "Noto Serif CJK JP",
                "IPAexMincho",
                "IPAMincho",
                "TakaoPMincho",
            ],
        )),
        "Korea1" | "KR" => Some((
            &["Noto Sans CJK KR", "NanumGothic", "UnDotum"],
            &["Noto Serif CJK KR", "NanumMyeongjo", "UnBatang"],
        )),
        _ => None,
    }
}

/// The generic families to try when no named face is found, from Table 332's
/// GenericFontFamily derivation (`docs/spec/pdf.md`:37446): Monospace "if the
/// FixedPitch flag is set", Cursive "if the Script flag is set and the
/// FixedPitch flag is not", Serif "if the Serif flag is set", SansSerif "if
/// the FixedPitch, Script and Serif flags are all not set". The serif/sans
/// pair is ordered by [`generic_family_order`], which keeps a Symbolic font's
/// silence from reading as "sans".
///
/// fontdb resolves a generic family to a configured name (`Times New Roman`,
/// `Arial`, `Courier New`, `Comic Sans MS` by default) that a Linux host
/// rarely has, so each class is followed by the free faces that stand in for
/// it, and the other classes come last so some face is always found.
fn generic_font_families(flags: Option<i32>) -> Vec<fontdb::Family<'static>> {
    const FIXED_PITCH_BIT: i32 = 1 << 0; // Table 123 bit position 1
    const SCRIPT_BIT: i32 = 1 << 3; // Table 123 bit position 4
    let f = flags.unwrap_or(0);
    let serif_first =
        matches!(generic_family_order(serif_flag_from_flags(flags)), [fontdb::Family::Serif, _]);
    let serif = [
        fontdb::Family::Serif,
        fontdb::Family::Name("Liberation Serif"),
        fontdb::Family::Name("DejaVu Serif"),
        fontdb::Family::Name("Noto Serif"),
        fontdb::Family::Name("FreeSerif"),
    ];
    let sans = [
        fontdb::Family::SansSerif,
        fontdb::Family::Name("Liberation Sans"),
        fontdb::Family::Name("DejaVu Sans"),
        fontdb::Family::Name("Noto Sans"),
        fontdb::Family::Name("FreeSans"),
    ];
    let mono = [
        fontdb::Family::Monospace,
        fontdb::Family::Name("Liberation Mono"),
        fontdb::Family::Name("DejaVu Sans Mono"),
        fontdb::Family::Name("Noto Sans Mono"),
        fontdb::Family::Name("FreeMono"),
    ];
    let mut out = Vec::new();
    if f & FIXED_PITCH_BIT != 0 {
        out.extend(mono);
    } else if f & SCRIPT_BIT != 0 {
        out.push(fontdb::Family::Cursive);
    }
    if serif_first {
        out.extend(serif);
        out.extend(sans);
    } else {
        out.extend(sans);
        out.extend(serif);
    }
    if f & FIXED_PITCH_BIT == 0 {
        out.extend(mono);
    }
    out
}

/// The order to try the generic font families in when no named face matches.
///
/// ISO 32000-1:2008 §9.8.2, Table 123 (`docs/spec/pdf.md:19454`): bit position
/// **2** of the descriptor's `/Flags` is Serif — "Glyphs have serifs, which are
/// short strokes drawn at an angle on the top and bottom of glyph stems. (*Sans
/// serif* fonts do not have serifs.)". Bit positions in that table are 1-based,
/// so the mask is `1 << 1`.
///
/// The list used to be `[Serif, SansSerif]` unconditionally, so every
/// non-embedded font whose name matched nothing fell to a serif face — which is
/// why body text the reference engines set in sans came out serif on six
/// unrelated documents. Nothing was lost, the metrics were right, but the
/// consistency across unrelated files is the tell: the choice was being made by
/// the wrong criterion rather than getting unlucky.
///
/// `None` means there is no evidence: the font has no descriptor, none with
/// `/Flags`, or a `/Flags` whose Serif bit is clear on a font that is not
/// classified against the standard Latin set. The previous order stands there —
/// see [`serif_flag_from_flags`] for why the third case belongs with the other
/// two.
fn generic_family_order(serif_flag: Option<bool>) -> [fontdb::Family<'static>; 2] {
    match serif_flag {
        Some(false) => [fontdb::Family::SansSerif, fontdb::Family::Serif],
        _ => [fontdb::Family::Serif, fontdb::Family::SansSerif],
    }
}

/// Table 123 bit position 2, the Serif flag, read from a descriptor's `/Flags`.
///
/// Bit positions in that table are 1-based, so bit 2 is `1 << 1`. Getting this
/// off by one is the mistake ForceBold carried — bit position 19 is `1 << 18`,
/// not `1 << 19` — so the mask is spelled as a shift with the position in the
/// comment rather than as a bare hex literal, which is what made the two
/// indistinguishable there.
///
/// ## A clear Serif bit is only evidence on a **Nonsymbolic** font
///
/// Table 123 makes Symbolic (bit 3) and Nonsymbolic (bit 6) mutually
/// exclusive, and the shape flags — Serif, Script, AllCap, SmallCap — describe
/// a font classified against the standard Latin set. A producer that marks a
/// font Symbolic is saying its glyphs are *outside* that set, and in practice
/// it then sets no shape flags at all: the whole word is `4`.
///
/// Reading that `0` as "sans" is reading a producer's silence as an answer.
/// TeX-produced papers commonly set `/Flags 4` on a Times-clone face,
/// unambiguously serif, and every one of them fell to a sans face.
///
/// So `Some(false)` is returned only where the font is classified against the
/// standard set and the producer still declined the Serif bit. That is the
/// population this rule was written for, and it keeps it.
fn serif_flag_from_flags(flags: Option<i32>) -> Option<bool> {
    const SERIF_BIT: i32 = 1 << 1; // Table 123 bit position 2
    const NONSYMBOLIC_BIT: i32 = 1 << 5; // Table 123 bit position 6
    let f = flags?;
    if (f & SERIF_BIT) != 0 {
        return Some(true);
    }
    // Clear Serif bit: an answer only if the font is classified at all.
    ((f & NONSYMBOLIC_BIT) != 0).then_some(false)
}

/// The family name the built-in stand-ins have in a font database: not that of
/// an installed font, so nothing asks for them but the search that found no
/// other face.
const STAND_IN_FAMILY: &str = "pdf_oxide stand-in";

/// Adds the built-in sans serif to `db`, regular and bold. The standard 14
/// fonts or suitable substitutes for them shall be available to a reader
/// (ISO 32000-1:2008 §9.6.2.2), also on a host with no fonts installed.
pub(crate) fn add_stand_ins(db: &mut fontdb::Database) {
    use crate::fonts::bundled::{DEJAVU_SANS, DEJAVU_SANS_BOLD};
    for (program, weight) in [
        (DEJAVU_SANS, fontdb::Weight::NORMAL),
        (DEJAVU_SANS_BOLD, fontdb::Weight::BOLD),
    ] {
        db.push_face_info(fontdb::FaceInfo {
            id: fontdb::ID::dummy(),
            source: fontdb::Source::Binary(std::sync::Arc::new(program)),
            index: 0,
            families: vec![(STAND_IN_FAMILY.to_string(), fontdb::Language::English_UnitedStates)],
            post_script_name: String::new(),
            style: fontdb::Style::Normal,
            weight,
            stretch: fontdb::Stretch::Normal,
            monospaced: false,
        });
    }
}

/// Whether the face `id` of `db` is a built-in stand-in ([`add_stand_ins`]).
fn is_stand_in(db: &fontdb::Database, id: fontdb::ID) -> bool {
    db.face(id).is_some_and(|face| {
        face.families
            .iter()
            .any(|(name, _)| name == STAND_IN_FAMILY)
    })
}

fn system_fontdb() -> std::sync::Arc<fontdb::Database> {
    SYSTEM_FONTDB
        .get_or_init(|| {
            let mut db = fontdb::Database::new();
            db.load_system_fonts();
            add_stand_ins(&mut db);
            // Guarantee a CJK-covering face exists no matter which fonts the
            // host has installed. Registered under its real family name
            // ("Droid Sans Fallback"), so the existing fallback resolver only
            // reaches it as a last resort — after any system CJK font (Noto
            // Sans/Serif CJK, SimSun, …). Without this, a composite (Type 0)
            // font that references a glyph collection but embeds no outlines
            // renders blank on CJK-fontless hosts. ISO 32000-2 §9.7.5.2: a
            // processor shall support the Adobe predefined character
            // collections even when the PDF embeds no outlines for them.
            #[cfg(feature = "cjk-render-fallback")]
            db.load_font_data(
                crate::fonts::form_fallback::font_bytes(crate::fonts::form_fallback::Fallback::Cjk)
                    .to_vec(),
            );
            std::sync::Arc::new(db)
        })
        .clone()
}

/// Process-wide cache mapping a system face's fontdb::ID → (font bytes, face
/// index), bounded by [`FONT_BYTES_CACHE_MAX_BYTES`].
///
/// Without this cache, `load_font_data` calls `with_face_data(...to_vec())`
/// which clones the entire font binary (often 300–500 KB for Liberation Serif
/// or Times New Roman) on every `render_text` call. A two-page text PDF can
/// trigger hundreds of such clones per render pass. This cache reduces each
/// subsequent access to a cheap `Arc::clone`.
static FONT_BYTES_CACHE: std::sync::OnceLock<
    std::sync::Mutex<crate::cache::BoundedEntryCache<fontdb::ID, (Arc<Vec<u8>>, u32)>>,
> = std::sync::OnceLock::new();

/// The bytes of the system faces kept at once, oldest evicted first.
const FONT_BYTES_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// The bytes and face index of face `id` in `db`.
///
/// Only the process-wide system database's faces are cached: a face ID is a
/// position in its own database, so the same ID names another font in a
/// database a caller supplies (`TextRasterizer::with_fontdb`), and a cache
/// keyed by ID alone served one database's bytes for the other's face. The
/// system database lives for the process, so its IDs stay its own.
fn cached_font_bytes(id: fontdb::ID, db: &fontdb::Database) -> Option<(Arc<Vec<u8>>, u32)> {
    let read = || {
        let mut result: Option<(Arc<Vec<u8>>, u32)> = None;
        db.with_face_data(id, |data, index| {
            result = Some((Arc::new(data.to_vec()), index));
        });
        result
    };
    if !is_system_fontdb(db) {
        return read();
    }
    let cache = FONT_BYTES_CACHE.get_or_init(|| {
        std::sync::Mutex::new(crate::cache::BoundedEntryCache::with_byte_budget(
            4096,
            FONT_BYTES_CACHE_MAX_BYTES,
            |entry: &(Arc<Vec<u8>>, u32)| entry.0.len(),
        ))
    });
    if let Some(entry) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&id) {
        return Some(entry.clone());
    }
    let result = read();
    if let Some(ref entry) = result {
        cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, entry.clone());
    }
    result
}

/// Parsed font faces cached by fontdb ID.
///
/// The shaping font holds its bytes through a shared reference count and
/// caches the shaping tables it derives, so each render builds only a cheap
/// `ShaperFont` from it. `ttf_parser::Face` borrows the backing bytes: it is
/// kept with a self-referential pattern (the Arc keeps the bytes alive) and an
/// unsafe 'static transmute, so the faces can sit in a process-wide cache and
/// serve hundreds of render_text calls for the same font.
///
/// # Safety
/// The `ttf_face` field borrows `_data`'s heap allocation (not the Arc
/// pointer itself, so no double-free on Arc drop). It is only ever accessed
/// while `_data` is alive — i.e., while this struct exists. Because the struct
/// is behind `Arc`, it lives at least as long as any caller that holds a clone
/// of that Arc.
struct CachedFace {
    _data: Arc<Vec<u8>>,
    font: harfrust::Font,
    ttf_face: ttf_parser::Face<'static>,
    pub units_per_em: f32,
    outlines: OutlineCache,
    plans: ShapePlans,
}

/// The shaping plans of one face, each made the first time a run of its
/// script is shaped and used for every later one. Choosing a face's lookups
/// takes longer than shaping a short string with them.
///
/// Every run of the renderer asks for the same features, so there is a plan
/// for each script and language; one past [`ShapePlans::MOST`] is made for its
/// run and not kept.
#[derive(Default)]
struct ShapePlans(std::sync::RwLock<Vec<Arc<harfrust::ShapePlan>>>);

impl ShapePlans {
    const MOST: usize = 16;

    /// The plan to shape `buffer` in `font` with `features`.
    fn plan(
        &self,
        font: &harfrust::Font,
        buffer: &harfrust::Buffer,
        features: &[harfrust::Feature],
    ) -> Arc<harfrust::ShapePlan> {
        let key = harfrust::ShapePlanKey::new(font, buffer.script(), buffer.direction())
            .language(buffer.language())
            .features(features);
        let find = |plans: &[Arc<harfrust::ShapePlan>]| {
            plans.iter().find(|plan| key.matches(plan)).map(Arc::clone)
        };
        if let Some(plan) = find(&self.0.read().unwrap_or_else(|e| e.into_inner())) {
            return plan;
        }
        let made = Arc::new(shape_plan(font, buffer, features));
        let mut plans = self.0.write().unwrap_or_else(|e| e.into_inner());
        if plans.len() < Self::MOST && find(&plans).is_none() {
            plans.push(Arc::clone(&made));
        }
        made
    }
}

/// A new plan to shape `buffer` in `font` with `features`.
fn shape_plan(
    font: &harfrust::Font,
    buffer: &harfrust::Buffer,
    features: &[harfrust::Feature],
) -> harfrust::ShapePlan {
    crate::work::add(crate::work::Work::ShapePlansBuilt, 1);
    harfrust::ShapePlan::new(font, buffer.direction(), buffer.script(), buffer.language(), features)
}

/// The outline of each glyph of one face in font units, built the first
/// time the glyph is drawn and shared by every later show of it: drawing
/// only transforms it.
///
/// Outlines are kept while their bytes stay within
/// [`GLYPH_OUTLINES_MAX_BYTES`](crate::fonts::font_dict::GLYPH_OUTLINES_MAX_BYTES);
/// a glyph past it is outlined for its show and not kept.
#[derive(Default)]
struct OutlineCache {
    outlines: std::sync::RwLock<HashMap<u16, (bool, Option<Arc<tiny_skia::Path>>)>>,
    bytes: crate::fonts::font_dict::OutlineBytes,
}

impl OutlineCache {
    /// Whether `face` has an outline for `gid`, and its path when the
    /// outline is not empty.
    fn outline(
        &self,
        face: &ttf_parser::Face<'_>,
        gid: u16,
    ) -> (bool, Option<Arc<tiny_skia::Path>>) {
        if let Some(hit) = self
            .outlines
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&gid)
        {
            return hit.clone();
        }
        let built = build_outline(face, gid);
        let bytes = 64
            + built
                .1
                .as_ref()
                .map_or(0, |p| std::mem::size_of_val(p.points()) + p.verbs().len());
        if !self.bytes.take(bytes) {
            return built;
        }
        self.outlines
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(gid)
            .or_insert(built)
            .clone()
    }
}

/// Build `gid`'s outline from `face`.
fn build_outline(face: &ttf_parser::Face<'_>, gid: u16) -> (bool, Option<Arc<tiny_skia::Path>>) {
    let mut pb = PathBuilder::new();
    // Outlined once: `outline_glyph` appends to the builder, so calling it
    // twice would draw the glyph twice.
    let outlined = face
        .outline_glyph_counted(ttf_parser::GlyphId(gid), &mut SkiaOutlineBuilder(&mut pb))
        .is_some();
    (
        outlined,
        if outlined {
            pb.finish().map(Arc::new)
        } else {
            None
        },
    )
}

/// `gid`'s outline from `cache` when the face has one, else built afresh.
fn glyph_outline(
    cache: Option<&OutlineCache>,
    face: &ttf_parser::Face<'_>,
    gid: u16,
) -> (bool, Option<Arc<tiny_skia::Path>>) {
    match cache {
        Some(cache) => cache.outline(face, gid),
        None => build_outline(face, gid),
    }
}

/// A font's embedded sfnt program read once for the font (§9.9) and shared
/// by every text run drawn with it: the outline face, how its `cmap` is
/// indexed, the shaping font (made when a run first shapes), and its glyph
/// outlines. Kept on the font ([`crate::fonts::FontInfo::embedded_render_face`]),
/// so it is keyed by the font itself, never by where its bytes live.
///
/// # Safety
/// `ttf_face` borrows the heap bytes `_data` holds, as in [`CachedFace`];
/// `_data` is declared last so it is dropped after the face. While the
/// struct holds its clone of the `Arc`, no one owns the bytes uniquely, so
/// they cannot be changed in place.
struct EmbeddedFace {
    ttf_face: ttf_parser::Face<'static>,
    units_per_em: f32,
    byte_indexed: bool,
    has_unicode: bool,
    font: std::sync::OnceLock<Option<harfrust::Font>>,
    outlines: OutlineCache,
    plans: ShapePlans,
    _data: Arc<Vec<u8>>,
}

// Every field is shared between threads in its own right; held to that here
// rather than declared with an `unsafe impl` that would hide a later field
// that is not.
const _: () = {
    const fn shared_between_threads<T: Send + Sync>() {}
    shared_between_threads::<EmbeddedFace>();
};

impl EmbeddedFace {
    fn new(data: Arc<Vec<u8>>) -> Option<Self> {
        let ttf_face: ttf_parser::Face<'_> = parse_render_face(&data, 0).ok()?;
        let (byte_indexed, has_unicode) = cmap_kinds(&ttf_face);
        let units_per_em = ttf_face.units_per_em() as f32;
        // SAFETY: see the struct: `_data` keeps the borrowed bytes alive.
        let ttf_face: ttf_parser::Face<'static> = unsafe { std::mem::transmute(ttf_face) };
        Some(Self {
            ttf_face,
            units_per_em,
            byte_indexed,
            has_unicode,
            font: std::sync::OnceLock::new(),
            outlines: OutlineCache::default(),
            plans: ShapePlans::default(),
            _data: data,
        })
    }

    /// The shaping font of the program, made the first time it is asked.
    fn shaping_font(&self) -> Option<&harfrust::Font> {
        self.font
            .get_or_init(|| {
                crate::work::add(crate::work::Work::ShaperFontsBuilt, 1);
                crate::writer::font_shaping::sfnt_font(&self._data, 0)
            })
            .as_ref()
    }

    /// The face of `info`'s embedded program, when `data` (face `index`) is
    /// that program.
    fn of(info: &crate::fonts::FontInfo, data: &Arc<Vec<u8>>, index: u32) -> Option<Arc<Self>> {
        let own = info
            .embedded_font_data
            .as_ref()
            .is_some_and(|d| Arc::ptr_eq(d, data));
        if index != 0 || !own {
            return None;
        }
        info.embedded_render_face(|d| Self::new(Arc::clone(d)))
    }
}

// SAFETY: ttf_parser::Face only borrows immutable bytes, which `_data` keeps
// alive. The shaping font is shared between threads in its own right, which
// the assertion below holds the shaper to, so this impl covers the face only.
unsafe impl Send for CachedFace {}
unsafe impl Sync for CachedFace {}
const _: () = {
    const fn shared_between_threads<T: Send + Sync>() {}
    shared_between_threads::<harfrust::Font>();
};

impl CachedFace {
    fn new(data: Arc<Vec<u8>>, index: u32) -> Option<Self> {
        crate::work::add(crate::work::Work::ShaperFontsBuilt, 1);
        let font = crate::writer::font_shaping::sfnt_font(&data, index)?;
        let ttf_face: ttf_parser::Face<'_> = parse_render_face(&data, index).ok()?;
        let units_per_em = ttf_face.units_per_em() as f32;
        // SAFETY: ttf_face borrows the data slice. We store an Arc to that
        // data in `_data`, ensuring the bytes stay alive for this struct's
        // lifetime.
        let ttf_face: ttf_parser::Face<'static> = unsafe { std::mem::transmute(ttf_face) };
        Some(CachedFace {
            _data: data,
            font,
            ttf_face,
            units_per_em,
            outlines: OutlineCache::default(),
            plans: ShapePlans::default(),
        })
    }
}

static FACE_CACHE: std::sync::OnceLock<
    std::sync::Mutex<crate::cache::BoundedEntryCache<(fontdb::ID, u32), Arc<CachedFace>>>,
> = std::sync::OnceLock::new();

/// Whether `db` is the process-wide system font database, the one whose face
/// IDs the process-wide caches are keyed by.
fn is_system_fontdb(db: &fontdb::Database) -> bool {
    SYSTEM_FONTDB
        .get()
        .is_some_and(|system| std::ptr::eq(system.as_ref(), db))
}

/// The parsed face `id` of `db`, built from `data`. Only system faces are
/// cached (see [`cached_font_bytes`]), within the same byte budget as their
/// bytes: each entry keeps its font's bytes alive.
fn cached_face(
    id: fontdb::ID,
    db: &fontdb::Database,
    data: Arc<Vec<u8>>,
    index: u32,
) -> Option<Arc<CachedFace>> {
    if !is_system_fontdb(db) {
        return CachedFace::new(data, index).map(Arc::new);
    }
    let cache = FACE_CACHE.get_or_init(|| {
        std::sync::Mutex::new(crate::cache::BoundedEntryCache::with_byte_budget(
            4096,
            FONT_BYTES_CACHE_MAX_BYTES,
            // The face's bytes and its outline cache at its cap.
            |face: &Arc<CachedFace>| {
                face._data.len() + crate::fonts::font_dict::GLYPH_OUTLINES_MAX_BYTES
            },
        ))
    });
    if let Some(entry) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(id, index))
    {
        return Some(entry.clone());
    }
    let arc = Arc::new(CachedFace::new(data, index)?);
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert((id, index), arc.clone());
    Some(arc)
}

/// Process-wide CJK fallback font — loaded once per process, shared by all
/// TextRasterizer instances.
///
/// Before this cache, every glyph that fell through to the CJK path called
/// `load_cjk_fallback()`, which iterated 7+ fontdb queries and cloned a
/// 10–20 MB Noto CJK binary. Now that work is done exactly once.
static CJK_FALLBACK: std::sync::OnceLock<Option<(fontdb::ID, Arc<Vec<u8>>, u32)>> =
    std::sync::OnceLock::new();

/// The CJK fallback face of `db`: process-wide for the system database,
/// looked up afresh in any other, since a face ID names a different font in
/// each database and the bytes cached for one must not reach the other.
fn get_cjk_fallback_cached(db: &fontdb::Database) -> Option<(fontdb::ID, Arc<Vec<u8>>, u32)> {
    if !is_system_fontdb(db) {
        return find_cjk_fallback(db);
    }
    CJK_FALLBACK
        .get_or_init(|| find_cjk_fallback(db))
        .as_ref()
        .map(|(id, arc, idx)| (*id, Arc::clone(arc), *idx))
}

/// The first CJK-covering face `db` has, by preference, else its sans serif.
fn find_cjk_fallback(db: &fontdb::Database) -> Option<(fontdb::ID, Arc<Vec<u8>>, u32)> {
    let prioritized_variants = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "Droid Sans Fallback",
        "SimSun",
        "WenQuanYi Micro Hei",
        "Noto Sans CJK JP",
        "Noto Serif CJK JP",
    ];
    for variant in prioritized_variants {
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(variant)],
            weight: fontdb::Weight::NORMAL,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = db.query(&query) {
            if let Some((arc, idx)) = cached_font_bytes(id, db) {
                log::debug!(
                    "CJK fallback: matched '{}', idx={}, size={} bytes",
                    variant,
                    idx,
                    arc.len()
                );
                return Some((id, arc, idx));
            }
        }
    }
    let query = fontdb::Query {
        families: &[fontdb::Family::SansSerif],
        weight: fontdb::Weight::NORMAL,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    };
    if let Some(id) = db.query(&query) {
        if let Some((arc, idx)) = cached_font_bytes(id, db) {
            return Some((id, arc, idx));
        }
    }
    None
}

/// Process-wide cache for the bundled Droid Sans Fallback face used by the
/// page-render substitution path (ISO 32000-2 §9.7.5.2 — predefined CIDFont
/// glyph supply).
///
/// Gated on `cjk-render-fallback`; when the feature is off the constant is
/// not compiled in and substitution falls through to the existing
/// system-font path. Cached once per process so we don't re-parse the 3.4 MB
/// font on every glyph paint.
#[cfg(feature = "cjk-render-fallback")]
static RENDER_CJK_FALLBACK_FACE: std::sync::OnceLock<Option<Arc<CachedFace>>> =
    std::sync::OnceLock::new();

#[cfg(feature = "cjk-render-fallback")]
fn render_cjk_fallback_face() -> Option<Arc<CachedFace>> {
    RENDER_CJK_FALLBACK_FACE
        .get_or_init(|| {
            let bytes: &'static [u8] = crate::fonts::form_fallback::render_cjk_fallback_bytes();
            // `CachedFace::new` takes `Arc<Vec<u8>>`. The bundled font is
            // `'static` data baked into the binary by `include_bytes!`;
            // copying it into a `Vec<u8>` once at first use is acceptable
            // because it happens at most once per process. After that the
            // `Arc<CachedFace>` is shared via the `OnceLock`.
            CachedFace::new(Arc::new(bytes.to_vec()), 0).map(Arc::new)
        })
        .clone()
}

/// Glyphs that painted nothing while the cursor advanced, tallied for one
/// text run.
///
/// A dropped glyph is indistinguishable from real whitespace downstream: OCR
/// transcribes the gap-filled render faithfully and the loss reaches a search
/// index unnoticed. One warning per font per page names the first
/// offending code and glyph id and how many followed in the run that
/// triggered it — enough to identify a broken font without a log line per
/// glyph.
#[derive(Default)]
struct GlyphDropTally {
    count: usize,
    first: Option<(&'static str, u32, u16)>,
}

/// Whether a run is one for which "painted nothing" is the *expected* outcome,
/// so a drop tally would be a false positive.
///
/// `outline_glyph` returns `None` for an **empty** glyph as well as a missing
/// one, so the tally cannot by itself tell "the font gave us nothing" from
/// "the font says paint nothing". Two populations are legitimately the latter:
///
/// - Invisible text, ISO 32000-1:2008 §9.3.6 render modes 3 and 7 — an OCR
///   text layer sitting under a scanned page image, which is meant to be
///   searchable and not drawn.
/// - The glyphless fonts those OCR tools emit. Tesseract and ocrmypdf ship a
///   synthetic font — conventionally named with GLYPHLESS — mapping every CID
///   to a non-zero glyph id with an empty outline and a correct /ToUnicode.
///   Every such page rendered and extracted perfectly and still reported one
///   warning per page claiming invisible data loss.
///
/// These are exactly the signals `src/extractors/text.rs` already gates on for
/// the same population; the diagnostic gated on neither. A diagnostic that
/// fires on the healthy common case trains callers to ignore the channel.
/// Whether `font` is a non-embedded CIDFont whose codes identify no glyph:
/// Identity-ordered (or with no /CIDSystemInfo), with no /ToUnicode, no
/// predefined-collection substitute, and no font descriptor (Table 117
/// requires one), so nothing names a face whose
/// glyph ids the CIDs could select. A described font naming a standard face
/// (Arial, Times New Roman) is drawn by glyph id in its metric-compatible
/// substitute, as other readers draw it.
fn cids_name_no_characters(font: &crate::fonts::FontInfo) -> bool {
    font.subtype == "Type0"
        && font.embedded_font_data.is_none()
        && !font.cid_font_described
        && font.to_unicode.is_none()
        && font.cjk_substitution.is_none()
        && font
            .cid_system_info
            .as_ref()
            .is_none_or(|info| info.ordering == "Identity")
}

fn drop_tally_is_expected(gs: &GraphicsState, base_font: &str) -> bool {
    gs.render_mode == 3 || gs.render_mode == 7 || base_font.to_uppercase().contains("GLYPHLESS")
}

impl GlyphDropTally {
    fn record(&mut self, reason: &'static str, char_code: u32, gid: u16) {
        self.count += 1;
        self.first.get_or_insert((reason, char_code, gid));
    }

    /// The structured warning for this run, or `None` when nothing dropped.
    fn warning(&self, font_name: &str) -> Option<crate::extractors::warnings::Warning> {
        let (reason, char_code, gid) = self.first?;
        Some(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::GlyphDropped,
            page: None,
            message: format!(
                "font '{font_name}' painted nothing for {} glyph(s) while advancing the cursor; \
                 first was code 0x{char_code:X} (glyph {gid}): {reason}. The page renders with \
                 a gap that reads as whitespace downstream.",
                self.count
            ),
            spec_section: None,
        })
    }

    fn report(&self, font_name: &str, rasterizer: &TextRasterizer) {
        let Some(warning) = self.warning(font_name) else {
            return;
        };
        if !rasterizer.first_report_for(font_name) {
            return;
        }
        log::warn!(target: "pdf_oxide::fonts", "{}", warning.message);
        crate::extractors::warnings::push_global_warning(warning);
    }
}

/// Rasterizer for PDF text operations.
pub struct TextRasterizer {
    /// Font database for system font fallback.
    ///
    /// Shared across rasterizers via a process-wide `OnceLock` cache so
    /// we don't re-scan the system font directories on every new
    /// `PageRenderer`. See the `SYSTEM_FONTDB` docstring for the
    /// measurement that motivated the switch.
    fontdb: std::sync::Arc<fontdb::Database>,

    /// Fonts already named in a glyph-drop warning on the current page.
    ///
    /// Page-scoped like `PageRenderer::k_zero_warning_emitted`: the renderer
    /// clears it at the start of every page via `reset_page_warnings`, so bulk
    /// ingestion warns on every page a broken font paints. Reporting is per
    /// text run, and the global sink is never drained by render-only callers,
    /// so a broken font would otherwise push one warning per Tj/TJ element
    /// (asked for once per font).
    warned_fonts: std::sync::Mutex<std::collections::HashSet<String>>,

    /// Substitute faces already searched for, keyed by the PDF font name,
    /// its `/Flags` and its character collection — the three inputs of
    /// [`Self::load_font_data`]. The database is fixed for the life of the
    /// rasteriser, so the answer is too; without this every `Tj` in a
    /// non-embedded face walked the candidate list again, each candidate a
    /// query over every installed face. `None` records a name no
    /// face was found for so it is not searched for again either.
    substitute_faces: std::sync::Mutex<
        std::collections::HashMap<
            (String, Option<i32>, Option<String>),
            Option<(fontdb::ID, Arc<Vec<u8>>, u32)>,
        >,
    >,
}

/// Whether a font's own name is a Simplified Chinese family: `GB2312`, or
/// `KaiTi`, `SimSun`, `SimHei`, `FangSong` (and their CJK and mojibake
/// spellings). `Identity` is an encoding (`Identity-H`, ISO 32000-1 §9.7.5.2)
/// and `F1` a resource name; neither names a script.
fn names_a_simplified_chinese_face(clean_name: &str) -> bool {
    clean_name.contains("GB2312")
        || clean_name.contains("楷体")
        || clean_name.contains("æ¥·ä½") // Mojibake variant
        || clean_name.contains("宋体")
        || clean_name.contains("å®\u{008b}ä½") // Mojibake variant
        || clean_name.contains("黑体")
        || clean_name.contains("é»\u{0091}ä½") // Mojibake variant
        || clean_name.contains("FangSong")
        || clean_name.contains("SimSun")
        || clean_name.contains("SimHei")
        || clean_name.contains("KaiTi")
}

/// What is drawn for a shaped glyph of a simple TrueType font.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ByCode {
    /// The glyph the shaper chose.
    AsShaped,
    /// This glyph of the font program, found by the character code.
    Glyph(u16),
    /// Nothing: the glyph found by the code was drawn for its first character.
    AlreadyDrawn,
}

/// A glyph the shaper drew a string with.
struct ShapedGlyph {
    glyph_id: u32,
    /// Where the characters it stands for begin, in bytes of the string.
    cluster: usize,
    x_advance: i32,
    x_offset: i32,
    y_offset: i32,
}

/// The most characters shaped at once. A font may have the shaper make 256 glyphs of
/// one character, and a character that joins the cluster before it has all of that
/// cluster gone through: a string as long as the file likes is shaped in pieces.
const MAX_SHAPED_CHARS: usize = 1_024;
/// The most glyphs drawn for one of these pieces.
const MAX_GLYPHS_OF_A_PIECE: usize = 4 * MAX_SHAPED_CHARS;

/// The next piece of `text` to shape: all of it, or as far as the last space in the second
/// half of what may be shaped at once, and all that may be where there is none.
fn piece_to_shape(text: &str) -> &str {
    let Some((end, _)) = text.char_indices().nth(MAX_SHAPED_CHARS) else {
        return text;
    };
    let half = text.floor_char_boundary(end / 2);
    match text[half..end].rfind(' ') {
        Some(space) => &text[..half + space + 1],
        None => &text[..end],
    }
}

/// The glyphs of `text` in `font`, left to right.
///
/// §9.4.3: glyphs shown by one string are positioned by the PDF widths
/// exactly as if each were shown on its own, so the font's optional
/// ligatures and kerning, which would merge or move them, are off.
/// Required substitutions (Arabic joining, `rlig`) and mark
/// positioning stay: a substitute system font needs them to draw the
/// glyphs the text names.
fn shape_text(
    font: &harfrust::Font,
    kept_plans: Option<&ShapePlans>,
    text: &str,
) -> std::result::Result<Vec<ShapedGlyph>, String> {
    const NOT_IN_PDF: [&[u8; 4]; 5] = [b"liga", b"clig", b"dlig", b"hlig", b"kern"];
    let features: Vec<harfrust::Feature> = NOT_IN_PDF
        .iter()
        .map(|t| harfrust::Feature::new(harfrust::Tag::new(t), 0, ..))
        .collect();
    // The script of a string with a Chinese character is given, for its glyphs.
    let script = text
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .then(|| harfrust::Script::from_iso15924_tag(harfrust::Tag::new(b"Hani")))
        .flatten();
    let shaper = harfrust::ShaperFont::new(font);
    let mut shaped = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let piece = piece_to_shape(&text[start..]);
        let mut buffer = harfrust::Buffer::new();
        buffer.push_str(piece);
        if script.is_some() {
            buffer.set_script(script);
        }
        buffer.set_direction(harfrust::Direction::LeftToRight);
        // What is not set yet — the script of other text, the language — so that the
        // shaper picks the rules for it.
        buffer.guess_segment_properties();
        let plan = match kept_plans {
            Some(plans) => plans.plan(font, &buffer, &features),
            None => Arc::new(shape_plan(font, &buffer, &features)),
        };
        let options = harfrust::ShapeOptions::new()
            .features(&features)
            .plan(Some(&plan));
        // The direction is set above, the one input shaping refuses to run
        // without; any other refusal is reported, not drawn around.
        harfrust::shape(&shaper, &mut buffer, options).map_err(|e| format!("{e:?}"))?;
        let (info, pos) = (buffer.glyph_infos(), buffer.glyph_positions());
        if info.len() > MAX_GLYPHS_OF_A_PIECE {
            crate::extractors::warnings::report_content_skipped(format!(
                "a font makes {} glyphs of a part of a text; the first {MAX_GLYPHS_OF_A_PIECE} \
                 are drawn",
                info.len()
            ));
        }
        shaped.extend(
            info.iter()
                .zip(pos)
                .take(MAX_GLYPHS_OF_A_PIECE)
                .map(|(glyph, at)| ShapedGlyph {
                    glyph_id: glyph.glyph_id,
                    cluster: start + glyph.cluster as usize,
                    x_advance: at.x_advance,
                    x_offset: at.x_offset,
                    y_offset: at.y_offset,
                }),
        );
        start += piece.len();
    }
    Ok(shaped)
}

/// The glyphs of the codes the shaper found no glyph for, or not for all their
/// characters.
///
/// The shaper reads only the program's Unicode subtable. §9.6.6.4 has a code
/// that subtable does not map looked up in the (1,0) subtable next, and then by
/// its glyph name in the `post` table; the .notdef glyph is for a code none of
/// them finds. A code has one glyph, so one read as several characters is drawn
/// whole or as it was shaped, never in part.
///
/// `glyph_spans` holds, for each glyph, the first character of its cluster and
/// how many the cluster covers. The run is shaped left to right.
fn glyphs_by_code(
    info: &[ShapedGlyph],
    glyph_spans: &[(usize, usize, bool)],
    text: &str,
    char_origins: &[CharOrigin],
    glyph_of_code: impl Fn(u8) -> Option<u16>,
) -> Vec<ByCode> {
    let mut drawn = vec![ByCode::AsShaped; info.len()];
    if info.iter().all(|glyph| glyph.glyph_id != 0) {
        return drawn;
    }
    let chars: Vec<char> = text.chars().collect();
    // The glyphs of each code, and whether one of them is missing. The glyphs
    // of a cluster of several codes (a letter and its accent) are placed by
    // the shaper relative to each other: its codes keep what it chose.
    let mut codes: std::collections::BTreeMap<usize, (u32, Vec<usize>, bool)> =
        std::collections::BTreeMap::new();
    let mut undecided = std::collections::HashSet::new();
    let mut start = 0;
    while start < info.len() {
        let (first, count, _) = glyph_spans[start];
        let glyphs = info[start..]
            .iter()
            .take_while(|glyph| glyph.cluster == info[start].cluster)
            .count();
        let Some(origins) = char_origins.get(first..first + count) else {
            return vec![ByCode::AsShaped; info.len()];
        };
        if origins.iter().any(|o| o.index != origins[0].index) {
            undecided.extend(origins.iter().map(|o| o.index));
        } else {
            let entry =
                codes
                    .entry(origins[0].index)
                    .or_insert((origins[0].code, Vec::new(), false));
            entry.1.extend(start..start + glyphs);
            entry.2 |= !chars.get(first).is_some_and(|c| c.is_whitespace())
                && info[start..start + glyphs].iter().any(|g| g.glyph_id == 0);
        }
        start += glyphs;
    }
    for (index, (code, glyphs, missing)) in codes {
        if !missing || undecided.contains(&index) {
            continue;
        }
        let Some(gid) = u8::try_from(code).ok().and_then(&glyph_of_code) else {
            continue;
        };
        for (n, glyph) in glyphs.into_iter().enumerate() {
            drawn[glyph] = if n == 0 {
                ByCode::Glyph(gid)
            } else {
                ByCode::AlreadyDrawn
            };
        }
    }
    drawn
}

impl TextRasterizer {
    /// Create a new text rasterizer using the cached system font database.
    pub fn new() -> Self {
        Self {
            fontdb: system_fontdb(),
            warned_fonts: Default::default(),
            substitute_faces: Default::default(),
        }
    }

    /// Construct with a caller-supplied font database. Bypasses the
    /// process-wide cache — useful for tests or callers that need to
    /// pre-populate the database with non-system fonts. Text whose font it has
    /// no face for is drawn as boxes, unless [`add_stand_ins`] was called on it.
    #[allow(dead_code)]
    pub fn with_fontdb(fontdb: std::sync::Arc<fontdb::Database>) -> Self {
        Self {
            fontdb,
            warned_fonts: Default::default(),
            substitute_faces: Default::default(),
        }
    }

    /// Forget which fonts a glyph-drop warning has named. `PageRenderer`
    /// calls this at the start of every page, making the warning
    /// once-per-font-per-page rather than once per process.
    pub(crate) fn reset_page_warnings(&self) {
        if let Ok(mut warned) = self.warned_fonts.lock() {
            warned.clear();
        }
    }

    /// True the first time `font_name` is seen since the last
    /// `reset_page_warnings` call.
    fn first_report_for(&self, font_name: &str) -> bool {
        match self.warned_fonts.lock() {
            Ok(mut warned) => warned.insert(font_name.to_string()),
            Err(_) => false,
        }
    }

    /// Render a text string (Tj operator).
    /// Returns the total horizontal advance in PDF points.
    ///
    /// `color_override` carries the resolution-pipeline output: the
    /// fill RGBA replaces the value `gs` would supply when present, so
    /// the operator arm doesn't have to clone `gs` purely to splice a
    /// colour. Stroke override is accepted for forward compatibility —
    /// the text rasteriser does not currently paint stroked glyphs, so
    /// the stroke channel is recorded but not yet observable on the
    /// pixmap.
    #[allow(unused_variables)]
    pub fn render_text(
        &self,
        pixmap: &mut Pixmap,
        text: &[u8],
        base_transform: Transform,
        gs: &GraphicsState,
        color_override: Option<&crate::rendering::page_renderer::ResolvedColors>,
        _resources: &Object,
        _doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
        font_cache: &super::scope::Fonts,
    ) -> Result<f32> {
        // Table 137's non-separable modes: paint in Normal into a scratch
        // pixmap and compose it per pixel (§11.6.3: a recognised /BM name
        // shall be used, not Normal).
        if let Some(mode) = crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            let mut normal = gs.clone();
            normal.blend_mode = "Normal".to_string();
            let mut advance = Ok(0.0);
            hold_text_knockout_backdrop(pixmap);
            crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                rows_inked_by(|| {
                    advance = self.render_text(
                        scratch,
                        text,
                        base_transform,
                        &normal,
                        color_override,
                        _resources,
                        _doc,
                        clip_mask,
                        font_cache,
                    );
                })
            });
            return advance;
        }
        // Get font info from cache
        let font_info = if let Some(font_name) = &gs.font_name {
            font_cache.get(font_name).cloned()
        } else {
            None
        };

        // Convert raw PDF bytes to Unicode string using font encoding
        let (unicode_text, char_origins) = self.decode_text_to_unicode(text, font_info.as_deref());
        log::debug!("Decoded text: '{}' (font={:?})", unicode_text, gs.font_name);

        // Create paint from fill color, then apply the pipeline-resolved
        // override when present. `create_fill_paint` reads gs.fill_*
        // unconditionally; the override stamp afterwards is the only
        // place the resolved RGBA needs to land for visible-glyph paint.
        // §11.3.5: text composites with the current blend mode like any
        // other paint.
        let mut paint = create_fill_paint(gs, &gs.blend_mode);
        if let Some(overrides) = color_override {
            if let Some((r, g, b, a)) = overrides.fill {
                paint.set_color(
                    tiny_skia::Color::from_rgba(r, g, b, a).unwrap_or(tiny_skia::Color::BLACK),
                );
            }
        }
        // Text rendering mode 3 = invisible text (searchable OCR layers).
        // Mode 7 = add-to-clip-path only, with NO painting (ISO 32000-1
        // §9.3.6). The clip of modes 4–7 is accumulated and applied by the
        // page renderer (`text_clip_accum` in `page_renderer.rs`); here a
        // mode-7 glyph only must not paint.
        if gs.render_mode == 3 || gs.render_mode == 7 {
            paint.set_color(tiny_skia::Color::from_rgba(0.0, 0.0, 0.0, 0.0).unwrap());
        }
        // §9.7.4.2: a non-embedded CIDFont is drawn in a substitute face. One
        // with Identity CIDs, no /ToUnicode and no descriptor identifies no
        // glyph in any face, so there is nothing to draw: drawing the CIDs
        // painted letters the page never named. The advance still applies.
        if font_info.as_deref().is_some_and(cids_name_no_characters) {
            paint.set_color(tiny_skia::Color::from_rgba(0.0, 0.0, 0.0, 0.0).unwrap());
            crate::rendering::page_renderer::report_skipped(format!(
                "font '{}' is a non-embedded CIDFont with Identity CIDs, no /ToUnicode and no \
                 font descriptor; its glyphs cannot be identified and are not drawn",
                font_info.as_deref().map_or("", |f| f.base_font.as_str())
            ));
        }

        // Predefined CIDFont substitution path: if this font was flagged
        // at load time as an Adobe predefined CIDFont with no embedded
        // outlines (Ryumin-Light, GothicBBB-Medium, STSong-Light,
        // MHei-Medium, HYSMyeongJo-Medium, …), route the paint through
        // the bundled Droid Sans Fallback. ISO 32000-2 §9.7.5.2 requires a
        // conforming reader to materialise glyphs for these collections;
        // pre-substitution the renderer dropped every glyph to .notdef and
        // produced a blank page. Gated on `cjk-render-fallback` — when the
        // feature is off the substitution field is still populated (so the
        // metadata is observable to embedders) but no bundled font ships and
        // we fall through to the existing routing, which in practice means
        // the document still renders blank for the substituted font but the
        // rest of the page paints normally.
        #[cfg(feature = "cjk-render-fallback")]
        if let Some(ref info) = font_info {
            if let Some(collection) = info.cjk_substitution {
                log::debug!(
                    "Routing font '{}' through CJK substitution path (collection {:?})",
                    info.base_font,
                    collection
                );
                return self.render_substituted_cjk(
                    pixmap,
                    text,
                    info,
                    collection,
                    &paint,
                    base_transform,
                    gs,
                    clip_mask,
                );
            }
        }

        // Find and load font - prioritize embedded font data
        let pdf_font_name = gs.font_name.as_deref().unwrap_or("Helvetica");
        let font_data_and_index: Option<(Option<fontdb::ID>, Arc<Vec<u8>>, u32, bool)> =
            if let Some(ref info) = font_info {
                if let Some(ref embedded) = info.embedded_font_data {
                    // A bare Type 1 program (`/FontFile`, Table 126) is not an
                    // sfnt; neither the shaper nor ttf-parser can open it, so
                    // until it had its own path every such font was drawn with
                    // a substitute — an italic upright, a ligature
                    // followed by a gap. Interpret its charstrings
                    // directly.
                    if info.subtype != "Type0"
                        && crate::fonts::type1_program::Type1Program::looks_like_type1(embedded)
                    {
                        match self.render_type1_direct(
                            pixmap,
                            text,
                            info,
                            &paint,
                            base_transform,
                            gs,
                            clip_mask,
                        ) {
                            Ok(advance) => return Ok(advance),
                            Err(e) => {
                                log::warn!(
                                    "Embedded Type 1 program for '{}' could not be used ({e}); \
                                     falling back",
                                    info.base_font
                                );
                            },
                        }
                    }
                    // Simple (non-Type0) TrueType subsets whose sole cmap subtable
                    // is a byte-indexed table must be rendered by feeding the raw
                    // PDF content bytes to the embedded cmap directly — the PDF
                    // byte is the cmap input under the font's declared encoding
                    // (ISO 32000-1 §9.6.6.4). Unicode shaping against these fonts
                    // is unreliable: even if a space or punctuation happens to
                    // share a codepoint with a cmap key, shaping for letters
                    // resolves to .notdef and the system-font fallback picks up
                    // unrelated glyphs. Bypass the Unicode shaping path entirely
                    // for this subtype so the byte→GID route is taken for every
                    // `Tj` / `TJ` call, not just the ones whose decoded Unicode
                    // happens to miss the cmap.
                    // Classify the embedded font's cmap tables, read once
                    // with the font's face: kept on the font, not in a
                    // process-wide table keyed by the bytes' address.
                    let (is_byte_indexed, has_unicode_cmap) =
                        match EmbeddedFace::of(info, embedded, 0) {
                            Some(face) => (face.byte_indexed, face.has_unicode),
                            // Not kept on the font: read the cmap here.
                            None => parse_render_face(embedded, 0)
                                .map_or((false, false), |face| cmap_kinds(&face)),
                        };
                    if info.subtype != "Type0" && is_byte_indexed {
                        log::debug!(
                        "Using embedded font '{}' with byte-indexed cmap (simple TrueType subset)",
                        info.base_font
                    );
                        return self.render_cid_direct(
                            pixmap,
                            text,
                            info,
                            embedded,
                            0,
                            &paint,
                            base_transform,
                            gs,
                            clip_mask,
                        );
                    }

                    // A CIDFontType0's codes are CIDs, and §9.7.4.2
                    // (`docs/spec/pdf.md`:18643-18652) routes them through the
                    // CFF, not through the sfnt cmap: with CIDFont operators in
                    // the Top DICT "the CIDs shall be used to determine the GID
                    // value ... using the charset table in the CFF program",
                    // and without them "the CIDs shall be used directly as GID
                    // values". The cmap belongs to the Type 2 mechanism, which
                    // the same clause describes separately as TrueType's way of
                    // mapping "character codes to glyph indices".
                    //
                    // The trap is that Table 126 (:19786) *requires* an
                    // OpenType CIDFontType0 to include a "cmap" table. So its
                    // presence says nothing about how the codes should be
                    // resolved, yet it made `has_unicode_cmap` true and won the
                    // dispatch below — sending CIDs through a Unicode lookup,
                    // where they all resolved to glyph 0. One page whose whole
                    // content was a single Tj rendered blank for that reason,
                    // its CIDs coming from an embedded CMap with a private
                    // `GrpOne` ordering for which no predefined table exists.
                    // The same trap applies to CIDFontType2, and for the same
                    // reason. §9.7.4.2 resolves a CIDFont's codes to CIDs
                    // through the CMap and then to GIDs through CIDToGIDMap;
                    // the sfnt cmap is TrueType's own "character codes to glyph
                    // indices" mechanism and has no part in that chain. But a
                    // TrueType CIDFont naturally carries a cmap, so
                    // `has_unicode_cmap` was true and this branch won, sending
                    // CIDs through a Unicode lookup exactly as it did for
                    // CIDFontType0.
                    //
                    // On a Japanese page — Identity-H, Identity CIDToGIDMap,
                    // an embedded TrueType — the CIDs all have real outlines
                    // in the embedded font, and most of the glyphs painted
                    // nothing: the page inked a small fraction of what MuPDF
                    // and pdfium ink.
                    //
                    // Widening the guard to every Type0 loses no font, because
                    // the two branches below cover both descendant types:
                    // CIDFontType2 by the CIDToGIDMap branch — which defaults
                    // to Identity when the dictionary omits it — and
                    // CIDFontType0 by the CFF branch.
                    let cid_keyed = info.subtype == "Type0";
                    if has_unicode_cmap && !cid_keyed {
                        log::debug!("Using embedded font data for '{}'", info.base_font);
                        Some((None, Arc::clone(embedded), 0, false))
                    } else if info.subtype == "Type0"
                        && info.cid_to_gid_map.is_some()
                        && info.cid_font_type.as_deref() == Some("CIDFontType2")
                    {
                        // CIDFontType2 (TrueType) with CIDToGIDMap — use direct GID rendering.
                        log::debug!(
                            "Using embedded font '{}' with CIDToGIDMap (CIDFontType2)",
                            info.base_font
                        );
                        Some((None, Arc::clone(embedded), 0, true))
                    } else if info.cff_gid_map().is_some()
                        || (info.subtype == "Type0"
                            && info.cid_font_type.as_deref() == Some("CIDFontType0"))
                    {
                        // CFF font — use direct GID rendering.
                        //
                        // For simple (non-Type0) CFF fonts the `cff_gid_map` is
                        // built at load time by
                        // [`crate::fonts::cff_encoding::parse_cff_gid_mapping_with_pdf_encoding`],
                        // which uses the PDF font dictionary's `/Encoding`
                        // (typically WinAnsi) as the byte → glyph-name source
                        // and the CFF Charset as the glyph-name → GID resolver
                        // (ISO 32000-1 §9.6.6). The subsetter's own CFF Encoding
                        // table is *not* consulted directly — sparse subsetter
                        // CFF Encoding tables would silently drop most content
                        // bytes to `.notdef` otherwise.
                        //
                        // Type0 + CIDFontType0 (CFF / OpenType-CFF): Identity-H
                        // emission means the content-stream's 2-byte codes ARE
                        // the GIDs in the CFF charset; bypass harfrust Unicode
                        // shaping (which round-trips CID→Unicode→GID through
                        // the patched cmap and can drift on CFF charset
                        // positions) and feed the raw codes to
                        // render_cid_direct (G3-h). ttf-parser handles CFF
                        // outlines for sfnt-wrapped OpenType-CFF (OTTO); raw
                        // CFF streams were already wrapped by
                        // `font_dict::wrap_cff_in_opentype` at load time.
                        log::debug!(
                            "Using embedded CFF font '{}' with direct GID mapping",
                            info.base_font
                        );
                        Some((None, Arc::clone(embedded), 0, true))
                    } else {
                        log::debug!(
                            "Embedded font '{}' lacks usable cmap, falling back to system font",
                            info.base_font
                        );
                        self.load_font_data(
                            &info.base_font,
                            info.flags,
                            info.character_collection(),
                        )
                        .map(|(id, d, i)| (Some(id), d, i, false))
                    }
                } else {
                    // The stand-ins for Symbol and ZapfDingbats key their
                    // cmap by the font's built-in codes (`4` is ZapfDingbats'
                    // check mark `a20`, Annex D.6), not by the characters
                    // the codes stand for: looked up by Unicode, the check mark
                    // found no glyph and drew nothing. With the built-in
                    // encoding the code itself selects the glyph. A
                    // `/Differences` name selects the glyph the built-in
                    // encoding has under that name, so each named code is read
                    // back to its built-in code (`stand_in_symbol_code`); a
                    // name that is no glyph of the font leaves the run to the
                    // characters.
                    let symbolic = draws_by_built_in_code(&info.base_font)
                        && info
                            .diff_glyph_names
                            .keys()
                            .all(|&c| info.stand_in_symbol_code(c).is_some());
                    self.load_font_data(&info.base_font, info.flags, info.character_collection())
                        .map(|(id, d, i)| {
                            // Only a face that does key them by code: a generic
                            // face found instead has the characters themselves.
                            let by_code = symbolic
                                && parse_render_face(&d, i)
                                    .is_ok_and(|face| keys_symbols_by_code(&face));
                            (Some(id), d, i, by_code)
                        })
                }
            } else {
                let info = font_info.as_deref();
                self.load_font_data(
                    pdf_font_name,
                    info.and_then(|f| f.flags),
                    info.and_then(|f| f.character_collection()),
                )
                .map(|(id, d, i)| (Some(id), d, i, false))
            };

        if let Some((font_id, font_data, index, use_cid_to_gid)) = font_data_and_index {
            if use_cid_to_gid {
                // Direct CIDToGIDMap/CFF rendering — bypass harfrust, use ttf-parser for glyph outlines
                match self.render_cid_direct(
                    pixmap,
                    text,
                    font_info.as_deref().unwrap(),
                    &font_data,
                    index,
                    &paint,
                    base_transform,
                    gs,
                    clip_mask,
                ) {
                    Ok(advance) => return Ok(advance),
                    Err(e) => {
                        // Fall back to system font if embedded parsing fails
                        log::warn!(
                            "Direct CID/CFF rendering failed: {}, falling back to system font",
                            e
                        );
                        if let Some((fb_id, fallback_data, fallback_idx)) = self.load_font_data(
                            pdf_font_name,
                            font_info.as_deref().and_then(|f| f.flags),
                            font_info.as_deref().and_then(|f| f.character_collection()),
                        ) {
                            return self.render_unicode_text(
                                pixmap,
                                &unicode_text,
                                &char_origins,
                                text,
                                font_info.as_deref(),
                                Some(fb_id),
                                fallback_data,
                                fallback_idx,
                                &paint,
                                base_transform,
                                gs,
                                clip_mask,
                                pdf_font_name,
                                false,
                            );
                        }
                    },
                }
            }
            Ok(self.render_unicode_text(
                pixmap,
                &unicode_text,
                &char_origins,
                text, // raw bytes
                font_info.as_deref(),
                font_id,
                font_data,
                index,
                &paint,
                base_transform,
                gs,
                clip_mask,
                pdf_font_name,
                true, // allow_fallback
            )?)
        } else {
            let font_name = font_info
                .as_ref()
                .map(|i| i.base_font.as_str())
                .unwrap_or("unknown");
            log::warn!(
                "No font found for '{}', text may render incorrectly. \
                 Install common fonts (e.g., liberation-fonts, dejavu-fonts, or noto-fonts).",
                font_name
            );
            // Fallback to simple rendering if font not found
            Ok(self.render_text_fallback(
                pixmap,
                &unicode_text,
                text,
                &paint,
                base_transform,
                gs,
                clip_mask,
            )?)
        }
    }

    /// Decode raw PDF text bytes to a Unicode string based on font type.
    /// Decode a show string the way the render path paints it.
    ///
    /// Rendering expands a ligature so the shaper sees ordinary glyphs, drops
    /// a code no table resolves rather than writing a question mark into the
    /// page, and never keeps an unmapped code.
    ///
    /// No GlyphDropTally here: this decode runs before render_text routes the
    /// run, and the byte-to-GID / direct-CID paths paint correctly from raw
    /// bytes for exactly the font classes whose Unicode decode fails. Only the
    /// chosen paint path may record a drop.
    /// The decoded text, and which character code produced each of its `char`s.
    ///
    /// Returned together because they cannot be recomputed apart: a
    /// `/Differences` entry may map one code to several characters, a ligature
    /// is decomposed, and control characters are dropped. Word spacing needs
    /// the **code**, not the character — §9.3.3 applies `Tw` to the
    /// single-byte code 32 — and the shaped paint path has only characters.
    fn decode_text_to_unicode(
        &self,
        bytes: &[u8],
        font: Option<&crate::fonts::FontInfo>,
    ) -> (String, Vec<CharOrigin>) {
        crate::fonts::unicode_decode::decode_text_with_origins(
            bytes,
            font,
            DecodePolicy {
                preserve_unmapped: false,
                decompose_ligatures: true,
                question_mark_for_invalid: false,
            },
        )
    }

    /// Measure-only: compute the horizontal advance of a Tj text string
    /// without painting any glyphs.
    ///
    /// Used by the operator loop when a text-showing operator falls inside an
    /// excluded OCG scope: glyphs must not be rasterised, but the text matrix
    /// still needs to advance so that any subsequent visible text in the same
    /// BT/ET block paints at the correct X position.
    ///
    /// Implements the PDF text advance formula `tx = ((w0 * Tfs) + Tc + Tw) * Th`
    /// per ISO 32000-1 §9.4.4, summing across the source-character widths exposed
    /// by [`crate::fonts::FontInfo::get_glyph_width`].
    pub fn measure_text(
        &self,
        text: &[u8],
        gs: &GraphicsState,
        font_cache: &super::scope::Fonts,
    ) -> f32 {
        let font_info = gs
            .font_name
            .as_ref()
            .and_then(|n| font_cache.get(n).cloned());
        measure_text_bytes(text, gs, font_info.as_deref())
    }

    /// Measure-only: compute the total advance of a TJ array along the
    /// active writing axis (x for WMode 0, y for WMode 1), without
    /// painting any glyphs.
    pub fn measure_tj_array(
        &self,
        array: &[TextElement],
        gs: &GraphicsState,
        font_cache: &super::scope::Fonts,
    ) -> f32 {
        let font_info = gs
            .font_name
            .as_ref()
            .and_then(|n| font_cache.get(n).cloned());
        let mut total: f32 = 0.0;
        for element in array {
            match element {
                TextElement::String(text) => {
                    total += measure_text_bytes(text, gs, font_info.as_deref());
                },
                TextElement::Offset(offset) => {
                    // PDF numeric offsets in a TJ array shift the cursor by
                    // -offset/1000 * font_size (* Th in horizontal writing)
                    // along the active writing axis. The axis swap is applied by the caller via
                    // advance_text_matrix; here we just accumulate the
                    // scalar magnitude.
                    let shift = gs.tj_adjustment(*offset);
                    total += shift;
                },
            }
        }
        total
    }

    /// Render a TJ array (text with positioning adjustments).
    ///
    /// Returns the total advance along the active writing axis (x for
    /// WMode 0, y for WMode 1) in PDF text-space units. The axis swap is
    /// applied by the caller via [`GraphicsState::advance_text_matrix`];
    /// the rasterizer never constructs a horizontal-translation matrix
    /// directly.
    ///
    /// `color_override` carries the resolution-pipeline output. It is
    /// threaded into each inner `render_text` call so the per-element
    /// paint colour is the resolved RGBA rather than the `gs.fill_*`
    /// field the operator stack carried. The existing per-call
    /// `current_gs.clone()` (needed to advance `text_matrix` between TJ
    /// elements) is the only `GraphicsState` allocation on the TJ path
    /// — the operator-arm-side clone is eliminated.
    pub fn render_tj_array(
        &self,
        pixmap: &mut Pixmap,
        array: &[TextElement],
        base_transform: Transform,
        gs: &GraphicsState,
        color_override: Option<&crate::rendering::page_renderer::ResolvedColors>,
        resources: &Object,
        doc: &PdfDocument,
        clip_mask: Option<&tiny_skia::Mask>,
        font_cache: &super::scope::Fonts,
    ) -> Result<f32> {
        // As in `render_text`: Table 137's modes compose from a scratch.
        if let Some(mode) = crate::rendering::pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            let mut normal = gs.clone();
            normal.blend_mode = "Normal".to_string();
            let mut advance = Ok(0.0);
            hold_text_knockout_backdrop(pixmap);
            crate::rendering::paint_with_nonsep_blend(pixmap, mode, |scratch| {
                rows_inked_by(|| {
                    advance = self.render_tj_array(
                        scratch,
                        array,
                        base_transform,
                        &normal,
                        color_override,
                        resources,
                        doc,
                        clip_mask,
                        font_cache,
                    );
                })
            });
            return advance;
        }
        let mut current_gs = gs.clone();
        let mut total_advance: f32 = 0.0;

        for element in array {
            match element {
                TextElement::String(text) => {
                    let advance = self.render_text(
                        pixmap,
                        text,
                        base_transform,
                        &current_gs,
                        color_override,
                        resources,
                        doc,
                        clip_mask,
                        font_cache,
                    )?;
                    current_gs.advance_text_matrix(advance);
                    total_advance += advance;
                },
                TextElement::Offset(offset) => {
                    let shift = current_gs.tj_adjustment(*offset);
                    current_gs.advance_text_matrix(shift);
                    total_advance += shift;
                },
            }
        }
        Ok(total_advance)
    }

    /// Get font info for a specific font name from resources.
    #[allow(dead_code)]
    fn get_font_info(
        &self,
        doc: &PdfDocument,
        resources: &Object,
        font_name: &str,
    ) -> Result<crate::fonts::FontInfo> {
        if let Object::Dictionary(res_dict) = resources {
            if let Some(Object::Dictionary(fonts)) = res_dict.get("Font") {
                if let Some(font_ref) = fonts.get(font_name) {
                    let font_obj = doc.resolve_object(font_ref)?;
                    let info = crate::fonts::FontInfo::from_dict(&font_obj, doc)?;
                    log::debug!("Resolved font '{}': subtype={}, encoding={:?}, has_to_unicode={}, has_embedded={}", 
                        info.base_font, info.subtype, info.encoding, info.to_unicode.is_some(), info.embedded_font_data.is_some());
                    return Ok(info);
                }
            }
        }
        Err(Error::InvalidPdf(format!("Font {} not found", font_name)))
    }

    /// Find and load font data from system. Returns a `fontdb::ID` alongside
    /// the `Arc`-wrapped bytes so callers can look up the parsed-face cache.
    fn load_font_data(
        &self,
        pdf_font_name: &str,
        flags: Option<i32>,
        collection: Option<&str>,
    ) -> Option<(fontdb::ID, Arc<Vec<u8>>, u32)> {
        let key = (pdf_font_name.to_string(), flags, collection.map(str::to_string));
        if let Ok(cache) = self.substitute_faces.lock() {
            if let Some(found) = cache.get(&key) {
                return found.clone();
            }
        }
        let found = self.search_substitute_face(pdf_font_name, flags, collection);
        if let Ok(mut cache) = self.substitute_faces.lock() {
            cache.insert(key, found.clone());
        }
        found
    }

    /// The search behind [`Self::load_font_data`]; see there for the memo.
    fn search_substitute_face(
        &self,
        pdf_font_name: &str,
        flags: Option<i32>,
        collection: Option<&str>,
    ) -> Option<(fontdb::ID, Arc<Vec<u8>>, u32)> {
        #[cfg(test)]
        tests::SUBSTITUTE_SEARCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Strip subset prefix (e.g., "ABCDEF+FontName" -> "FontName")
        let clean_name = if let Some(plus_idx) = pdf_font_name.find('+') {
            &pdf_font_name[plus_idx + 1..]
        } else {
            pdf_font_name
        };

        // A font named for a Simplified Chinese family (not an encoding or a
        // resource name, which say nothing of the script).
        let is_cjk_probability = names_a_simplified_chinese_face(clean_name);

        let final_name = if clean_name.contains("楷体")
            || clean_name.contains("æ¥·ä½")
            || clean_name.contains("KaiTi")
        {
            "KaiTi"
        } else if clean_name.contains("宋体")
            || clean_name.contains("å®\u{008b}ä½")
            || clean_name.contains("SimSun")
        {
            "SimSun"
        } else if clean_name.contains("黑体")
            || clean_name.contains("é»\u{0091}ä½")
            || clean_name.contains("SimHei")
        {
            "SimHei"
        } else {
            clean_name
        };

        // Map well-known PDF/LaTeX font names to system font equivalents
        let mut variants = vec![final_name.to_string()];

        // URW/TeX font mappings to URW base35 system fonts
        if clean_name.contains("URWPalladioL") || clean_name.contains("Palatino") {
            variants.insert(0, "P052".to_string());
            variants.push("Palatino Linotype".to_string());
            variants.push("TeX Gyre Pagella".to_string());
        } else if clean_name.contains("NimbusRomNo9L") || clean_name.contains("NimbusRoman") {
            variants.insert(0, "Nimbus Roman".to_string());
            variants.push("Times New Roman".to_string());
        } else if clean_name.contains("NimbusSanL") || clean_name.contains("NimbusSans") {
            variants.insert(0, "Nimbus Sans".to_string());
            variants.push("Arial".to_string());
        } else if clean_name.contains("NimbusMonL") || clean_name.contains("NimbusMono") {
            variants.insert(0, "Nimbus Mono PS".to_string());
            variants.push("Courier New".to_string());
        } else if clean_name.contains("CMSS")
            || clean_name.contains("CMR")
            || clean_name.contains("CMBX")
        {
            // Computer Modern fonts (LaTeX) — use Latin Modern or serif fallback
            variants.push("Latin Modern Roman".to_string());
            variants.push("Computer Modern".to_string());
        } else if clean_name.contains("URWBookmanL") || clean_name.contains("Bookman") {
            variants.insert(0, "Bookman URW".to_string());
        } else if clean_name.contains("CenturySchL") || clean_name.contains("NewCentury") {
            variants.insert(0, "C059".to_string());
        } else if clean_name.contains("URWChanceryL") || clean_name.contains("Chancery") {
            variants.insert(0, "Z003".to_string());
        }

        // §9.7.4.2: a non-embedded Type 2 CIDFont selects glyphs by
        // translating the predefined CMap's characters into the substitute's
        // cmap, and Table 118 ties every predefined CMap to a character
        // collection; the CIDFont's /CIDSystemInfo /Ordering names that
        // collection. It is the one piece of evidence that says which
        // script the substitute must cover, so it comes before the
        // name-derived guesses below — an Adobe-GB1 font called `STKaiti`
        // was matched by name to a Latin serif and painted notdef boxes
        //. The serif bit orders the Serif/Sans pair, as it does for
        // Table 332's generic families.
        if let Some(faces) = collection.and_then(character_collection_faces) {
            let serif_first = serif_flag_from_flags(flags) == Some(true);
            let (sans, serif) = faces;
            if serif_first {
                variants.extend(serif.iter().chain(sans.iter()).map(|n| n.to_string()));
            } else {
                variants.extend(sans.iter().chain(serif.iter()).map(|n| n.to_string()));
            }
        }

        if is_cjk_probability {
            variants.push("Noto Sans CJK SC".to_string());
            variants.push("Noto Serif CJK SC".to_string());
            variants.push("WenQuanYi Micro Hei".to_string());
            variants.push("Droid Sans Fallback".to_string());
        }

        // ISO 32000-1:2008 Table 332 (`docs/spec/pdf.md`:37445) orders the
        // evidence for a substitute: the font's *family*, and only "if
        // FontFamily is not found" the *generic* family derived from `/Flags`.
        // The family here is derived from the name (`pdf.md`:37439 leaves
        // that "to the conforming reader's choosing"): the standard 14
        // families (§9.6.2.2) and their TrueType equivalents are the one
        // name table a reader is expected to know, and their installed
        // stand-ins are fontconfig's metric-compatible alias groups.
        if let Some(group) = standard_family_group(clean_name) {
            variants.extend(group.metric_compatible().iter().map(|n| n.to_string()));
        }

        let weight = if pdf_font_name.contains("Bold") || pdf_font_name.contains("Black") {
            fontdb::Weight::BOLD
        } else {
            fontdb::Weight::NORMAL
        };

        let style = if pdf_font_name.contains("Italic") || pdf_font_name.contains("Oblique") {
            fontdb::Style::Italic
        } else {
            fontdb::Style::Normal
        };

        // Each candidate is queried on its own, named families first and the
        // generic classes after them. A name queried together with the generic
        // families resolved to a generic face on any host lacking that exact
        // name — `Times New Roman` fell to the generic sans before the
        // metric-compatible `Liberation Serif` was ever asked for.
        let generic = generic_font_families(flags);
        let candidates = variants
            .iter()
            .map(|v| fontdb::Family::Name(v))
            .chain(generic.iter().copied())
            .chain([fontdb::Family::Name(STAND_IN_FAMILY)]);
        for family in candidates {
            let families = [family];
            let query = fontdb::Query {
                families: &families,
                weight,
                stretch: fontdb::Stretch::Normal,
                style,
            };

            if let Some(id) = self.font_db().query(&query) {
                if let Some((arc_data, index)) = cached_font_bytes(id, self.font_db()) {
                    log::debug!(
                        "Matched system font for {}: family={:?}, index={}, size={} bytes",
                        pdf_font_name,
                        family,
                        index,
                        arc_data.len()
                    );
                    if is_stand_in(self.font_db(), id) {
                        log::warn!(
                            "No installed font found for '{pdf_font_name}': it is drawn in the \
                             built-in sans serif. Install common fonts (e.g., liberation-fonts, \
                             dejavu-fonts, or noto-fonts) for a closer match."
                        );
                    }
                    return Some((id, arc_data, index));
                }
            }
        }
        log::debug!(
            "No system font matched for '{}' after trying all fallback variants",
            pdf_font_name
        );
        None
    }

    /// Access the font database.
    fn font_db(&self) -> &fontdb::Database {
        &self.fontdb
    }

    /// Render Unicode text using shaped glyphs.
    /// Returns the total horizontal advance in PDF points.
    fn render_unicode_text(
        &self,
        pixmap: &mut Pixmap,
        text: &str,
        // The code each `char` of `text` came from, from the same decode that
        // produced it. Word spacing keys on this rather than on the
        // character, per §9.3.3, and so do glyph widths, per §9.4.4.
        char_origins: &[CharOrigin],
        bytes: &[u8],
        font_info: Option<&crate::fonts::FontInfo>,
        font_id: Option<fontdb::ID>,
        font_data: Arc<Vec<u8>>,
        index: u32,
        paint: &Paint,
        base_transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
        pdf_font_name: &str,
        allow_fallback: bool,
    ) -> Result<f32> {
        let font_size = gs.font_size;
        let h_scale = gs.horizontal_scaling / 100.0;

        // 1. Resolve faces — prefer process-wide cache to avoid re-parsing font tables
        //    on every text segment.  Embedded fonts (font_id == None) are not cached
        //    because they are unique per-PDF and typically only rendered once.
        let cached_arc: Option<Arc<CachedFace>> =
            font_id.and_then(|id| cached_face(id, self.font_db(), Arc::clone(&font_data), index));
        // An embedded program's face is kept on its font and read once.
        let embedded_arc: Option<Arc<EmbeddedFace>> = match (&cached_arc, font_info) {
            (None, Some(info)) if font_id.is_none() => EmbeddedFace::of(info, &font_data, index)
                .filter(|face| face.shaping_font().is_some()),
            _ => None,
        };
        let outline_cache: Option<&OutlineCache> = cached_arc
            .as_deref()
            .map(|c| &c.outlines)
            .or(embedded_arc.as_deref().map(|e| &e.outlines));
        let kept_plans: Option<&ShapePlans> = cached_arc
            .as_deref()
            .map(|c| &c.plans)
            .or(embedded_arc.as_deref().map(|e| &e.plans));

        // Storage for locally-created faces when there is no cache entry
        // (embedded fonts, first-ever render of a system font).
        let _local_font: Option<harfrust::Font>;
        let _local_ttf: Option<ttf_parser::Face<'_>>;

        let font_ref: &harfrust::Font;
        let ttf_face_ref: &ttf_parser::Face<'_>;
        let units_per_em: f32;

        if let Some(ref c) = cached_arc {
            _local_font = None;
            _local_ttf = None;
            font_ref = &c.font;
            ttf_face_ref = &c.ttf_face;
            units_per_em = c.units_per_em;
        } else if let Some(e) = embedded_arc.as_deref() {
            _local_font = None;
            _local_ttf = None;
            font_ref = e.shaping_font().expect("kept only with a shaping font");
            ttf_face_ref = &e.ttf_face;
            units_per_em = e.units_per_em;
        } else {
            // Both readers must take the program, as for a cached face: a
            // corrupt sfnt goes to the substitute font with its warning, not
            // to an error after a shaper was built for it.
            let ttf_opt = parse_render_face(&font_data, index).ok();
            let font_opt = ttf_opt.as_ref().and_then(|_| {
                crate::work::add(crate::work::Work::ShaperFontsBuilt, 1);
                crate::writer::font_shaping::sfnt_font(&font_data, index)
            });
            if font_opt.is_none() {
                if allow_fallback {
                    log::warn!("Failed to create harfrust font from embedded data for '{}', falling back to system font", pdf_font_name);
                    // The document embedded a font program and it could not be
                    // used, so a system face is drawn in its place.
                    //
                    // A bare Type 1 program (`/FontFile`, §9.9 Table 126) is not an sfnt, so
                    // `sfnt_font` declines it and every such document
                    // silently gets a substitute — which is why three pages
                    // differing ONLY in which C059 face they embed render
                    // byte-identically: all three fail here and all three get
                    // the same replacement. Embedded Type 1 programs are
                    // common.
                    //
                    // Substituting is a reasonable thing to do; doing it
                    // silently is not. The output looks plausible, so nothing
                    // downstream can tell that the glyph shapes and metrics
                    // came from a different font than the document specified.
                    // `WarningCategory::Font` was declared for exactly this and
                    // raised nowhere.
                    //
                    // Once per font per page, via the same `warned_fonts` set
                    // the glyph-drop warning uses: a broken font would
                    // otherwise warn once per `Tj`.
                    if self.first_report_for(pdf_font_name) {
                        crate::extractors::warnings::push_global_warning(
                            crate::extractors::warnings::Warning {
                                category: crate::extractors::warnings::WarningCategory::Font,
                                page: None,
                                message: format!(
                                    "the font program embedded for '{pdf_font_name}' could not \
                                     be used and a system font was substituted; the glyphs drawn \
                                     are not the ones the document embedded"
                                ),
                                spec_section: Some("9.9"),
                            },
                        );
                    }
                    if let Some((fb_id, fallback_data, fallback_index)) = self.load_font_data(
                        pdf_font_name,
                        font_info.and_then(|f| f.flags),
                        font_info.and_then(|f| f.character_collection()),
                    ) {
                        return self.render_unicode_text(
                            pixmap,
                            text,
                            char_origins,
                            bytes,
                            font_info,
                            Some(fb_id),
                            fallback_data,
                            fallback_index,
                            paint,
                            base_transform,
                            gs,
                            clip_mask,
                            pdf_font_name,
                            false, // don't allow infinite fallback
                        );
                    }
                }
                return self.render_text_fallback(
                    pixmap,
                    text,
                    bytes,
                    paint,
                    base_transform,
                    gs,
                    clip_mask,
                );
            }
            _local_font = font_opt;
            _local_ttf = ttf_opt;
            font_ref = _local_font.as_ref().unwrap();
            ttf_face_ref = _local_ttf.as_ref().unwrap();
            units_per_em = ttf_face_ref.units_per_em() as f32;
        }

        // 2. Shape the text
        let info = shape_text(font_ref, kept_plans, text).map_err(|e| {
            Error::InvalidPdf(format!("text of '{pdf_font_name}' could not be shaped: {e}"))
        })?;

        let scale = font_size / units_per_em;
        log::debug!(
            "render_unicode_text: pdf_font={}, units_per_em={}, font_size={}, scale={}",
            pdf_font_name,
            units_per_em,
            font_size,
            scale
        );

        // 4. Transform setup - include full text matrix [Tm]
        let text_transform = Transform::from_row(
            gs.text_matrix.a,
            gs.text_matrix.b,
            gs.text_matrix.c,
            gs.text_matrix.d,
            gs.text_matrix.e,
            gs.text_matrix.f,
        );
        // Transform from text space to pixel space: P_pixel = base_transform * text_transform * P_text
        let combined_base = base_transform.pre_concat(text_transform);

        let mut x_cursor: f32 = 0.0; // In text space units
                                     // y_cursor tracks the cursor along the y-axis. It stays at 0 in
                                     // horizontal mode (the default) and accumulates `w1y*font_size/1000`
                                     // per glyph when WMode 1 is active. Single cursor variable keeps the
                                     // hot loop simple — the branch on `gs.text_wmode` only flips which
                                     // axis receives the advance and how the glyph is positioned
                                     // relative to its horizontal origin.
        let mut y_cursor: f32 = 0.0;
        // A glyph that paints nothing here still advances the cursor, leaving
        // a gap indistinguishable from whitespace.
        let mut unicode_dropped = GlyphDropTally::default();
        let mut last_fallback_cluster: Option<usize> = None;
        let wmode = gs.text_wmode;
        // Per ISO 32000-1:2008 §9.3.3 (`docs/spec/pdf.md:16970`), `Tw` applies
        // to "the single-byte character code 32 … when using a simple font or a
        // composite font that defines code 32 as a single-byte code" — never to
        // the byte value 32 inside a multi-byte code (CID 32 under
        // Identity-H/V, always two bytes).
        //
        // **Eligibility is a property of the code, not of the font**, which is
        // why this is no longer resolved once per call. It was
        // `get_byte_mode(font_info) != ByteMode::TwoByte`, a per-font proxy,
        // and it was then applied by testing the *decoded character* — wrong in
        // both directions on any font whose codespace mixes one- and two-byte
        // ranges, and wrong again wherever a code decodes to a character that
        // is not the code. `char_origins` carries the code and its byte
        // width for each char of `text`, from the same decode that produced
        // `text`, so the two cannot drift.
        let word_space_at = |char_idx: usize| -> bool {
            matches!(char_origins.get(char_idx), Some(o) if o.code == 32 && o.width == 1)
        };

        // The shaper's clusters are byte offsets into `text`; what belongs to a
        // character is found by its index, its place among these offsets.
        let char_starts: Vec<usize> = text.char_indices().map(|(start, _)| start).collect();

        // §9.4.4 displaces the text position once per character code,
        // `tx = (w0 * Tfs + Tc + Tw) * Th`, with w0 the code's own width
        // (§9.2.4). The shaper works on the decoded characters, and they do
        // not line up with the codes one to one: a code may decode to several
        // characters (a ligature code read as `fi`), or to none (an unmapped
        // or control code). So each code's displacement is laid out over the
        // glyphs drawn for it. The characters of one code share its width in
        // proportion to their shaped advances, so their glyphs sit side by
        // side within it and the text position has moved by exactly the
        // code's width after its last character, where `Tc` and `Tw` are
        // added, once. A code that decodes to nothing still moves the text
        // position: before the next character, or at the end of the string.
        //
        // Per glyph: its first character, how many characters its cluster
        // covers, and whether it is the first glyph of its cluster (a
        // cluster's other glyphs — marks — take no displacement of their own).
        let n_chars = char_origins.len();
        let mut glyph_spans: Vec<(usize, usize, bool)> = vec![(0, 1, true); info.len()];
        let mut next_other_cluster = text.len();
        for i in (0..info.len()).rev() {
            let cluster = info[i].cluster;
            if let Some(next) = info.get(i + 1) {
                if next.cluster != cluster {
                    next_other_cluster = next.cluster;
                }
            }
            if info.get(i + 1).is_some_and(|next| next.cluster == cluster) {
                let (first, count, _) = glyph_spans[i + 1];
                let head = i == 0 || info[i - 1].cluster != cluster;
                glyph_spans[i] = (first, count, head);
                continue;
            }
            let first = char_starts.binary_search(&cluster).unwrap_or(0);
            let count = match text.get(cluster..next_other_cluster) {
                Some(span) if next_other_cluster > cluster => span.chars().count().max(1),
                _ => 1,
            };
            let head = i == 0 || info[i - 1].cluster != info[i].cluster;
            glyph_spans[i] = (first, count, head);
        }
        let mut char_shaped = vec![0.0_f32; n_chars];
        let mut share = 0.0_f32;
        for (i, &(first, count, head)) in glyph_spans.iter().enumerate() {
            if head {
                share = 0.0;
            }
            share += info[i].x_advance.max(0) as f32 / count as f32;
            if info
                .get(i + 1)
                .is_none_or(|next| next.cluster != info[i].cluster)
            {
                for slot in char_shaped.iter_mut().skip(first).take(count) {
                    *slot += share;
                }
            }
        }
        let starts_code = |c: usize| c == 0 || char_origins[c - 1].index != char_origins[c].index;
        let ends_code =
            |c: usize| c + 1 >= n_chars || char_origins[c + 1].index != char_origins[c].index;
        // The fraction of its code's width each character takes.
        let mut char_frac = vec![1.0_f32; n_chars];
        let mut run_start = 0;
        for c in 0..n_chars {
            if ends_code(c) {
                let total: f32 = char_shaped[run_start..=c].iter().sum();
                let len = (c + 1 - run_start) as f32;
                for (frac, &shaped) in char_frac[run_start..=c]
                    .iter_mut()
                    .zip(&char_shaped[run_start..=c])
                {
                    *frac = if total > 0.0 {
                        shaped / total
                    } else {
                        1.0 / len
                    };
                }
                run_start = c + 1;
            }
        }
        // The string's codes, numbered as `CharOrigin::index` numbers them,
        // for the displacement of the codes that decode to nothing.
        let codes: Vec<(u32, usize)> = font_info
            .map(|f| crate::fonts::unicode_decode::codes_as_decoded(bytes, f))
            .unwrap_or_default();
        let dropped_advance = |range: std::ops::Range<usize>| -> f32 {
            let Some(font_info_ref) = font_info else {
                return 0.0;
            };
            codes
                .get(range)
                .unwrap_or(&[])
                .iter()
                .map(|&(code, width)| {
                    let w = if wmode == 1 {
                        font_info_ref.vertical_metrics_for_code(code).w1y
                    } else {
                        font_info_ref.glyph_width(code)
                    };
                    let tw = if code == 32 && width == 1 {
                        gs.word_space
                    } else {
                        0.0
                    };
                    w * font_size / 1000.0 + gs.char_space + tw
                })
                .sum()
        };

        // The font, when its own embedded TrueType program is what is drawn.
        let own_truetype = font_info.filter(|f| {
            font_id.is_none() && f.subtype == "TrueType" && f.embedded_font_data.is_some()
        });
        let by_code = match own_truetype {
            Some(f) => glyphs_by_code(&info, &glyph_spans, text, char_origins, |code| {
                f.simple_truetype_gid(ttf_face_ref, code)
                    .or_else(|| f.bullet_gid_for_unused(ttf_face_ref, code))
            }),
            None => vec![ByCode::AsShaped; info.len()],
        };

        let has_stand_in =
            font_info.is_some() && font_id.is_some_and(|id| is_stand_in(self.font_db(), id));

        // 5. Iterate through shaped glyphs
        for i in 0..info.len() {
            let glyph_id = info[i].glyph_id;
            let cluster = info[i].cluster;

            // Get character at this cluster (byte offset)
            let char_at_pos = text[cluster..].chars().next().unwrap_or(' ');

            // The characters this glyph stands for (a shaped ligature covers
            // several, and its advance is the sum of theirs: the `Efficient`
            // → `Effi ert` symptom), and whether it heads its cluster.
            let (char_idx, cluster_chars, head) = glyph_spans[i];
            let span = (char_idx..char_idx + cluster_chars).filter(|&c| c < n_chars);

            // Codes before this glyph's characters that decode to nothing.
            if head && font_info.is_some() {
                let lead: f32 = span
                    .clone()
                    .filter(|&c| starts_code(c))
                    .map(|c| {
                        let from = c.checked_sub(1).map_or(0, |p| char_origins[p].index + 1);
                        dropped_advance(from..char_origins[c].index)
                    })
                    .sum();
                if wmode == 0 {
                    x_cursor += lead;
                } else {
                    y_cursor += lead;
                }
            }
            // `Tc` and `Tw` once per code, after its last character.
            let spacing: f32 = if font_info.is_none() {
                gs.char_space
                    + if word_space_at(char_idx) {
                        gs.word_space
                    } else {
                        0.0
                    }
            } else if head {
                span.clone()
                    .filter(|&c| ends_code(c))
                    .map(|c| gs.char_space + if word_space_at(c) { gs.word_space } else { 0.0 })
                    .sum()
            } else {
                0.0
            };

            // PDF Spec: tx = ((w0 * Tfs) + Tc + Tw) * Th
            // Priority:
            // 1. Explicit /W or /DW from FontInfo (in 1000ths of em),
            //    summed across every source character in the cluster
            //    so ligatures advance by the full cluster's width.
            // 2. Shaped advance from harfrust (fallback, already
            //    reflects the ligature's real width because it comes
            //    from the font's horizontal metrics table).
            let pdf_width = if let Some(font_info_ref) = font_info {
                if head {
                    span.clone()
                        .map(|c| char_frac[c] * font_info_ref.glyph_width(char_origins[c].code))
                        .sum()
                } else {
                    0.0
                }
            } else {
                // No FontInfo, use shaped advance
                info[i].x_advance as f32 / font_size * 1000.0
            };

            let x_advance = pdf_width * font_size / 1000.0;
            let x_offset = info[i].x_offset as f32 / units_per_em * font_size;
            let y_offset = info[i].y_offset as f32 / units_per_em * font_size;

            let mut x_advance_override: Option<f32> = None;

            // Resolve vertical-mode displacement and origin offset once per
            // glyph. Horizontal mode: y_step = 0, paint_origin_dx/dy = 0 —
            // the same code path as before. Vertical mode: y_step =
            // w1y*Tfs/1000 (typically -font_size), and (paint_origin_dx,
            // paint_origin_dy) shifts the glyph so its vertical origin
            // (v_x, v_y) lands at the current cursor.
            //
            // For composite (Type0) vertical text the per-glyph metrics
            // come from /W2 + /DW2. Simple fonts in vertical mode are not
            // a real-world case but the helper still produces spec-default
            // metrics, keeping the math safe.
            let (y_step, paint_origin_dx, paint_origin_dy) = if wmode == 1 {
                if let Some(font_info_ref) = font_info {
                    // Sum w1y across the source-character cluster, matching the
                    // horizontal path's `pdf_width` accumulation. Use the
                    // primary glyph's vertical-origin offset (v_x, v_y) for
                    // painting — clusters share a single origin per spec.
                    let w1y_sum: f32 = if head {
                        span.clone()
                            .map(|c| {
                                char_frac[c]
                                    * font_info_ref
                                        .vertical_metrics_for_code(char_origins[c].code)
                                        .w1y
                            })
                            .sum()
                    } else {
                        0.0
                    };
                    let code = char_origins.get(char_idx).map_or(0, |o| o.code);
                    let m = font_info_ref.vertical_metrics_for_code(code);
                    let (head_v_x, head_v_y) = (m.v_x, m.v_y);
                    let y_advance_v = w1y_sum * font_size / 1000.0;
                    let dx = -head_v_x * font_size / 1000.0;
                    let dy = -head_v_y * font_size / 1000.0;
                    (y_advance_v, dx, dy)
                } else {
                    // No FontInfo + vertical mode: spec defaults (-1000, 500, 880).
                    let m = crate::fonts::VerticalMetrics::SPEC_DEFAULT;
                    (
                        m.w1y * font_size / 1000.0,
                        -m.v_x * font_size / 1000.0,
                        -m.v_y * font_size / 1000.0,
                    )
                }
            } else {
                (0.0, 0.0, 0.0)
            };

            let glyph_id = match by_code[i] {
                ByCode::AsShaped => glyph_id,
                ByCode::Glyph(gid) => u32::from(gid),
                ByCode::AlreadyDrawn => {
                    if wmode == 0 {
                        x_cursor += x_advance + spacing;
                    } else {
                        y_cursor += y_step + spacing;
                    }
                    continue;
                },
            };

            // Try to get glyph from primary font
            let (mut has_outline, primary_path) =
                glyph_outline(outline_cache, ttf_face_ref, glyph_id as u16);

            // GID 0 is the .notdef glyph and is painted. §9.6.6.2
            // (`pdf.md:18247`): "If an encoding maps to a character name that
            // does not exist in the Type 1 font program, the .notdef glyph
            // shall be substituted." Whitespace is still skipped so a font
            // missing its space glyph does not box every space.
            if has_outline && (glyph_id != 0 || !char_at_pos.is_whitespace()) {
                if let Some(path) = primary_path.as_deref() {
                    // Vertical mode shifts the glyph by (-v_x, -v_y) so its
                    // vertical origin lands at the current cursor, and uses
                    // y_cursor in place of the y=0 baseline. §9.3.7: "Text
                    // rise shall apply to the vertical coordinate in text
                    // space, regardless of the writing mode."
                    let (rise_x, rise_y) = (0.0, gs.text_rise);
                    let px = (x_cursor + x_offset + paint_origin_dx) * h_scale + rise_x;
                    let py = y_cursor + y_offset + paint_origin_dy + rise_y;
                    // The one stand-in is wider than most fonts it is drawn
                    // for: a glyph wider than the document's width for it
                    // would run into the next.
                    let natural_width = info[i].x_advance as f32 / units_per_em * 1000.0;
                    let fit = if has_stand_in && pdf_width > 0.0 && natural_width > pdf_width {
                        pdf_width / natural_width
                    } else {
                        1.0
                    };
                    let glyph_transform = combined_base
                        .pre_translate(px, py)
                        .pre_scale(scale * h_scale * fit, scale);

                    paint_glyph_outline(pixmap, path, paint, gs, glyph_transform, scale, clip_mask);
                }
            } else {
                // FALLBACK PATH: If primary font fails, use the cluster offset to find the original character
                // char_at_pos already retrieved above using byte offset

                // Skip empty glyphs for spaces — advance along the active
                // writing axis (x in horizontal mode, y in vertical mode).
                if char_at_pos.is_whitespace() {
                    if wmode == 0 {
                        x_cursor += x_advance + spacing;
                    } else {
                        y_cursor += y_step + spacing;
                    }
                    continue;
                }

                // IMPORTANT: Only render fallback character ONCE per cluster
                if last_fallback_cluster == Some(cluster) {
                    if wmode == 0 {
                        x_cursor += x_advance;
                    } else {
                        y_cursor += y_step;
                    }
                    continue;
                }
                last_fallback_cluster = Some(cluster);

                // Try to find character in fallback CJK fonts.
                // get_cjk_fallback_cached() hits a process-wide OnceLock after the
                // first call — no fontdb queries or font clones on subsequent glyphs.
                if let Some((cjk_id, cjk_arc, cjk_index)) = get_cjk_fallback_cached(self.font_db())
                {
                    if let Some(cjk_cached) =
                        cached_face(cjk_id, self.font_db(), cjk_arc, cjk_index)
                    {
                        if let Some(cjk_glyph_id) = cjk_cached.ttf_face.glyph_index(char_at_pos) {
                            let mut cjk_pb = PathBuilder::new();
                            let mut cjk_builder = SkiaOutlineBuilder(&mut cjk_pb);
                            if cjk_cached
                                .ttf_face
                                .outline_glyph_counted(cjk_glyph_id, &mut cjk_builder)
                                .is_some()
                            {
                                if let Some(cjk_path) = cjk_pb.finish() {
                                    let cjk_scale = font_size / cjk_cached.units_per_em;
                                    let (rise_x, rise_y) = (0.0, gs.text_rise);
                                    let px =
                                        (x_cursor + x_offset + paint_origin_dx) * h_scale + rise_x;
                                    let py = y_cursor + y_offset + paint_origin_dy + rise_y;
                                    // No y reflection here. ISO 32000-1:2008 9.4.4 makes
                                    // the rendering matrix Tfs/Th/Trise x Tm x CTM the whole
                                    // glyph-space-to-device transform, and the page's single
                                    // y-flip already lives in page_base_transform. The primary
                                    // glyph path above and the CID and substituted-CJK paths
                                    // all compose this same `combined_base` with a positive
                                    // scale; this fallback branch was the only place that
                                    // negated it, so a run routed here came out mirrored.
                                    let cjk_transform = combined_base
                                        .pre_translate(px, py)
                                        .pre_scale(cjk_scale * h_scale, cjk_scale);
                                    paint_glyph_outline(
                                        pixmap,
                                        &cjk_path,
                                        paint,
                                        gs,
                                        cjk_transform,
                                        cjk_scale,
                                        clip_mask,
                                    );
                                    has_outline = true;

                                    if let Some(adv) =
                                        cjk_cached.ttf_face.glyph_hor_advance(cjk_glyph_id)
                                    {
                                        x_advance_override =
                                            Some(adv as f32 / cjk_cached.units_per_em * font_size);
                                    }
                                }
                            }
                        }
                    }
                }

                if !has_outline {
                    let reason = if glyph_id == 0 {
                        "not mapped by font or CJK fallback"
                    } else {
                        "no outline in font or CJK fallback"
                    };
                    unicode_dropped.record(reason, char_at_pos as u32, glyph_id as u16);
                }
            }

            // Advance cursor in text space per ISO 32000-1:2008 §9.4.4.
            // Horizontal mode: tx = ((w0 * Tfs) + Tc + Tw) * Th
            // Vertical mode:  ty = (w1y * Tfs) + Tc + Tw (Tw applied at the
            // space CID just as in horizontal mode).
            // x_advance / y_step already include w0*Tfs / w1y*Tfs.
            if wmode == 0 {
                x_cursor += x_advance_override.unwrap_or(x_advance) + spacing;
            } else {
                y_cursor += y_step + spacing;
            }
        }
        // Codes after the last character that decode to nothing.
        let tail = dropped_advance(char_origins.last().map_or(0, |o| o.index + 1)..codes.len());
        if wmode == 0 {
            x_cursor += tail;
        } else {
            y_cursor += tail;
        }

        // Suppress the tally for runs where painting nothing is the expected
        // outcome — see `drop_tally_is_expected`.
        let base_font = font_info
            .map(|f| f.base_font.as_str())
            .unwrap_or("<system fallback>");
        if !drop_tally_is_expected(gs, base_font) {
            unicode_dropped.report(base_font, self);
        }

        // Return the magnitude of the accumulated advance along the active
        // writing axis. Callers that drive the text matrix forward consume
        // this as a scalar; in vertical mode the cursor advances in y but
        // the magnitude is identically meaningful to the matrix-update
        // helper (which itself handles the axis swap).
        // §9.4.4: the displacement is `tx × Th`, as the glyphs above were
        // placed; the caller moves the text matrix by exactly this.
        Ok(if wmode == 0 {
            x_cursor * h_scale
        } else {
            y_cursor
        })
    }
    /// Render text using direct CID-to-GID mapping, bypassing harfrust shaping.
    /// Used for CID subset fonts that have embedded data but no usable Unicode cmap.
    /// Per PDF spec section 9.7.4, CIDToGIDMap maps CIDs to glyph indices in the TrueType font.
    fn render_cid_direct(
        &self,
        pixmap: &mut Pixmap,
        bytes: &[u8],
        font_info: &crate::fonts::FontInfo,
        font_data: &Arc<Vec<u8>>,
        index: u32,
        paint: &Paint,
        base_transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Result<f32> {
        let font_size = gs.font_size;
        let h_scale = gs.horizontal_scaling / 100.0;

        // The font's own program is read once for the font; any other bytes
        // (a face the font does not own) are parsed for this run.
        let shared = EmbeddedFace::of(font_info, font_data, index);
        let local_face;
        let ttf_face: &ttf_parser::Face<'_> = match shared.as_deref() {
            Some(face) => &face.ttf_face,
            None => {
                local_face = parse_render_face(font_data, index).map_err(|e| {
                    Error::InvalidPdf(format!("Failed to parse embedded font: {}", e))
                })?;
                &local_face
            },
        };
        let outline_cache = shared.as_deref().map(|face| &face.outlines);
        let units_per_em = ttf_face.units_per_em() as f32;
        let scale = font_size / units_per_em;

        let text_transform = Transform::from_row(
            gs.text_matrix.a,
            gs.text_matrix.b,
            gs.text_matrix.c,
            gs.text_matrix.d,
            gs.text_matrix.e,
            gs.text_matrix.f,
        );
        let combined_base = base_transform.pre_concat(text_transform);

        let mut x_cursor: f32 = 0.0;
        let mut y_cursor: f32 = 0.0;
        let wmode = gs.text_wmode;
        // A glyph that paints nothing while the cursor still advances leaves an
        // invisible gap, and a caller cannot tell that from real whitespace
        //. Counted per run, reported once per font, so a broken font is
        // visible without one line per glyph.
        let mut dropped = GlyphDropTally::default();

        // Iterate over character codes from the raw bytes
        for (char_code, bytes_consumed) in TextCharIter::new(bytes, Some(font_info)) {
            // Map character code to GID based on font type:
            // - Type0 (CID-keyed) without CIDToGIDMap → CID is GID
            //   (Identity-H/Identity-V emission, the case our writer
            //   uses for CFF subsets re-embedded with a synthesised
            //   cmap). The cff_gid_map only applies when the font is
            //   a SIMPLE Type1/CFF font — i.e. `subtype != "Type0"`.
            // - CIDFontType2: CIDToGIDMap maps CID → GID.
            // - CFF simple font (Type1, non-Type0): cff_gid_map maps
            //   byte → GID.
            // - Simple TrueType: consult the embedded font's cmap
            //   directly (the PDF content byte is the cmap input
            //   under the font's declared encoding; ISO 32000-1
            //   §9.6.6.4).
            // - Default: identity mapping.
            // §9.7.5: an embedded /Encoding CMap maps the code to a CID
            // first; /CIDToGIDMap and /W are indexed by that CID.
            // For Identity-H/V and simple fonts the two are the same number.
            let cid = font_info.cid_of(char_code);
            let gid = if font_info.subtype == "Type0" {
                match &font_info.cid_to_gid_map {
                    Some(crate::fonts::CIDToGIDMap::Identity) => cid,
                    Some(crate::fonts::CIDToGIDMap::Explicit(map)) => {
                        *map.get(cid as usize).unwrap_or(&0)
                    },
                    // §9.7.4.2 (`docs/spec/pdf.md`:18641-18644): when the
                    // embedded CFF's Top DICT uses CIDFont operators, "the CIDs
                    // shall be used to determine the GID value for the glyph
                    // procedure using the charset table in the CFF program",
                    // and the NOTE at :18646 warns the two "may differ". Only
                    // when it does NOT use those operators (:18649-18650) may
                    // "the CIDs be used directly as GID values".
                    //
                    // Treating the CID as the GID unconditionally blanked every
                    // glyph of a CID-keyed subset whose charset renumbers: one
                    // headline asked for GID 13391 where the font maps that CID
                    // to GID 107, and 13391 is past the end of a 315-glyph
                    // CharStrings INDEX, so all 23 glyphs resolved to no
                    // outline and the line rendered blank.
                    None => font_info
                        .cff_cid_to_gid
                        .as_ref()
                        .and_then(|m| m.get(&cid).copied())
                        .unwrap_or(cid),
                }
            } else if let Some(cff_map) = font_info.cff_gid_map() {
                *cff_map.get(&(char_code as u8)).unwrap_or(&0)
            } else if font_info.cid_to_gid_map.is_none() {
                // A stand-in for a non-embedded Symbol or ZapfDingbats font
                // is keyed by the built-in codes; a code `/Differences`
                // renames is drawn through the built-in code of its name.
                let code = if font_info.embedded_font_data.is_none() {
                    font_info
                        .stand_in_symbol_code(char_code as u8)
                        .unwrap_or(char_code as u8)
                } else {
                    char_code as u8
                };
                font_info
                    .simple_truetype_gid(ttf_face, code)
                    .or_else(|| cmap_byte_to_gid(ttf_face, code).filter(|&gid| gid != 0))
                    .or_else(|| font_info.bullet_gid_for_unused(ttf_face, code))
                    .unwrap_or(0)
            } else {
                match &font_info.cid_to_gid_map {
                    Some(crate::fonts::CIDToGIDMap::Identity) => char_code as u16,
                    Some(crate::fonts::CIDToGIDMap::Explicit(map)) => {
                        *map.get(char_code as usize).unwrap_or(&0)
                    },
                    None => char_code as u16,
                }
            };
            // Get width from PDF metrics (horizontal) and vertical advance
            // + origin offset (vertical mode). Both lookups read from
            // FontInfo's hot caches; the vertical lookup is only consulted
            // when wmode==1, keeping the horizontal fast path unchanged.
            // Both take the code and map it to its CID themselves.
            let pdf_width = font_info.glyph_width(char_code);
            let x_advance = pdf_width * font_size / 1000.0;
            let (y_step, paint_origin_dx, paint_origin_dy) = if wmode == 1 {
                let m = font_info.vertical_metrics_for_code(char_code);
                (
                    m.w1y * font_size / 1000.0,
                    -m.v_x * font_size / 1000.0,
                    -m.v_y * font_size / 1000.0,
                )
            } else {
                (0.0, 0.0, 0.0)
            };

            // Get Unicode character for space/word-space detection.
            // Use '\0' as the sentinel for "no mapping" so that bytes without a
            // Unicode entry (e.g. ligatures and accented chars in symbolic TrueType
            // fonts that use the Mac Roman cmap path) are not silently treated as
            // spaces and dropped from the rendered output.
            // The ToUnicode CMap is keyed by the code (§9.10.3).
            let decoded = font_info.char_to_unicode_str(char_code);
            if matches!(decoded, Some(std::borrow::Cow::Owned(_))) {
                // A decode the font does not keep (a code past its table).
                crate::work::add(crate::work::Work::GlyphTextStrings, 1);
            }
            let char_at_pos = decoded.and_then(|text| text.chars().next()).unwrap_or('\0');

            // Draw glyph outline.
            //
            // Decide on the **outline**, never on a character inferred from the
            // glyph id. For a symbolic TrueType font with a byte-indexed (1,0)
            // cmap and no /Encoding, `char_at_pos` is not text: it is this
            // glyph id reverse-mapped through the font's own Macintosh subtable
            // and decoded as ASCII or Mac Roman — the subset's private glyph
            // ordering read through an encoding it was never expressing.
            //
            // Six byte values decode to whitespace that way: 0x09..0x0D become
            // TAB, LF, VT, FF and CR through the ASCII pass-through, and 0xCA
            // becomes U+00A0, the only whitespace in MAC_ROMAN_HIGH. Skipping
            // the paint on that basis discarded a perfectly good outline and
            // applied only its advance, silently. Subsets numbering their
            // glyphs from 0x01 upward are ordinary output from several
            // producers, so such a font lost most of its run.
            //
            // Nothing is needed in its place: a genuine whitespace glyph has an
            // empty outline, so `outline_glyph` produces no path and
            // `PathBuilder::finish` returns None — painting it is already a
            // no-op.
            //
            // GID 0 is painted. §9.7.4.2 (`pdf.md:18688`): "Every
            // CIDFont shall contain a glyph description for CID 0, which is
            // analogous to the .notdef character name in simple fonts", and
            // §9.7.6.3 twice makes drawing it mandatory — `pdf.md:19336`, "the
            // glyph for CID 0 shall be substituted from the associated
            // CIDFont", and `pdf.md:19329` for the missing-glyph case.
            // Suppressing it applied the advance and drew nothing, so a mapping
            // failure left an invisible gap that reads as whitespace
            // downstream — the worst of the three possible outcomes, because
            // nothing downstream can tell it from a space.
            //
            // The whitespace carve-out stays, and it is the reason this is not
            // a regression: a code the extractor reads as whitespace that also
            // maps to GID 0 must keep painting nothing, or a font missing its
            // space glyph turns every space into a .notdef box.
            let is_space = char_at_pos.is_whitespace();
            if gid != 0 || !is_space {
                {
                    let (outlined, path) = glyph_outline(outline_cache, ttf_face, gid);
                    // A space draws nothing and leaves no gap that the text
                    // does not have.
                    if !outlined && !is_space {
                        dropped.record("no outline", char_code, gid);
                    }
                    if outlined {
                        if let Some(path) = path.as_deref() {
                            let (rise_x, rise_y) = (0.0, gs.text_rise);
                            let px = (x_cursor + paint_origin_dx) * h_scale + rise_x;
                            let py = y_cursor + paint_origin_dy + rise_y;
                            let glyph_transform = combined_base
                                .pre_translate(px, py)
                                .pre_scale(scale * h_scale, scale);
                            paint_glyph_outline(
                                pixmap,
                                path,
                                paint,
                                gs,
                                glyph_transform,
                                scale,
                                clip_mask,
                            );
                        }
                    }
                }
            }

            // Per ISO 32000-1:2008 §9.3.3, Tw applies only to the
            // single-byte character code 32 — a 2-byte CID 32 (0x0020)
            // under Identity-H/V or another multi-byte CMap must not
            // take Tw.
            let word_space_eligible = bytes_consumed == 1 && char_code == 32;
            if wmode == 0 {
                x_cursor += x_advance + gs.char_space;
                if word_space_eligible {
                    x_cursor += gs.word_space;
                }
            } else {
                y_cursor += y_step + gs.char_space;
                if word_space_eligible {
                    y_cursor += gs.word_space;
                }
            }
        }
        if !drop_tally_is_expected(gs, &font_info.base_font) {
            dropped.report(&font_info.base_font, self);
        }

        // §9.4.4: the displacement is `tx × Th`, as the glyphs above were
        // placed; the caller moves the text matrix by exactly this.
        Ok(if wmode == 0 {
            x_cursor * h_scale
        } else {
            y_cursor
        })
    }

    /// Paint a Tj / TJ string with the glyphs of an embedded Type 1 program.
    ///
    /// The font's charstrings are interpreted into outlines by
    /// [`crate::fonts::type1_program::Type1Program`] and painted through the
    /// program's own `/FontMatrix` (ISO 32000-1:2008 §9.6.2; the Type 1
    /// specification, chapter 5, defines the matrix that maps glyph space to
    /// text space). Each byte resolves to a glyph name as §9.6.6.2
    /// prescribes for an embedded Type 1 font: `/Differences` first, then the
    /// named base encoding if the font dictionary supplies one, else the
    /// program's built-in encoding, else StandardEncoding. Advances come from
    /// the PDF's `/Widths` when present (§9.2.4) and from the charstring's own
    /// `hsbw` width otherwise.
    ///
    /// Programs are parsed once per font per rasteriser and cached on this
    /// object, keyed by the program bytes' address and length.
    fn render_type1_direct(
        &self,
        pixmap: &mut Pixmap,
        bytes: &[u8],
        font_info: &crate::fonts::FontInfo,
        paint: &Paint,
        base_transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Result<f32> {
        use crate::fonts::type1_program::PathOp;

        let program = font_info.type1_program().ok_or_else(|| {
            Error::InvalidPdf("embedded Type 1 program has no usable /CharStrings".to_string())
        })?;

        let font_size = gs.font_size;
        let h_scale = gs.horizontal_scaling / 100.0;
        let text_transform = Transform::from_row(
            gs.text_matrix.a,
            gs.text_matrix.b,
            gs.text_matrix.c,
            gs.text_matrix.d,
            gs.text_matrix.e,
            gs.text_matrix.f,
        );
        let combined_base = base_transform.pre_concat(text_transform);
        let m = program.font_matrix;
        let font_matrix = Transform::from_row(m[0], m[1], m[2], m[3], m[4], m[5]);
        // The linear scale the matrix applies, for the stroke-width and
        // anti-aliasing decisions `paint_glyph_outline` makes from it.
        let matrix_scale = (m[0] * m[3] - m[1] * m[2]).abs().sqrt().max(1e-6);

        let mut x_cursor: f32 = 0.0;
        let mut dropped = GlyphDropTally::default();

        for &code in bytes {
            let name = font_info.type1_glyph_name(code, &program);
            let glyph = name.as_deref().and_then(|n| program.shared_glyph(n));
            let pdf_width = font_info.get_glyph_width(u16::from(code));
            // §9.2.4: the advance is the PDF's /Widths entry; a font without
            // one falls back to the program's own hsbw width.
            let advance_text_space = match &glyph {
                Some(g) if !font_info.has_explicit_widths() => m[0] * g.advance,
                _ => pdf_width / 1000.0,
            };
            let x_advance = advance_text_space * font_size;

            match &glyph {
                Some(g) if !g.path.is_empty() => {
                    let mut pb = PathBuilder::new();
                    for op in &g.path {
                        match *op {
                            PathOp::MoveTo(x, y) => pb.move_to(x, y),
                            PathOp::LineTo(x, y) => pb.line_to(x, y),
                            PathOp::CurveTo(x1, y1, x2, y2, x, y) => {
                                pb.cubic_to(x1, y1, x2, y2, x, y)
                            },
                            PathOp::Close => pb.close(),
                        }
                    }
                    if let Some(path) = pb.finish() {
                        let px = x_cursor * h_scale;
                        let py = gs.text_rise;
                        let glyph_transform = combined_base
                            .pre_translate(px, py)
                            .pre_scale(font_size * h_scale, font_size)
                            .pre_concat(font_matrix);
                        paint_glyph_outline(
                            pixmap,
                            &path,
                            paint,
                            gs,
                            glyph_transform,
                            font_size * matrix_scale,
                            clip_mask,
                        );
                    }
                },
                Some(_) => {}, // a genuine blank glyph such as `space`
                None => {
                    if name.as_deref() != Some("space") {
                        dropped.record("no charstring", u32::from(code), 0);
                    }
                },
            }

            // §9.3.3: Tw applies to the single-byte code 32 only.
            x_cursor += x_advance + gs.char_space;
            if code == 32 {
                x_cursor += gs.word_space;
            }
        }
        if !drop_tally_is_expected(gs, &font_info.base_font) {
            dropped.report(&font_info.base_font, self);
        }
        // §9.4.4: the displacement is `tx × Th`, as the glyphs were placed.
        Ok(x_cursor * h_scale)
    }

    /// Paint a Tj / TJ string for an Adobe predefined CIDFont whose source
    /// PDF doesn't embed glyph outlines (ISO 32000-2 §9.7.5.2 — Ryumin-Light,
    /// GothicBBB-Medium, STSong-Light, MHei-Medium, HYSMyeongJo-Medium, …).
    ///
    /// Routes each CID through the appropriate Adobe character-collection
    /// table to a Unicode code point, then through Droid Sans Fallback's
    /// Unicode `cmap` to a glyph_id, then paints the outline. Advance widths
    /// come from the PDF's own metrics (`/W`, `/DW`) so the layout matches the
    /// original document even though the glyph shapes are sans-serif
    /// substitutes for whichever face the producer requested.
    ///
    /// When a CID has no Unicode mapping under the resolved collection (rare
    /// — both real-world fixtures probe every CID in the Adobe-Japan1 table
    /// without a miss) or when Droid Sans Fallback has no glyph for the
    /// resolved Unicode (sparse for archaic CJK ideographs at the edges of
    /// the Adobe collections), the paint is skipped but the advance is
    /// preserved so subsequent glyphs land at the correct text-space
    /// position.
    ///
    /// Honours vertical writing mode (`gs.text_wmode == 1`): the text cursor
    /// advances along y, the glyph origin is offset by the PDF's `(v_x, v_y)`
    /// from `/W2` / `/DW2`, and the glyph itself is painted with the same
    /// shape Droid Sans Fallback supplies (vertical-form variant glyphs are
    /// not provided — sans-serif glyph integrity is preferable to a blank
    /// column).
    #[cfg(feature = "cjk-render-fallback")]
    fn render_substituted_cjk(
        &self,
        pixmap: &mut Pixmap,
        bytes: &[u8],
        font_info: &crate::fonts::FontInfo,
        collection: crate::fonts::predefined_cidfont::CharacterCollection,
        paint: &Paint,
        base_transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Result<f32> {
        let face = match render_cjk_fallback_face() {
            Some(f) => f,
            None => {
                log::warn!(
                    "Font '{}': CJK predefined-CIDFont substitution unavailable — \
                     bundled Droid Sans Fallback face failed to load. Falling back \
                     to .notdef paint with advance-only.",
                    font_info.base_font
                );
                return self.measure_only_advance(bytes, font_info, gs);
            },
        };
        let ttf_face = &face.ttf_face;
        let font_size = gs.font_size;
        let h_scale = gs.horizontal_scaling / 100.0;
        let units_per_em = face.units_per_em;
        let scale = font_size / units_per_em;

        let text_transform = Transform::from_row(
            gs.text_matrix.a,
            gs.text_matrix.b,
            gs.text_matrix.c,
            gs.text_matrix.d,
            gs.text_matrix.e,
            gs.text_matrix.f,
        );
        let combined_base = base_transform.pre_concat(text_transform);

        let mut x_cursor: f32 = 0.0;
        let mut y_cursor: f32 = 0.0;
        let wmode = gs.text_wmode;

        let mut glyphs_painted: usize = 0;
        let mut glyphs_missing: usize = 0;

        for (char_code, bytes_consumed) in TextCharIter::new(bytes, Some(font_info)) {
            // code == CID holds by construction: the load-time gate in
            // `FontInfo::from_dict` only sets `cjk_substitution` when the
            // /Encoding resolved to `Encoding::Identity` (Identity-H/V or an
            // Adobe-collection identity CMap stream). Non-Identity predefined
            // CMaps (90ms-RKSJ-H, GBK-EUC-H, …) carry raw legacy multi-byte
            // codes and are never routed here.
            let cid = char_code as u16;

            // PDF advance metrics (font's own /W array) — paint position is
            // independent of the substituted glyph's native advance.
            let pdf_width = font_info.glyph_width(char_code);
            let x_advance = pdf_width * font_size / 1000.0;
            let (y_step, paint_origin_dx, paint_origin_dy) = if wmode == 1 {
                let m = font_info.vertical_metrics_for_code(char_code);
                (
                    m.w1y * font_size / 1000.0,
                    -m.v_x * font_size / 1000.0,
                    -m.v_y * font_size / 1000.0,
                )
            } else {
                (0.0, 0.0, 0.0)
            };

            // CID → Unicode → glyph_id. The PDF's CID is resolved to a
            // Unicode code point, then the bundled font's `cmap` maps that
            // point to a glyph_id. Source of the CID → Unicode mapping,
            // in priority order:
            //   1. the font's /ToUnicode CMap — authoritative for this
            //      font's CIDs (§9.10.2), and the only correct mapping for
            //      an Identity-encoded subset whose CIDs are not the Adobe
            //      collection's CIDs;
            //   2. the Adobe character collection table (e.g. UniJIS-UCS2-H
            //      for Adobe-Japan1) — the common case for the real
            //      predefined CIDFonts (Ryumin-Light, …) this substitution
            //      targets, which usually ship no /ToUnicode.
            // Either step can miss for CIDs outside both sources or Unicode
            // points outside Droid Sans Fallback's coverage — then we paint
            // nothing but still advance the cursor so the rest lands right.
            let mut gid: u16 = 0;
            let mut ch: char = '\0';
            let unicode = font_info
                .to_unicode
                .as_ref()
                .and_then(|lazy| lazy.get())
                .and_then(|cmap| cmap.get(&(cid as u32)).and_then(|s| s.chars().next()))
                .filter(|c| !matches!(*c, '\u{FFFD}' | '\u{FFFE}' | '\u{FFFF}'))
                .or_else(|| collection.cid_to_unicode(cid).and_then(char::from_u32));
            if let Some(c) = unicode {
                ch = c;
                if let Some(g) = ttf_face.glyph_index(c) {
                    gid = g.0;
                }
            }

            // Decide on the outline, not on the character.
            //
            // Skipping the paint when the character looks like whitespace was
            // an allocation saving — a space's glyph is a blank box and paints
            // nothing anyway. But `ch` here can be *inferred*: for a symbolic
            // TrueType font with a byte-indexed (1,0) cmap and no /Encoding it
            // is the glyph id reverse-mapped through the font's own Macintosh
            // subtable and decoded as ASCII or Mac Roman, which is the subset's
            // private glyph ordering read through an encoding it never
            // expressed. Six byte values decode to whitespace that way
            // (0x09..0x0D and 0xCA), and every glyph they address was silently
            // dropped with only its advance applied.
            //
            // A genuine whitespace glyph still costs nothing: its outline is
            // empty, so `outline_glyph` yields no path and `finish` returns
            // None. The saving was small; the data loss was not.
            //
            // GID 0 is painted here too: the substituted face's
            // .notdef makes a failed CID -> Unicode -> glyph chain visible
            // instead of leaving an advance-shaped hole. Whitespace is still
            // skipped, as in the other two arms.
            if gid != 0 || !ch.is_whitespace() {
                let mut pb = PathBuilder::new();
                let mut builder = SkiaOutlineBuilder(&mut pb);
                if ttf_face
                    .outline_glyph_counted(ttf_parser::GlyphId(gid), &mut builder)
                    .is_some()
                {
                    if let Some(path) = pb.finish() {
                        let (rise_x, rise_y) = (0.0, gs.text_rise);
                        let px = (x_cursor + paint_origin_dx) * h_scale + rise_x;
                        let py = y_cursor + paint_origin_dy + rise_y;
                        let glyph_transform = combined_base
                            .pre_translate(px, py)
                            .pre_scale(scale * h_scale, scale);
                        paint_glyph_outline(
                            pixmap,
                            &path,
                            paint,
                            gs,
                            glyph_transform,
                            scale,
                            clip_mask,
                        );
                        glyphs_painted += 1;
                    }
                }
            } else if !ch.is_whitespace() {
                // `ch` is the character this CID resolved to, or NUL when it
                // resolved to nothing. A genuine space is not a missing glyph —
                // its outline is empty, so there was never anything to paint —
                // which is the same rule the non-substituted path applies with
                // `!char_at_pos.is_whitespace()`.
                //
                // This read `!is_whitespace`, a binding that does not exist,
                // so `cjk-render-fallback` had never compiled: the whole
                // feature failed with E0425 the moment it was switched on, and
                // nothing in the default build reaches this function.
                glyphs_missing += 1;
            }

            // Per ISO 32000-1:2008 §9.3.3, Tw applies only to the
            // single-byte character code 32. This substitution path is
            // only reached for Identity-encoded CIDFonts (see the
            // `code == CID` comment above), which are always 2-byte, so
            // `bytes_consumed == 1` never holds today — kept explicit
            // (rather than dropping Tw unconditionally) so this stays
            // correct if this path is ever reached for a 1-byte codespace.
            let word_space_eligible = bytes_consumed == 1 && ch == ' ';
            if wmode == 0 {
                x_cursor += x_advance + gs.char_space;
                if word_space_eligible {
                    x_cursor += gs.word_space;
                }
            } else {
                y_cursor += y_step + gs.char_space;
                if word_space_eligible {
                    y_cursor += gs.word_space;
                }
            }
        }

        if glyphs_missing > 0 {
            log::debug!(
                "Font '{}': CJK substitution painted {} glyphs, skipped {} \
                 (no Unicode mapping or no glyph in Droid Sans Fallback)",
                font_info.base_font,
                glyphs_painted,
                glyphs_missing
            );
        }
        // §9.4.4: tx = ((w0·Tfs)+Tc+Tw)·Th, ty has no Th factor. The paint
        // loop above defers Th to the per-glyph `px` computation, so the
        // returned text-space advance applies it here — matching
        // `measure_text_bytes`, which this function falls back to when the
        // bundled face is unavailable.
        Ok(if wmode == 0 {
            x_cursor * h_scale
        } else {
            y_cursor
        })
    }

    /// Advance-only fallback used when CJK substitution is requested but the
    /// bundled face is unavailable (feature off at the include site, or the
    /// loader failed). Returns the cumulative advance along the active writing
    /// axis so downstream text continues at the correct position even though
    /// no glyph was painted.
    #[cfg(feature = "cjk-render-fallback")]
    fn measure_only_advance(
        &self,
        bytes: &[u8],
        font_info: &crate::fonts::FontInfo,
        gs: &GraphicsState,
    ) -> Result<f32> {
        Ok(measure_text_bytes(bytes, gs, Some(font_info)))
    }

    /// Fallback simple rendering if no font found: a box per character of
    /// `text`, decoded from the show string `bytes`.
    /// Returns the total horizontal advance in PDF points.
    #[allow(clippy::too_many_arguments)]
    fn render_text_fallback(
        &self,
        pixmap: &mut Pixmap,
        text: &str,
        bytes: &[u8],
        paint: &Paint,
        base_transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
    ) -> Result<f32> {
        // Just draw rectangles for now as very last resort
        let font_size = gs.font_size;
        let char_width = font_size * 0.6;
        let mut x_cursor: f32 = 0.0;
        let h_scale = gs.horizontal_scaling / 100.0;

        let text_transform = Transform::from_row(
            gs.text_matrix.a,
            gs.text_matrix.b,
            gs.text_matrix.c,
            gs.text_matrix.d,
            gs.text_matrix.e,
            gs.text_matrix.f,
        );
        let transform = base_transform.pre_concat(text_transform);

        // §9.3.3: Tw applies to the single-byte code 32 only. With one code
        // byte per character the codes line up with the characters; for any
        // other decoding there is no single-byte code to find.
        let single_byte = text.chars().count() == bytes.len();
        for (i, c) in text.chars().enumerate() {
            if !c.is_whitespace() {
                let mut pb = PathBuilder::new();
                // §9.4.4: Trm scales the glyph by Th as well as its advance.
                if let Some(rect) = tiny_skia::Rect::from_xywh(
                    x_cursor * h_scale,
                    0.0,
                    char_width * 0.8 * h_scale,
                    font_size * 0.8,
                ) {
                    pb.push_rect(rect);
                    if let Some(path) = pb.finish() {
                        paint_glyph_outline(pixmap, &path, paint, gs, transform, 1.0, clip_mask);
                    }
                }
            }

            // The advance is (w + Tc + Tw) × Th (§9.4.4), applied once at the
            // end.
            x_cursor += char_width + gs.char_space;
            if single_byte && bytes.get(i) == Some(&32) {
                x_cursor += gs.word_space;
            }
        }

        Ok(x_cursor * h_scale)
    }
}

impl Default for TextRasterizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute the PDF-spec text advance for `bytes` without painting,
/// returning the scalar magnitude along the active writing axis.
///
/// Mirrors the advance math in [`TextRasterizer::render_unicode_text`] but
/// without any glyph outline work. Per ISO 32000-1 §9.4.4:
///
/// - Horizontal mode (`gs.text_wmode == 0`):
///   `tx = ((w0 * Tfs) + Tc + Tw) * Th`
/// - Vertical mode (`gs.text_wmode == 1`):
///   `ty = (w1y * Tfs) + Tc + Tw`
///
/// `w0` / `w1y` are in 1000ths of an em, `Tfs` is the font size, `Tc` is
/// `char_space`, `Tw` is `word_space` (applied at the space CID 0x20), and
/// `Th` is `horizontal_scaling / 100` (used in horizontal mode only — per
/// §9.3.4 horizontal scaling is along the writing direction).
///
/// When no font metrics are available we fall back to a half-em estimate per
/// character — same constant `render_text_fallback` uses for the visible path,
/// so the suppressed branch stays consistent with the painted branch.
pub(crate) fn measure_text_bytes(
    bytes: &[u8],
    gs: &GraphicsState,
    font_info: Option<&crate::fonts::FontInfo>,
) -> f32 {
    let font_size = gs.font_size;
    let h_scale = gs.horizontal_scaling / 100.0;
    let wmode = gs.text_wmode;
    let mut advance: f32 = 0.0;

    if let Some(font) = font_info {
        // `char_codes_with_widths` keeps the segmentation identical to the
        // painted path's width lookups (UTF-8 CMaps are variable-width), so
        // the measured advance matches what rendering would have produced,
        // while still exposing each code's byte width for the Tw gate below.
        for (code, nbytes) in char_codes_with_widths(bytes, font) {
            // Per ISO 32000-1 §9.4.4 the advance formula differs by writing
            // mode:
            //   horizontal: tx = ((w0 * Tfs) + Tc + Tw) * Th
            //   vertical:   ty = (w1y * Tfs) + Tc + Tw       (NO Th)
            // Tz is defined as glyph stretching along the *horizontal*
            // direction only (§9.3.4); it does not scale vertical w1y or
            // vertical Tc / Tw.
            // Per §9.3.3, Tw applies only to the single-byte code 32 — a
            // 2-byte CID 0x0020 under Identity-H/V or another multi-byte
            // CMap must not take Tw. This also covers UTF-8-codespace CMaps:
            // a UTF-8 code 0x20 with width 1 is exactly the plain-ASCII-space
            // case Tw is meant to cover.
            let word_space_eligible = nbytes == 1 && code == 0x20;
            if wmode == 0 {
                // Glyph space to text space through the font matrix (§9.6.5):
                // 1/1000 for every font but Type 3, which declares its own.
                let glyph_adv = font.glyph_width(code) * font.font_matrix_a * font_size;
                advance += (glyph_adv + gs.char_space) * h_scale;
                if word_space_eligible {
                    advance += gs.word_space * h_scale;
                }
            } else {
                let w1y = font.vertical_metrics_for_code(code).w1y;
                let glyph_adv = w1y * font_size / 1000.0;
                advance += glyph_adv + gs.char_space;
                if word_space_eligible {
                    advance += gs.word_space;
                }
            }
        }
    } else {
        // No font info — half-em estimate per byte. Match the wmode-aware
        // arm above by omitting h_scale in vertical mode.
        let char_width = font_size * 0.6;
        for &b in bytes {
            if wmode == 0 {
                advance += (char_width + gs.char_space) * h_scale;
                if b == 0x20 {
                    advance += gs.word_space * h_scale;
                }
            } else {
                advance += char_width + gs.char_space;
                if b == 0x20 {
                    advance += gs.word_space;
                }
            }
        }
    }
    advance
}

#[cfg(test)]
#[path = "_tests/text_rasterizer__tests.rs"]
mod tests;
