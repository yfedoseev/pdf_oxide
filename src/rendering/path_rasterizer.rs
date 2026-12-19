//! Path rasterizer - renders PDF paths using tiny-skia.

use super::{
    create_fill_paint, create_stroke_paint, guarded_fill_path, guarded_stroke_path,
    paint_with_nonsep_blend, pdf_blend_mode_is_nonseparable,
};
use crate::content::GraphicsState;
use tiny_skia::{FillRule, LineCap, LineJoin, Path, Pixmap, Stroke, Transform};

/// Rasterizer for PDF path operations.
pub struct PathRasterizer {
    /// Draw sub-pixel strokes as solid one-pixel lines
    /// (`RenderOptions::thin_lines_at_least_one_pixel`).
    thin_line_floor: bool,
}

impl PathRasterizer {
    /// Create a new path rasterizer.
    pub fn new() -> Self {
        Self {
            thin_line_floor: false,
        }
    }

    /// A path rasterizer that draws strokes thinner than one device pixel as
    /// solid one-pixel lines when `thin_line_floor` is set.
    pub fn with_thin_line_floor(thin_line_floor: bool) -> Self {
        Self { thin_line_floor }
    }

    /// Fill a path with the current fill color.
    #[allow(dead_code)]
    pub fn fill_path(
        &self,
        pixmap: &mut Pixmap,
        path: &Path,
        transform: Transform,
        gs: &GraphicsState,
        fill_rule: FillRule,
    ) {
        let paint = create_fill_paint(gs, &gs.blend_mode);
        guarded_fill_path(pixmap, path, &paint, fill_rule, transform, None);
    }

    /// Stroke a path with the current stroke color and line style.
    #[allow(dead_code)]
    pub fn stroke_path(
        &self,
        pixmap: &mut Pixmap,
        path: &Path,
        transform: Transform,
        gs: &GraphicsState,
    ) {
        let paint = create_stroke_paint(gs, &gs.blend_mode);

        let dash = if !gs.dash_pattern.0.is_empty() {
            tiny_skia::StrokeDash::new(gs.dash_pattern.0.clone(), gs.dash_pattern.1)
        } else {
            None
        };

        let stroke = Stroke {
            width: gs.line_width,
            line_cap: self.pdf_line_cap_to_skia(gs.line_cap),
            line_join: self.pdf_line_join_to_skia(gs.line_join),
            miter_limit: gs.miter_limit,
            dash,
        };

        guarded_stroke_path(pixmap, path, &paint, &stroke, transform, None, self.thin_line_floor);
    }

    /// Fill a path with optional clip mask.
    pub fn fill_path_clipped(
        &self,
        pixmap: &mut Pixmap,
        path: &tiny_skia::Path,
        transform: Transform,
        gs: &GraphicsState,
        fill_rule: FillRule,
        clip_mask: Option<&tiny_skia::Mask>,
    ) {
        // NOTE: do NOT compute `path.clone().transform(transform)` here just for
        // logging. Vector figures (scatter / contour plots embedded as Form
        // XObjects) trigger this path tens of thousands of times per page, and
        // cloning + retransforming the path on every call dominated the render
        // time on vector-heavy PDFs (~240 s/page → seconds). Bounds are cheap;
        // pixel_bounds are computed only when the debug log level is active.
        if log::log_enabled!(log::Level::Debug) {
            let bounds = path.bounds();
            let pixel_bounds = path.clone().transform(transform).map(|p| p.bounds());
            log::debug!(
                "PathRasterizer::fill_path: color={:?}, alpha={}, bounds={:?}, pixel_bounds={:?}",
                gs.fill_color_rgb,
                gs.fill_alpha,
                bounds,
                pixel_bounds
            );
        }

        // §11.3.5 non-separable blend modes have no native tiny_skia
        // counterpart. Route through the out-of-band path: render with
        // Normal blending into a scratch pixmap, then per-pixel compose
        // into the destination via HSL/HSY algorithm.
        if let Some(mode) = pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            let paint = create_fill_paint(gs, "Normal");
            paint_with_nonsep_blend(pixmap, mode, |scratch| {
                guarded_fill_path(scratch, path, &paint, fill_rule, transform, clip_mask);
            });
            return;
        }

        let paint = create_fill_paint(gs, &gs.blend_mode);
        guarded_fill_path(pixmap, path, &paint, fill_rule, transform, clip_mask);
    }

    /// Stroke a path with optional clip mask.
    pub fn stroke_path_clipped(
        &self,
        pixmap: &mut Pixmap,
        path: &Path,
        transform: Transform,
        gs: &GraphicsState,
        clip_mask: Option<&tiny_skia::Mask>,
    ) {
        // See fill_path_clipped: skip the expensive transformed-bounds compute
        // unless debug logging is enabled.
        if log::log_enabled!(log::Level::Debug) {
            let bounds = path.bounds();
            let pixel_bounds = path.clone().transform(transform).map(|p| p.bounds());
            log::debug!(
                "PathRasterizer::stroke_path: color={:?}, alpha={}, bounds={:?}, pixel_bounds={:?}",
                gs.stroke_color_rgb,
                gs.stroke_alpha,
                bounds,
                pixel_bounds
            );
        }

        // §10.6.5 automatic stroke adjustment: with /SA true, a stroke made of
        // axis-aligned lines is drawn in device space at a whole number of pixels
        // wide, placed on the pixel grid (its dash lengths scaled with it).
        let adjusted = adjusted_stroke(path, transform, gs);
        let (path, transform, width, dash) = match &adjusted {
            Some((p, w, scale)) => (p, Transform::identity(), *w, stroke_dash(gs, *scale)),
            None => (path, transform, gs.line_width, stroke_dash(gs, 1.0)),
        };

        let stroke = Stroke {
            width,
            line_cap: self.pdf_line_cap_to_skia(gs.line_cap),
            line_join: self.pdf_line_join_to_skia(gs.line_join),
            miter_limit: gs.miter_limit,
            dash,
        };

        // §11.3.5 non-separable blend modes go through the
        // out-of-band scratch + HSL/HSY compose path.
        if let Some(mode) = pdf_blend_mode_is_nonseparable(&gs.blend_mode) {
            let paint = create_stroke_paint(gs, "Normal");
            paint_with_nonsep_blend(pixmap, mode, |scratch| {
                guarded_stroke_path(
                    scratch,
                    path,
                    &paint,
                    &stroke,
                    transform,
                    clip_mask,
                    self.thin_line_floor,
                );
            });
            return;
        }

        let paint = create_stroke_paint(gs, &gs.blend_mode);
        guarded_stroke_path(
            pixmap,
            path,
            &paint,
            &stroke,
            transform,
            clip_mask,
            self.thin_line_floor,
        );
    }

    /// Convert PDF line cap style to tiny-skia.
    fn pdf_line_cap_to_skia(&self, cap: u8) -> LineCap {
        match cap {
            0 => LineCap::Butt,
            1 => LineCap::Round,
            2 => LineCap::Square,
            _ => LineCap::Butt,
        }
    }

    /// Convert PDF line join style to tiny-skia.
    fn pdf_line_join_to_skia(&self, join: u8) -> LineJoin {
        match join {
            0 => LineJoin::Miter,
            1 => LineJoin::Round,
            2 => LineJoin::Bevel,
            _ => LineJoin::Miter,
        }
    }
}

/// The stroke of `path` under `/SA true` (§10.6.5) as its device-space outline, its
/// width, and the scale from user space to device pixels (which a dash pattern, kept
/// in user space, is multiplied by), or `None` when it is not adjusted (`/SA false`,
/// or a path that is not made of axis-aligned lines). Every place that rasterises a
/// stroke asks this, so the visible paint, its knockout clip and the separation
/// plates agree.
pub(crate) fn adjusted_stroke(
    path: &Path,
    transform: Transform,
    gs: &GraphicsState,
) -> Option<(Path, f32, f32)> {
    gs.stroke_adjust
        .then(|| stroke_adjusted(path, transform, gs.line_width))
        .flatten()
}

/// The dash of a stroke: the graphics state's pattern, in user space, or scaled by
/// `scale` when the stroke is drawn in device space (an adjusted one).
pub(crate) fn stroke_dash(gs: &GraphicsState, scale: f32) -> Option<tiny_skia::StrokeDash> {
    if gs.dash_pattern.0.is_empty() {
        return None;
    }
    tiny_skia::StrokeDash::new(
        gs.dash_pattern.0.iter().map(|d| d * scale).collect(),
        gs.dash_pattern.1 * scale,
    )
}

/// The path of a stroke under `/SA true`, in device space, the width to stroke it at,
/// in device pixels, and the scale to device pixels (ISO 32000-1 §10.6.5).
///
/// "The line width and the coordinates of a stroke shall automatically be adjusted
/// as necessary to produce lines of uniform thickness. The thickness shall be as
/// near as possible to the requested line width -- no more than half a pixel
/// different"; a width under half a pixel is "a single-pixel line". So the width is
/// the requested one rounded to whole pixels (one at least), and each horizontal or
/// vertical line is moved onto the pixel grid: onto a pixel's middle for an odd
/// width, onto a pixel boundary for an even one, so that it covers whole pixels.
///
/// Only a path of straight lines that are horizontal or vertical on the device is
/// adjusted (rules, table borders, boxes, which are what the adjustment is for),
/// under a transform that keeps them so: one that scales and translates, or one
/// that also turns by a quarter (a page's `/Rotate 90` or `270`, §8.3.2.3, swaps
/// the axes and keeps every such line axis-aligned), with the same scale on both
/// axes. Any other path or transform, a curve, a slanted line, a turn by another
/// angle, is `None` and drawn as it is (§10.6.5 asks for adjustment "as
/// necessary" and gives no rule for those).
fn stroke_adjusted(path: &Path, transform: Transform, line_width: f32) -> Option<(Path, f32, f32)> {
    use tiny_skia::PathSegment;
    let tiny = |v: f32, of: f32| v.abs() <= 1e-6 * of.max(1e-6);
    let size = transform
        .sx
        .abs()
        .max(transform.sy.abs())
        .max(transform.kx.abs())
        .max(transform.ky.abs());
    let (a, b) = if tiny(transform.kx, size) && tiny(transform.ky, size) {
        (transform.sx.abs(), transform.sy.abs())
    } else if tiny(transform.sx, size) && tiny(transform.sy, size) {
        (transform.kx.abs(), transform.ky.abs())
    } else {
        return None;
    };
    let scale = a;
    if (b - scale).abs() > 1e-3 * scale.max(1e-6) {
        return None;
    }
    let device_width = line_width * scale;
    if !device_width.is_finite() || device_width <= 0.0 {
        return None;
    }
    let width = device_width.round().max(1.0);
    let odd = (width as i64) % 2 == 1;
    let snap = |c: f32| if odd { c.floor() + 0.5 } else { c.round() };

    // The subpaths as device-space points.
    struct Sub {
        points: Vec<tiny_skia::Point>,
        closed: bool,
    }
    let mut subs: Vec<Sub> = Vec::new();
    let map = |p: tiny_skia::Point| {
        tiny_skia::Point::from_xy(
            p.x * transform.sx + p.y * transform.kx + transform.tx,
            p.x * transform.ky + p.y * transform.sy + transform.ty,
        )
    };
    for segment in path.segments() {
        match segment {
            PathSegment::MoveTo(p) => subs.push(Sub {
                points: vec![map(p)],
                closed: false,
            }),
            PathSegment::LineTo(p) => subs.last_mut()?.points.push(map(p)),
            PathSegment::Close => subs.last_mut()?.closed = true,
            PathSegment::QuadTo(..) | PathSegment::CubicTo(..) => return None,
        }
    }
    const EPS: f32 = 1e-3;
    let mut builder = tiny_skia::PathBuilder::new();
    for sub in &subs {
        let n = sub.points.len();
        if n < 2
            || sub
                .points
                .iter()
                .any(|p| !p.x.is_finite() || !p.y.is_finite())
        {
            return None;
        }
        // Whether the segment from point `i` to the next is vertical or
        // horizontal; every segment must be one of the two.
        let segments = if sub.closed { n } else { n - 1 };
        let mut vertical = vec![false; segments];
        let mut horizontal = vec![false; segments];
        for i in 0..segments {
            let (a, b) = (sub.points[i], sub.points[(i + 1) % n]);
            let (dx, dy) = ((b.x - a.x).abs(), (b.y - a.y).abs());
            vertical[i] = dx < EPS;
            horizontal[i] = dy < EPS;
            if !vertical[i] && !horizontal[i] {
                return None;
            }
        }
        for (i, p) in sub.points.iter().enumerate() {
            // The segments that meet at this point: the one leaving it and the one
            // arriving.
            let leaving = (i < segments).then_some(i);
            let arriving = if i > 0 {
                Some(i - 1)
            } else if sub.closed {
                Some(segments - 1)
            } else {
                None
            };
            let touches = |flags: &[bool]| {
                leaving.is_some_and(|s| flags[s]) || arriving.is_some_and(|s| flags[s])
            };
            let x = if touches(&vertical) { snap(p.x) } else { p.x };
            let y = if touches(&horizontal) { snap(p.y) } else { p.y };
            if i == 0 {
                builder.move_to(x, y);
            } else {
                builder.line_to(x, y);
            }
        }
        if sub.closed {
            builder.close();
        }
    }
    builder.finish().map(|p| (p, width, scale))
}

impl Default for PathRasterizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_path_rasterizer_new() {
        let rasterizer = PathRasterizer::new();
        // Just verify it can be created
        assert_eq!(rasterizer.pdf_line_cap_to_skia(0), LineCap::Butt);
    }

    #[test]
    fn test_line_cap_conversion() {
        let rasterizer = PathRasterizer::new();
        assert_eq!(rasterizer.pdf_line_cap_to_skia(0), LineCap::Butt);
        assert_eq!(rasterizer.pdf_line_cap_to_skia(1), LineCap::Round);
        assert_eq!(rasterizer.pdf_line_cap_to_skia(2), LineCap::Square);
        assert_eq!(rasterizer.pdf_line_cap_to_skia(99), LineCap::Butt); // Unknown defaults to Butt
    }

    #[test]
    fn test_line_join_conversion() {
        let rasterizer = PathRasterizer::new();
        assert_eq!(rasterizer.pdf_line_join_to_skia(0), LineJoin::Miter);
        assert_eq!(rasterizer.pdf_line_join_to_skia(1), LineJoin::Round);
        assert_eq!(rasterizer.pdf_line_join_to_skia(2), LineJoin::Bevel);
    }
}
