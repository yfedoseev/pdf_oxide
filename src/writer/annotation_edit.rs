//! Reading and changing an [`Annotation`] that is already built, whatever its
//! kind.

use super::annotation_builder::Annotation;
use crate::annotation_types::AnnotationColor;
use crate::geometry::Rect;

impl Annotation {
    /// The text of the annotation (`/Contents`, Table 164).
    pub(crate) fn contents(&self) -> Option<&str> {
        match self {
            Self::Text(a) => Some(&a.contents),
            Self::FreeText(a) => Some(&a.contents),
            Self::TextMarkup(a) => a.contents.as_deref(),
            Self::Line(a) => a.contents.as_deref(),
            Self::Shape(a) => a.contents.as_deref(),
            Self::Polygon(a) => a.contents.as_deref(),
            Self::Ink(a) => a.contents.as_deref(),
            Self::Stamp(a) => a.contents.as_deref(),
            Self::Caret(a) => a.contents.as_deref(),
            Self::FileAttachment(a) => a.contents.as_deref(),
            Self::Redact(a) => a.contents.as_deref(),
            Self::Watermark(a) => a.contents.as_deref(),
            Self::Sound(a) => a.contents.as_deref(),
            Self::Movie(a) => a.contents.as_deref(),
            Self::Screen(a) => a.contents.as_deref(),
            Self::ThreeD(a) => a.contents.as_deref(),
            Self::RichMedia(a) => a.contents.as_deref(),
            Self::Link(_) | Self::Popup(_) => None,
        }
    }

    /// Set the text. Returns `false`, changing nothing, for a kind that is
    /// written without one.
    pub(crate) fn set_contents(&mut self, text: String) -> bool {
        match self {
            Self::Text(a) => a.contents = text,
            Self::FreeText(a) => {
                a.contents = text;
                // The rich text says what the old contents said, and a viewer
                // would prefer it (Table 174).
                a.rich_text = None;
            },
            Self::TextMarkup(a) => a.contents = Some(text),
            Self::Line(a) => a.contents = Some(text),
            Self::Shape(a) => a.contents = Some(text),
            Self::Polygon(a) => a.contents = Some(text),
            Self::Ink(a) => a.contents = Some(text),
            Self::Stamp(a) => a.contents = Some(text),
            Self::Caret(a) => a.contents = Some(text),
            Self::FileAttachment(a) => a.contents = Some(text),
            Self::Redact(a) => a.contents = Some(text),
            Self::Watermark(a) => a.contents = Some(text),
            Self::Sound(a) => a.contents = Some(text),
            Self::Movie(a) => a.contents = Some(text),
            Self::Screen(a) => a.contents = Some(text),
            Self::ThreeD(a) => a.contents = Some(text),
            Self::RichMedia(a) => a.contents = Some(text),
            Self::Link(_) | Self::Popup(_) => return false,
        }
        true
    }

    /// The colour of the annotation as RGB, `None` without one.
    pub(crate) fn color(&self) -> Option<(f32, f32, f32)> {
        let color = match self {
            Self::Link(a) => return a.color,
            Self::Watermark(a) => return Some(a.color),
            Self::Text(a) => a.color.as_ref(),
            Self::FreeText(a) => a.color.as_ref(),
            Self::TextMarkup(a) => a.color.as_ref(),
            Self::Line(a) => a.color.as_ref(),
            Self::Shape(a) => a.color.as_ref(),
            Self::Polygon(a) => a.color.as_ref(),
            Self::Ink(a) => a.color.as_ref(),
            Self::Caret(a) => a.color.as_ref(),
            Self::FileAttachment(a) => a.color.as_ref(),
            _ => None,
        };
        match *color? {
            AnnotationColor::None => None,
            AnnotationColor::Gray(g) => Some((g, g, g)),
            AnnotationColor::Rgb(r, g, b) => Some((r, g, b)),
            // §10.3.5
            AnnotationColor::Cmyk(c, m, y, k) => {
                let light = |ink: f32| 1.0 - (ink + k).min(1.0);
                Some((light(c), light(m), light(y)))
            },
        }
    }

    /// Set the colour, or take it away. Returns `false`, changing nothing,
    /// for a kind that is written without one.
    pub(crate) fn set_color(&mut self, rgb: Option<(f32, f32, f32)>) -> bool {
        let color = rgb.map(|(r, g, b)| AnnotationColor::Rgb(r, g, b));
        match self {
            Self::Link(a) => a.color = rgb,
            Self::Watermark(a) => match rgb {
                Some(rgb) => a.color = rgb,
                None => return false,
            },
            Self::Text(a) => a.color = color,
            Self::FreeText(a) => a.color = color,
            Self::TextMarkup(a) => a.color = color,
            Self::Line(a) => a.color = color,
            Self::Shape(a) => a.color = color,
            Self::Polygon(a) => a.color = color,
            Self::Ink(a) => a.color = color,
            Self::Caret(a) => a.color = color,
            Self::FileAttachment(a) => a.color = color,
            Self::Stamp(_)
            | Self::Popup(_)
            | Self::Redact(_)
            | Self::Sound(_)
            | Self::Movie(_)
            | Self::Screen(_)
            | Self::ThreeD(_)
            | Self::RichMedia(_) => return false,
        }
        true
    }

    /// Move and resize the annotation to `rect`. The points it is made of go
    /// with it: a line's ends, a polygon's vertices, the strokes of an ink
    /// annotation, the quadrilaterals of a marked text.
    pub(crate) fn set_rect(&mut self, rect: Rect) {
        let old = self.rect();
        let map = RectMap::between(old, rect);
        match self {
            Self::Link(a) => {
                a.rect = rect;
                for point in a
                    .quad_points
                    .iter_mut()
                    .flat_map(|q| q.as_chunks_mut::<2>().0)
                {
                    point[0] = map.x.apply(f64::from(point[0])) as f32;
                    point[1] = map.y.apply(f64::from(point[1])) as f32;
                }
            },
            Self::TextMarkup(a) => {
                a.rect = rect;
                a.quad_points
                    .iter_mut()
                    .for_each(|quad| map.move_flat(quad));
            },
            Self::Redact(a) => {
                a.rect = rect;
                let quads = a.quad_points.iter_mut().flatten();
                quads.for_each(|quad| map.move_flat(quad));
            },
            Self::FreeText(a) => {
                a.rect = rect;
                if let Some(line) = &mut a.callout_line {
                    map.move_flat(line);
                }
            },
            Self::Line(a) => move_points(old, rect, [&mut a.start, &mut a.end]),
            Self::Polygon(a) => move_points(old, rect, &mut a.vertices),
            Self::Ink(a) => move_points(old, rect, a.strokes.iter_mut().flatten()),
            Self::Text(a) => a.rect = rect,
            Self::Shape(a) => a.rect = rect,
            Self::Stamp(a) => a.rect = rect,
            Self::Popup(a) => a.rect = rect,
            Self::Caret(a) => a.rect = rect,
            Self::FileAttachment(a) => a.rect = rect,
            Self::Watermark(a) => a.rect = rect,
            Self::Sound(a) => a.rect = rect,
            Self::Movie(a) => a.rect = rect,
            Self::Screen(a) => a.rect = rect,
            Self::ThreeD(a) => a.rect = rect,
            Self::RichMedia(a) => a.rect = rect,
        }
    }
}

/// Move `points`, whose annotation has the rectangle `old` computed from them
/// with a margin, so that the rectangle becomes `new`. A rectangle smaller
/// than the margins gathers the points at its middle.
fn move_points<'a>(old: Rect, new: Rect, points: impl IntoIterator<Item = &'a mut (f64, f64)>) {
    let points: Vec<_> = points.into_iter().collect();
    let (Some(x), Some(y)) = (
        Span::around(points.iter().map(|p| p.0)),
        Span::around(points.iter().map(|p| p.1)),
    ) else {
        return;
    };
    let map = RectMap {
        x: x.onto(Span::of_width(new).inset(x.start - f64::from(old.x))),
        y: y.onto(Span::of_height(new).inset(y.start - f64::from(old.y))),
    };
    for point in points {
        *point = (map.x.apply(point.0), map.y.apply(point.1));
    }
}

/// From where one rectangle's points lie to where another's do.
struct RectMap {
    x: AxisMap,
    y: AxisMap,
}

impl RectMap {
    fn between(old: Rect, new: Rect) -> Self {
        Self {
            x: Span::of_width(old).onto(Span::of_width(new)),
            y: Span::of_height(old).onto(Span::of_height(new)),
        }
    }

    /// Move the points of `x1 y1 x2 y2 …`.
    fn move_flat(&self, coordinates: &mut [f64]) {
        for point in coordinates.as_chunks_mut::<2>().0 {
            point[0] = self.x.apply(point[0]);
            point[1] = self.y.apply(point[1]);
        }
    }
}

struct AxisMap {
    from: f64,
    to: f64,
    scale: f64,
}

impl AxisMap {
    fn apply(&self, at: f64) -> f64 {
        self.to + (at - self.from) * self.scale
    }
}

#[derive(Clone, Copy)]
struct Span {
    start: f64,
    length: f64,
}

impl Span {
    fn of_width(rect: Rect) -> Self {
        Self {
            start: f64::from(rect.x),
            length: f64::from(rect.width),
        }
    }

    fn of_height(rect: Rect) -> Self {
        Self {
            start: f64::from(rect.y),
            length: f64::from(rect.height),
        }
    }

    /// The span that `values` cover, `None` without a value.
    fn around(values: impl Iterator<Item = f64>) -> Option<Self> {
        let (start, end) = values.fold(None, |span, v| match span {
            None => Some((v, v)),
            Some((start, end)) => Some((v.min(start), v.max(end))),
        })?;
        Some(Self {
            start,
            length: end - start,
        })
    }

    fn inset(self, margin: f64) -> Self {
        let margin = margin.min(self.length / 2.0);
        Self {
            start: self.start + margin,
            length: self.length - 2.0 * margin,
        }
    }

    /// The map of this span onto `new`. A span without a length goes to the
    /// middle.
    fn onto(self, new: Self) -> AxisMap {
        if self.length > 0.0 {
            AxisMap {
                from: self.start,
                to: new.start,
                scale: new.length / self.length,
            }
        } else {
            AxisMap {
                from: self.start,
                to: new.start + new.length / 2.0,
                scale: 1.0,
            }
        }
    }
}
