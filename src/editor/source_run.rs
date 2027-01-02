//! Where a run of text read from a page stands in the page's user space.

use crate::document::PdfDocument;
use crate::error::Result;
use crate::extractors::replaced_text::{ReplacedRun, ReplacedText};
use crate::geometry::Rect;
use crate::layout::TextSpan;
use crate::redaction::region::Axis;
use crate::redaction::RedactionRegion;

/// How the box of a text element read from a page lies in user space.
///
/// The box of an upright run is its place. The box of a turned one is measured
/// along the run (ISO 32000-1:2008 §9.4.4), and on a page shown with `/Rotate`
/// (§7.7.3.3) a box may be in the frame the page is shown in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SourceRun {
    /// The angle of the baseline in user space, in degrees.
    angle: f32,
    /// Whether the glyphs are mirrored at their baseline.
    mirrored: bool,
    /// Whether the run goes back from its start, and whether its glyphs hang from its
    /// baseline: a negative size does both, a negative scale the first (§9.4.4).
    goes_back: bool,
    hangs: bool,
    /// The page rotation the box has been turned by, clockwise.
    turned: i32,
    /// The page's media box.
    page: Rect,
    /// The places of the other glyphs its text stands for (`/ActualText`, §14.9.4): on
    /// other lines, or farther along. Each with what to redact to take it away.
    elsewhere: Vec<(RedactionRegion, RedactionRegion)>,
    /// The boxes of its glyphs that its own box does not have, in the frame of that box
    /// ([`TextSpan::boxes_past_the_end`]).
    past_pen: Vec<Rect>,
    /// Whether it stands for glyphs whose places are not all known one by one.
    is_unsure: bool,
}

impl SourceRun {
    /// A run whose box is its place in user space.
    pub(crate) const UPRIGHT: Self = Self {
        angle: 0.0,
        mirrored: false,
        goes_back: false,
        hangs: false,
        turned: 0,
        page: Rect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        },
        elsewhere: Vec::new(),
        past_pen: Vec::new(),
        is_unsure: false,
    };

    /// How a run found in the page's content lies on it.
    pub(crate) fn drawn_at(run: &ReplacedRun) -> Self {
        Self {
            angle: run.rotation_degrees,
            mirrored: run.mirrored,
            goes_back: run.goes_back,
            hangs: run.hangs,
            ..Self::UPRIGHT
        }
    }

    /// How `span`, read from a page with this media box, lies on it.
    pub(crate) fn of(span: &TextSpan, media_box: Rect) -> Self {
        // The box of vertical writing is its place whatever the sign of its size.
        let is_negative = |value: f32| span.wmode == 0 && value < 0.0;
        let hangs = is_negative(span.font_size);
        Self {
            goes_back: hangs != is_negative(span.horizontal_scaling),
            hangs,
            angle: span.rotation_degrees,
            mirrored: span.mirrored,
            turned: span.page_rotation_applied.rem_euclid(360),
            page: media_box,
            elsewhere: Vec::new(),
            past_pen: span.boxes_past_the_end(),
            is_unsure: false,
        }
    }

    /// Takes in the glyphs of `read_here`, the texts that are read where the run with this
    /// box is: its text stands for them as well.
    fn take_in(&mut self, bbox: &Rect, read_here: &[&ReplacedText], looks: &mut usize) {
        self.is_unsure |= read_here.is_empty() || read_here.iter().any(|text| text.is_cut);
        let is_in = |inner: &RedactionRegion, outer: &RedactionRegion| {
            let ([x0, y0, x1, y1], [left, low, right, high]) = (inner.bbox, outer.bbox);
            const SLACK: f32 = 0.01;
            outer.quad.is_none()
                && x0 >= left - SLACK
                && y0 >= low - SLACK
                && x1 <= right + SLACK
                && y1 <= high + SLACK
        };
        let own = self.regions_of_box(bbox, WHOLE);
        self.elsewhere = read_here
            .iter()
            .flat_map(|text| &text.runs)
            .flat_map(|run| {
                let drawn = Self::drawn_at(run);
                let areas = drawn.regions_of_box(&run.bbox, WHOLE);
                areas
                    .into_iter()
                    .zip(drawn.regions_of_box(&run.bbox, ON_ITS_LINE))
            })
            .filter(|(area, _)| !own.iter().any(|own| is_in(area, own)))
            .take(*looks / LOOKS_PER_REGION)
            .collect();
        *looks -= self.elsewhere.len() * LOOKS_PER_REGION;
        self.is_unsure |= *looks < LOOKS_PER_REGION;
    }

    /// Whether the first glyphs of `text` are drawn within the run with this box.
    fn holds_start_of(&self, bbox: &Rect, text: &ReplacedText) -> bool {
        let Some(first) = text.runs.first() else {
            return false;
        };
        let (right, up) = (first.bbox.width / 2.0, first.bbox.height / 2.0);
        let (x, y) = match Self::drawn_at(first).matrix(&first.bbox) {
            Some([a, b, c, d, e, f]) => (a * right + c * up + e, b * right + d * up + f),
            None => (first.bbox.x + right, first.bbox.y + up),
        };
        // The matrix of a run turns and mirrors, and no more: its inverse is its transpose.
        let (along, above) = match self.matrix(bbox) {
            Some([a, b, c, d, e, f]) => {
                let (x, y) = (x - e, y - f);
                (a * x + b * y, c * x + d * y)
            },
            None => (x - bbox.x, y - bbox.y),
        };
        0.0 < along && along < bbox.width.abs() && 0.0 < above && above < bbox.height.abs()
    }

    /// Gives each of the runs with these boxes the texts of a page that are read in it.
    fn share_out(runs: &mut [(&mut Self, Rect)], texts: &[ReplacedText]) {
        let mut by_place = TextsByPlace::of(texts);
        // The texts that may be those of each run, by their number.
        let read_in: Vec<Option<Vec<usize>>> = runs
            .iter()
            .map(|(run, bbox)| by_place.read_in(&run.regions_of_box(bbox, WHOLE)))
            .collect();
        let mut claims = vec![Claims::default(); texts.len()];
        for ((run, bbox), read_here) in runs.iter().zip(&read_in) {
            for &at in read_here.iter().flatten() {
                claims[at].all += 1;
                claims[at].of_start += usize::from(run.holds_start_of(bbox, &texts[at]));
            }
        }
        for ((run, bbox), read_here) in runs.iter_mut().zip(read_in) {
            let Some(mut read_here) = read_here else {
                run.is_unsure = true;
                continue;
            };
            // Where two runs touch, a text is read at the end of the one and the start of the
            // other. It is that of the run its glyphs begin in.
            read_here
                .retain(|&at| claims[at].of_start == 0 || run.holds_start_of(bbox, &texts[at]));
            run.is_unsure = read_here
                .iter()
                .any(|&at| claims[at].of_start == 0 && claims[at].all > 1);
            let read_here: Vec<_> = read_here.into_iter().map(|at| &texts[at]).collect();
            run.take_in(bbox, &read_here, &mut by_place.looks);
        }
    }

    /// Whether it stands for glyphs whose places are not all known one by one: to take its
    /// text away could leave some of them, or take others.
    pub(crate) fn is_unsure(&self) -> bool {
        self.is_unsure
    }

    /// The boxes of the other glyphs its text stands for, in the frame of its own box.
    pub(crate) fn boxes_elsewhere(&self) -> Vec<Rect> {
        let boxes = self.elsewhere.iter().map(|(area, _)| area.rect());
        let boxes = boxes.map(|bbox| self.turned_forth(&bbox));
        boxes.chain(self.past_pen.iter().copied()).collect()
    }

    /// The runs of a page with this media box, as they lie on it. A page shown
    /// with a half turn may have runs drawn upside down for it and upright ones,
    /// and both are given at the angle 0: where their first character is drawn
    /// tells them apart.
    pub(crate) fn of_page(
        document: &PdfDocument,
        page_index: usize,
        spans: &[TextSpan],
        media_box: Rect,
    ) -> Result<Vec<Self>> {
        let mut runs: Vec<Self> = spans.iter().map(|span| Self::of(span, media_box)).collect();
        if spans.iter().any(|span| span.replacement_text) {
            let texts = document.replaced_text_of_page(page_index)?;
            let replaced = runs.iter_mut().zip(spans);
            let mut replaced: Vec<_> = replaced
                .filter(|(_, span)| span.replacement_text)
                .map(|(run, span)| (run, span.bbox))
                .collect();
            Self::share_out(&mut replaced, &texts);
        }
        let is_in_doubt = |run: &Self| run.turned == 180 && run.angle == 0.0 && !run.mirrored;
        if !runs.iter().any(is_in_doubt) {
            return Ok(runs);
        }
        let [upright, turned] = document.origins_by_half_turn(page_index)?.map(Origins::of);
        for (run, span) in runs.iter_mut().zip(spans) {
            if !is_in_doubt(run) {
                continue;
            }
            let drawn = run.turned_back(&span.bbox);
            let ((x, y), opposite) = (run.start_in(&drawn), run.end_in(&drawn));
            if turned.distance_to(opposite.0, opposite.1) < upright.distance_to(x, y) {
                run.angle = 180.0;
            }
        }
        Ok(runs)
    }

    fn is_upright(&self) -> bool {
        self.angle == 0.0 && !self.mirrored && !self.goes_back && !self.hangs && self.turned == 0
    }

    /// The corner of `drawn`, its box in user space, at which its baseline starts.
    fn start_in(&self, drawn: &Rect) -> (f32, f32) {
        let x = drawn.x + if self.goes_back { drawn.width } else { 0.0 };
        let y = drawn.y + if self.hangs { drawn.height } else { 0.0 };
        (x, y)
    }

    /// The corner of `drawn` across from [`Self::start_in`].
    fn end_in(&self, drawn: &Rect) -> (f32, f32) {
        let x = drawn.x + if self.goes_back { 0.0 } else { drawn.width };
        let y = drawn.y + if self.hangs { 0.0 } else { drawn.height };
        (x, y)
    }

    /// `bbox`, turned back from the frame the page is shown in.
    fn turned_back(&self, bbox: &Rect) -> Rect {
        let (width, height) = match self.turned {
            90 | 270 => (self.page.height, self.page.width),
            _ => (self.page.width, self.page.height),
        };
        self.turn(bbox, (360 - self.turned) % 360, (width, height))
    }

    /// `bbox`, a place in user space, in the frame the page is shown in.
    fn turned_forth(&self, bbox: &Rect) -> Rect {
        self.turn(bbox, self.turned, (self.page.width, self.page.height))
    }

    /// `bbox` turned clockwise with the page, which has this width and height before.
    fn turn(&self, bbox: &Rect, by: i32, (width, height): (f32, f32)) -> Rect {
        let at = Rect::new(bbox.x - self.page.x, bbox.y - self.page.y, bbox.width, bbox.height);
        let turned = PdfDocument::rotate_span_bbox(at, by, width, height);
        Rect::new(turned.x + self.page.x, turned.y + self.page.y, turned.width, turned.height)
    }

    /// The matrix that takes the run's own frame, whose origin is the start of
    /// its baseline and in which it goes right and its glyphs stand up, to user
    /// space for a run with this box; `None` for an upright run, whose box is
    /// its place.
    pub(crate) fn matrix(&self, bbox: &Rect) -> Option<[f32; 6]> {
        if self.is_upright() {
            return None;
        }
        let drawn = self.turned_back(bbox);
        // The box of a run drawn upside down on a page shown with a half turn is
        // that of the upright run it is shown as.
        let is_shown_upright = self.turned == 180 && self.angle == 180.0 && !self.mirrored;
        let ((x, y), (sin, cos)) = if is_shown_upright {
            (self.end_in(&drawn), (0.0, -1.0))
        } else {
            (self.start_in(&drawn), self.angle.to_radians().sin_cos())
        };
        let (up_x, up_y) = if self.mirrored {
            (sin, -cos)
        } else {
            (-sin, cos)
        };
        let along = if self.goes_back { -1.0 } else { 1.0 };
        let above = if self.hangs { -1.0 } else { 1.0 };
        Some([along * cos, along * sin, above * up_x, above * up_y, x, y])
    }

    /// What to redact to take away the run with this box. A run that leans is
    /// taken in pieces as long as it is high: one box around all of it would
    /// take the text beside it too.
    ///
    /// Every glyph is taken with its baseline, so the lower half of the box is
    /// enough: the line above, whose baseline may be at the top of the box, stays.
    pub(crate) fn regions(&self, bbox: &Rect) -> Vec<RedactionRegion> {
        let boxes = std::iter::once(bbox).chain(&self.past_pen);
        let mut regions: Vec<_> = boxes
            .flat_map(|bbox| self.regions_of_box(bbox, ON_ITS_LINE))
            .collect();
        regions.extend(self.elsewhere.iter().map(|(_, region)| region));
        regions
    }

    /// Where the run with this box is drawn, up to the tops of its glyphs.
    pub(crate) fn areas(&self, bbox: &Rect) -> Vec<RedactionRegion> {
        let boxes = std::iter::once(bbox).chain(&self.past_pen);
        let mut areas: Vec<_> = boxes
            .flat_map(|bbox| self.regions_of_box(bbox, WHOLE))
            .collect();
        areas.extend(self.elsewhere.iter().map(|(area, _)| area));
        areas
    }

    /// The run with this box, from its baseline up to `share` of its height.
    fn regions_of_box(&self, bbox: &Rect, share: f32) -> Vec<RedactionRegion> {
        let Some([a, b, c, d, e, f]) = self.matrix(bbox) else {
            return vec![RedactionRegion::from_rect(
                bbox.x,
                bbox.y,
                bbox.x + bbox.width,
                bbox.y + bbox.height * share,
                None,
            )
            .sparing_beside(Axis::X)];
        };
        let drawn = self.turned_back(bbox);
        let at = |x: f32, y: f32| (a * x + c * y + e, b * x + d * y + f);
        /// The most pieces of one run: more make it no narrower to see.
        const MOST_PIECES: f32 = 1024.0;
        let leans = a.abs() > 1e-3 && b.abs() > 1e-3;
        let pieces = if leans && drawn.height > 0.0 {
            (drawn.width / drawn.height).ceil().clamp(1.0, MOST_PIECES)
        } else {
            1.0
        };
        let step = drawn.width / pieces;
        let up = drawn.height * share;
        (0..pieces as usize)
            .map(|piece| {
                let (left, right) = (step * piece as f32, step * (piece + 1) as f32);
                let corners = [at(left, 0.0), at(right, 0.0), at(right, up), at(left, up)];
                let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = corners;
                if leans {
                    RedactionRegion::from_quad([x0, y0, x1, y1, x2, y2, x3, y3], None)
                } else {
                    let line = if a.abs() > b.abs() { Axis::X } else { Axis::Y };
                    RedactionRegion::from_rect(x0, y0, x2, y2, None).sparing_beside(line)
                }
            })
            .collect()
    }
}

/// The replaced texts of a page, by the places they are read at.
struct TextsByPlace {
    /// The place of each and its number, from the lowest up.
    places: Vec<(f32, f32, usize)>,
    /// How many more looks at them are allowed.
    looks: usize,
}

/// All of the height of a run's box, which is the size of its font.
const WHOLE: f32 = 1.0;

/// The part of that height in which every glyph of the line has something, a raised
/// one too, and the next line has nothing.
const ON_ITS_LINE: f32 = 0.5;

/// More looks than a page needs whose every word has a replacement: one that piles its
/// texts up is not looked through for each of them.
const MOST_LOOKS: usize = 1 << 25;

/// How many runs a text may be that of.
#[derive(Clone, Copy, Default)]
struct Claims {
    all: usize,
    /// Those that its glyphs begin in.
    of_start: usize,
}

impl TextsByPlace {
    fn of(texts: &[ReplacedText]) -> Self {
        let place = |(number, text): (usize, &ReplacedText)| {
            let opened = text.opened.as_ref()?;
            let regions = SourceRun::drawn_at(opened).areas(&opened.bbox);
            let at = regions.first()?.rect();
            let (x, y) = (at.x + at.width / 2.0, at.y + at.height / 2.0);
            (x.is_finite() && y.is_finite()).then_some((y, x, number))
        };
        let mut places: Vec<_> = texts.iter().enumerate().filter_map(place).collect();
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self {
            places,
            looks: MOST_LOOKS,
        }
    }

    /// The numbers of the texts that are read at a place in one of `regions`, in order;
    /// `None` when too much was looked at to tell.
    fn read_in(&mut self, regions: &[RedactionRegion]) -> Option<Vec<usize>> {
        // A run without an extent has its place at the edge.
        const EDGE_OF_PLACE: f32 = 0.5;
        let mut found = Vec::new();
        for region in regions {
            let [x0, y0, x1, y1] = region.bbox;
            let from = self
                .places
                .partition_point(|place| place.0 < y0 - EDGE_OF_PLACE);
            let to = self
                .places
                .partition_point(|place| place.0 <= y1 + EDGE_OF_PLACE);
            let level = self.places.get(from..to).unwrap_or_default();
            self.looks = self.looks.checked_sub(level.len())?;
            let is_beside = |place: &&(f32, f32, usize)| {
                (x0 - EDGE_OF_PLACE..=x1 + EDGE_OF_PLACE).contains(&place.1)
            };
            found.extend(level.iter().filter(is_beside).map(|place| place.2));
        }
        found.sort_unstable();
        found.dedup();
        // Each is held until all are shared out.
        self.looks = self.looks.checked_sub(found.len() * LOOKS_PER_TEXT)?;
        Some(found)
    }
}

/// How many looks a text counts as that is read where a run is.
const LOOKS_PER_TEXT: usize = 4;

/// How many looks a region counts as that is kept with a run.
const LOOKS_PER_REGION: usize = 32;

/// Farther than a box is from the origin of its first character.
const NEAR_ORIGIN: f32 = 2.0;

/// More characters than begin within one cell of any page that can be read.
const MOST_IN_A_CELL: usize = 1024;

/// Points, each once, by the cell of a grid they are in.
struct Origins(std::collections::HashMap<(i32, i32), Vec<(f32, f32)>>);

impl Origins {
    fn of(points: Vec<(f32, f32)>) -> Self {
        let mut cells = std::collections::HashMap::<_, Vec<(f32, f32)>>::new();
        for point in points {
            cells.entry(Self::cell(point)).or_default().push(point);
        }
        #[expect(clippy::iter_over_hash_type, reason = "each is sorted by itself")]
        for points in cells.values_mut() {
            points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            points.dedup();
            points.truncate(MOST_IN_A_CELL);
        }
        Self(cells)
    }

    fn cell((x, y): (f32, f32)) -> (i32, i32) {
        ((x / NEAR_ORIGIN).floor() as i32, (y / NEAR_ORIGIN).floor() as i32)
    }

    /// How far the nearest of them is from `(x, y)`; infinite when none is near.
    fn distance_to(&self, x: f32, y: f32) -> f32 {
        let (column, row) = Self::cell((x, y));
        let around = |at: i32| at.saturating_sub(1)..=at.saturating_add(1);
        around(column)
            .flat_map(|column| around(row).map(move |row| (column, row)))
            .filter_map(|cell| self.0.get(&cell))
            .flatten()
            .map(|point| (point.0 - x).hypot(point.1 - y))
            .filter(|distance| *distance <= NEAR_ORIGIN)
            .fold(f32::INFINITY, f32::min)
    }
}

#[cfg(test)]
#[path = "_tests/source_run__tests.rs"]
mod tests;
