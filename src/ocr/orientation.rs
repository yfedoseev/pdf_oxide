//! Orientation and skew of a scanned image.
//!
//! The recognition model reads horizontal text. A scan can hold its text
//! turned by a quarter (a landscape feeder, a phone held sideways) or
//! tilted by a few degrees. [`recognise_upright`] reads the image as it is
//! and, when the result points to a turn or a tilt, reads the corrected
//! image too and keeps whichever reading is better. The boxes it returns are
//! in the **original** image's sample coordinates, so placing them on the
//! page through the image's matrix (ISO 32000-1:2008 8.9.4) is unchanged.
//!
//! What it does not detect: text upside down (a half turn). A detector
//! finds its lines like any other, and the low-confidence reading that
//! results is dropped by the engine before this module sees it, so there
//! is no evidence to tell it from an image without text.

use std::borrow::Cow;

use image::{DynamicImage, GrayImage, Rgb, RgbImage};

use super::engine::{ImageOcr, OcrOutput};
use super::error::OcrResult;

/// Largest tilt searched, in degrees either way.
const MAX_SKEW_DEGREES: f32 = 10.0;
/// A tilt below this is within the detector's tolerance and left alone.
const MIN_SKEW_DEGREES: f32 = 0.3;
/// A tilt is believed only when straightening raises the sharpness of the
/// line profile by at least this factor over the image as it stands.
const MIN_SKEW_SHARPENING: f64 = 1.05;
/// Longest side the tilt is measured on.
const SKEW_SIDE: u32 = 1024;
/// Most dark samples the tilt is measured from.
const SKEW_SAMPLES: usize = 200_000;
/// Largest image, in samples, that is rotated for the corrected reading.
const MAX_ROTATED_SAMPLES: u64 = 1 << 26;
/// Longest side, in samples, of an image that is rotated or whose tilt is
/// measured; beyond it the image is read as it is.
const MAX_ROTATED_SIDE: u32 = 16_384;

/// How an image was turned to make its text upright.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Quarter {
    /// Not turned.
    None,
    /// Turned a quarter clockwise (the text read upward).
    Clockwise,
    /// Turned a quarter counter-clockwise (the text read downward).
    CounterClockwise,
}

/// A reading is sideways when most of the boxes' area is in boxes taller
/// than wide: a line of text is long, and a page of short words is not
/// mostly tall.
///
/// A page of vertical text set so (a column of ideographs per box) is read
/// this way too, and costs two more readings, turned each way; the turned
/// reading is kept only when it scores better than the first, so vertical
/// text that reads well as it stands is unchanged.
fn looks_sideways(output: &OcrOutput) -> bool {
    let (mut tall, mut total) = (0.0f64, 0.0f64);
    for span in &output.spans {
        let r = span.bounding_rect();
        let area = f64::from(r.width) * f64::from(r.height);
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        total += area;
        if r.height > r.width {
            tall += area;
        }
    }
    total > 0.0 && tall * 2.0 > total
}

/// How much confident text a reading holds.
fn score(output: &OcrOutput) -> f64 {
    output
        .spans
        .iter()
        .map(|s| f64::from(s.confidence) * s.text.chars().count() as f64)
        .sum()
}

/// `image` turned by `quarter`; not copied when it is not turned.
fn turn(image: &DynamicImage, quarter: Quarter) -> Cow<'_, DynamicImage> {
    match quarter {
        Quarter::None => Cow::Borrowed(image),
        Quarter::Clockwise => Cow::Owned(image.rotate90()),
        Quarter::CounterClockwise => Cow::Owned(image.rotate270()),
    }
}

/// The samples a recogniser may still be handed: every reading of an image,
/// and every copy made to turn or straighten it, is charged its size, so
/// the work a page costs is bounded however many images it draws and
/// however many readings each takes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Budget {
    remaining: u64,
}

impl Budget {
    pub(crate) fn new(samples: u64) -> Self {
        Self { remaining: samples }
    }

    /// Whether `samples` more can be spent.
    pub(crate) fn affords(&self, samples: u64) -> bool {
        samples <= self.remaining
    }

    /// Spend `samples`; `false`, and nothing spent, when they are not there.
    fn spend(&mut self, samples: u64) -> bool {
        if self.affords(samples) {
            self.remaining -= samples;
            true
        } else {
            false
        }
    }
}

fn samples_of(image: &DynamicImage) -> u64 {
    u64::from(image.width()) * u64::from(image.height())
}

/// A point of the turned image, back in the image it was turned from
/// (`width` x `height` samples).
fn unturn(point: [f32; 2], quarter: Quarter, width: u32, height: u32) -> [f32; 2] {
    let [x, y] = point;
    match quarter {
        Quarter::None => [x, y],
        // Clockwise: turned (x', y') = (height - y, x).
        Quarter::Clockwise => [y, height as f32 - x],
        // Counter-clockwise: turned (x', y') = (y, width - x).
        Quarter::CounterClockwise => [width as f32 - y, x],
    }
}

/// An image tilted by `degrees`, on a canvas large enough to hold it, with
/// the geometry to map points back.
struct Tilted {
    image: DynamicImage,
    degrees: f32,
    /// Centre of the source and of the canvas.
    from_centre: [f32; 2],
    to_centre: [f32; 2],
}

impl Tilted {
    /// `image` rotated by `-degrees` (so that lines running `degrees` clockwise
    /// of horizontal become horizontal), white where the canvas is empty.
    /// `None` for an image too large to rotate, or whose canvas `budget`
    /// does not afford (the canvas is charged to it before it is made).
    fn straightened(image: &DynamicImage, degrees: f32, budget: &mut Budget) -> Option<Self> {
        let (w, h) = (image.width(), image.height());
        if !degrees.is_finite() || w.max(h) > MAX_ROTATED_SIDE {
            log::warn!("OCR: a {w}x{h} image is too large to straighten and is read as it is");
            return None;
        }
        let (sin, cos) = degrees.to_radians().sin_cos();
        let (wf, hf) = (f64::from(w), f64::from(h));
        let (sin, cos) = (f64::from(sin), f64::from(cos));
        let out_w = (wf * cos.abs() + hf * sin.abs()).ceil().max(1.0);
        let out_h = (wf * sin.abs() + hf * cos.abs()).ceil().max(1.0);
        // The canvas, not the input, is what is allocated and walked.
        if !(out_w.is_finite() && out_h.is_finite())
            || out_w * out_h > MAX_ROTATED_SAMPLES as f64
            || out_w.max(out_h) > f64::from(MAX_ROTATED_SIDE)
        {
            log::warn!(
                "OCR: straightening a {w}x{h} image needs a {out_w}x{out_h} canvas, over the limit; \
                 it is read as it is"
            );
            return None;
        }
        let (out_w, out_h) = (out_w as u32, out_h as u32);
        if !budget.spend(u64::from(out_w) * u64::from(out_h)) {
            log::warn!(
                "OCR: the page's budget does not cover a {out_w}x{out_h} canvas to straighten into"
            );
            return None;
        }
        let (sin, cos) = (sin as f32, cos as f32);
        let (wf, hf) = (w as f32, h as f32);
        let from_centre = [wf / 2.0, hf / 2.0];
        let to_centre = [out_w as f32 / 2.0, out_h as f32 / 2.0];
        let src = image.to_rgb8();
        let mut out = RgbImage::from_pixel(out_w, out_h, Rgb([255, 255, 255]));
        for oy in 0..out_h {
            for ox in 0..out_w {
                // Inverse of the rotation by -degrees: rotate by +degrees.
                let (dx, dy) = (ox as f32 + 0.5 - to_centre[0], oy as f32 + 0.5 - to_centre[1]);
                let sx = cos * dx - sin * dy + from_centre[0] - 0.5;
                let sy = sin * dx + cos * dy + from_centre[1] - 0.5;
                if let Some(px) = sample(&src, sx, sy) {
                    out.put_pixel(ox, oy, px);
                }
            }
        }
        Some(Self {
            image: DynamicImage::ImageRgb8(out),
            degrees,
            from_centre,
            to_centre,
        })
    }

    /// A point of the straightened image, in the image it was made from.
    fn untilt(&self, point: [f32; 2]) -> [f32; 2] {
        let (sin, cos) = self.degrees.to_radians().sin_cos();
        let (dx, dy) = (point[0] - self.to_centre[0], point[1] - self.to_centre[1]);
        [
            cos * dx - sin * dy + self.from_centre[0],
            sin * dx + cos * dy + self.from_centre[1],
        ]
    }
}

/// Bilinear sample of `image` at (`x`, `y`) in sample-centre coordinates,
/// `None` outside it.
fn sample(image: &RgbImage, x: f32, y: f32) -> Option<Rgb<u8>> {
    let (w, h) = (image.width() as f32, image.height() as f32);
    if !(x > -1.0 && y > -1.0 && x < w && y < h) {
        return None;
    }
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let at = |ix: f32, iy: f32| -> [f32; 3] {
        let cx = ix.clamp(0.0, w - 1.0) as u32;
        let cy = iy.clamp(0.0, h - 1.0) as u32;
        let p = image.get_pixel(cx, cy).0;
        [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]
    };
    let (a, b, c, d) = (at(x0, y0), at(x0 + 1.0, y0), at(x0, y0 + 1.0), at(x0 + 1.0, y0 + 1.0));
    let mut px = [0u8; 3];
    for k in 0..3 {
        let top = a[k] * (1.0 - fx) + b[k] * fx;
        let bottom = c[k] * (1.0 - fx) + d[k] * fx;
        px[k] = (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8;
    }
    Some(Rgb(px))
}

/// The clockwise tilt, in degrees, of the image's text lines from
/// horizontal; `None` when they are level within [`MIN_SKEW_DEGREES`] or
/// no tilt is believable.
///
/// The ink samples are projected onto the axis perpendicular to a trial
/// line direction; the direction along which the text lines are straight
/// piles ink into few rows, the sharpest profile.
pub(crate) fn estimate_skew(image: &DynamicImage) -> Option<f32> {
    let longest = image.width().max(image.height()).max(1);
    // An image beyond the rotation limit is never straightened, so its tilt
    // is not measured either.
    if longest > MAX_ROTATED_SIDE {
        return None;
    }
    let gray: GrayImage = if longest > SKEW_SIDE {
        let scale = SKEW_SIDE as f32 / longest as f32;
        image
            .resize(
                ((image.width() as f32 * scale).round() as u32).max(1),
                ((image.height() as f32 * scale).round() as u32).max(1),
                image::imageops::FilterType::Triangle,
            )
            .to_luma8()
    } else {
        image.to_luma8()
    };
    let ink = ink_samples(&gray);
    if ink.len() < 32 {
        return None;
    }
    let rows = ((gray.width().pow(2) + gray.height().pow(2)) as f32)
        .sqrt()
        .ceil() as usize
        + 2;
    let sharpness = |degrees: f32| -> f64 {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let mut histogram = vec![0u32; rows];
        let offset = gray.width() as f32 * sin.abs();
        for &(x, y) in &ink {
            let row = y * cos - x * sin + offset;
            if row >= 0.0 && (row as usize) < rows {
                histogram[row as usize] += 1;
            }
        }
        histogram.iter().map(|&n| f64::from(n) * f64::from(n)).sum()
    };

    let mut best = (0.0f32, sharpness(0.0));
    let level = best.1;
    let mut step = 0;
    while step as f32 * 0.5 <= MAX_SKEW_DEGREES {
        for sign in [1.0f32, -1.0] {
            let degrees = sign * step as f32 * 0.5;
            let s = sharpness(degrees);
            if s > best.1 {
                best = (degrees, s);
            }
        }
        step += 1;
    }
    let coarse = best.0;
    for k in -5..=5 {
        let degrees = coarse + k as f32 * 0.1;
        let s = sharpness(degrees);
        if s > best.1 {
            best = (degrees, s);
        }
    }
    let (degrees, sharp) = best;
    (degrees.abs() >= MIN_SKEW_DEGREES && sharp >= level * MIN_SKEW_SHARPENING).then_some(degrees)
}

/// Positions of the ink samples (the minority tone of the image, so that
/// white text on a dark ground counts as well as black on white), thinned
/// to at most [`SKEW_SAMPLES`].
fn ink_samples(gray: &GrayImage) -> Vec<(f32, f32)> {
    let threshold = otsu(gray);
    let dark = gray.pixels().filter(|p| p.0[0] <= threshold).count();
    let total = (gray.width() as usize) * (gray.height() as usize);
    let ink_is_dark = dark * 2 <= total;
    let count = if ink_is_dark { dark } else { total - dark };
    let every = (count / SKEW_SAMPLES).max(1);
    let mut out = Vec::with_capacity(count.min(SKEW_SAMPLES) + 1);
    let mut seen = 0usize;
    for (x, y, p) in gray.enumerate_pixels() {
        if (p.0[0] <= threshold) == ink_is_dark {
            if seen.is_multiple_of(every) {
                out.push((x as f32, y as f32));
            }
            seen += 1;
        }
    }
    out
}

/// Otsu's threshold of a grey image.
fn otsu(gray: &GrayImage) -> u8 {
    let mut histogram = [0u64; 256];
    for p in gray.pixels() {
        histogram[usize::from(p.0[0])] += 1;
    }
    let total: u64 = histogram.iter().sum();
    let weighted: f64 = histogram
        .iter()
        .enumerate()
        .map(|(i, &n)| i as f64 * n as f64)
        .sum();
    let (mut below, mut below_sum, mut best, mut threshold) = (0u64, 0.0f64, 0.0f64, 0u8);
    for (level, &n) in histogram.iter().enumerate() {
        below += n;
        if below == 0 || below == total {
            continue;
        }
        below_sum += level as f64 * n as f64;
        let (mean_below, mean_above) =
            (below_sum / below as f64, (weighted - below_sum) / (total - below) as f64);
        let between = below as f64 * (total - below) as f64 * (mean_below - mean_above).powi(2);
        if between > best {
            best = between;
            threshold = level as u8;
        }
    }
    threshold
}

/// Read `image` upright: as it is, then turned a quarter either way when the
/// reading is mostly tall boxes, then straightened when its lines are
/// tilted; the reading with the most confident text wins. Boxes come back
/// in the sample coordinates of `image`.
///
/// Each reading is charged to `budget`; the first is always read (the
/// caller has checked that `budget` affords one), and a turned or
/// straightened reading that the budget cannot afford is not made: the
/// better reading so far stands, and the log says so.
pub(crate) fn recognise_upright(
    engine: &dyn ImageOcr,
    image: &DynamicImage,
    budget: &mut Budget,
) -> OcrResult<OcrOutput> {
    let (width, height) = (image.width(), image.height());
    let samples = samples_of(image);
    budget.spend(samples);
    let mut best = engine.ocr_image(image)?;
    let mut quarter = Quarter::None;

    if looks_sideways(&best) {
        for candidate in [Quarter::Clockwise, Quarter::CounterClockwise] {
            if !budget.spend(samples) {
                log::warn!(
                    "OCR: the page's budget does not cover turning a {width}x{height} image"
                );
                break;
            }
            let mut reading = engine.ocr_image(&turn(image, candidate))?;
            if score(&reading) > score(&best) {
                for span in &mut reading.spans {
                    span.polygon = span.polygon.map(|p| unturn(p, candidate, width, height));
                }
                best = reading;
                quarter = candidate;
            }
        }
    }

    // A tilt is measured on the image as read, which for a turned reading
    // is the turned image; its boxes are then mapped back through both.
    let base = turn(image, quarter);
    // Measuring the tilt works on a copy thinned to `SKEW_SIDE` and is not
    // charged; the canvas to straighten into, and its reading, are.
    if let Some(degrees) = estimate_skew(&base) {
        if let Some(tilted) = Tilted::straightened(&base, degrees, budget) {
            let mut reading = engine.ocr_image(&tilted.image)?;
            if score(&reading) > score(&best) {
                for span in &mut reading.spans {
                    span.polygon = span
                        .polygon
                        .map(|p| unturn(tilted.untilt(p), quarter, width, height));
                }
                best = reading;
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::engine::OcrSpan;

    /// Horizontal bars (stand-ins for text lines) drawn at a tilt of
    /// `degrees` clockwise, ink `ink` on `ground`.
    fn bars(degrees: f32, ink: u8, ground: u8) -> DynamicImage {
        let (w, h) = (600u32, 400u32);
        let mut img = GrayImage::from_pixel(w, h, image::Luma([ground]));
        let slope = degrees.to_radians().tan();
        for row in 0..9 {
            let y0 = 60.0 + row as f32 * 36.0;
            for x in 40..560 {
                let yc = y0 + (x as f32 - 300.0) * slope;
                for dy in -3..=3 {
                    let y = (yc + dy as f32).round();
                    if y >= 0.0 && (y as u32) < h {
                        img.put_pixel(x, y as u32, image::Luma([ink]));
                    }
                }
            }
        }
        DynamicImage::ImageLuma8(img)
    }

    #[test]
    fn test_a_tilt_of_a_few_degrees_is_measured() {
        for truth in [-6.0f32, -3.0, 2.0, 4.5] {
            let found = estimate_skew(&bars(truth, 0, 255)).expect("a tilt");
            assert!((found - truth).abs() <= 0.4, "truth {truth}, found {found}");
        }
    }

    #[test]
    fn test_level_lines_are_left_alone() {
        assert_eq!(estimate_skew(&bars(0.0, 0, 255)), None);
        assert_eq!(
            estimate_skew(&DynamicImage::ImageLuma8(GrayImage::from_pixel(
                200,
                200,
                image::Luma([255])
            ))),
            None
        );
    }

    /// Light text on a dark ground is measured like dark on light.
    #[test]
    fn test_inverted_lines_have_the_same_tilt() {
        let found = estimate_skew(&bars(3.0, 255, 0)).expect("a tilt");
        assert!((found - 3.0).abs() <= 0.4, "{found}");
    }

    /// Straightening makes the lines level: the tilt measured again is nil.
    #[test]
    fn test_a_straightened_image_measures_level() {
        let tilted = bars(4.0, 0, 255);
        let degrees = estimate_skew(&tilted).expect("a tilt");
        let straight =
            Tilted::straightened(&tilted, degrees, &mut Budget::new(u64::MAX)).expect("rotated");
        assert_eq!(estimate_skew(&straight.image), None);
    }

    /// A point of the straightened image maps back to the source point it
    /// came from.
    #[test]
    fn test_points_map_back_through_the_straightening() {
        let tilted = bars(3.0, 0, 255);
        let t = Tilted::straightened(&tilted, 3.0, &mut Budget::new(u64::MAX)).expect("rotated");
        let (sin, cos) = 3.0f32.to_radians().sin_cos();
        let source = [123.0f32, 77.0];
        // Forward map of the straightening: rotate by -degrees about the centres.
        let (dx, dy) = (source[0] - t.from_centre[0], source[1] - t.from_centre[1]);
        let forward = [
            cos * dx + sin * dy + t.to_centre[0],
            -sin * dx + cos * dy + t.to_centre[1],
        ];
        let back = t.untilt(forward);
        assert!((back[0] - source[0]).abs() < 1e-3 && (back[1] - source[1]).abs() < 1e-3);
    }

    /// The rotated canvas is bounded, not only the input: a very wide, very
    /// short image tilted by a few degrees would otherwise get a canvas
    /// far larger than the image that was admitted.
    #[test]
    fn test_an_extreme_aspect_ratio_is_not_rotated() {
        let strip = DynamicImage::ImageLuma8(GrayImage::from_pixel(20_000, 8, image::Luma([255])));
        let mut unlimited = Budget::new(u64::MAX);
        assert!(Tilted::straightened(&strip, 5.0, &mut unlimited).is_none());
        let tall = DynamicImage::ImageLuma8(GrayImage::from_pixel(8, 20_000, image::Luma([255])));
        assert!(Tilted::straightened(&tall, -5.0, &mut unlimited).is_none());
        assert_eq!(estimate_skew(&strip), None, "no skew is measured on it either");
    }

    #[test]
    fn test_a_page_sized_image_is_still_straightened() {
        let page = bars(3.0, 0, 255);
        assert!(Tilted::straightened(&page, 3.0, &mut Budget::new(u64::MAX)).is_some());
    }

    /// The canvas is charged before it is made: a budget that does not cover
    /// it gets no rotation, and keeps what it had.
    #[test]
    fn test_a_canvas_the_budget_does_not_afford_is_not_made() {
        let page = bars(3.0, 0, 255);
        let mut small = Budget::new(1000);
        assert!(Tilted::straightened(&page, 3.0, &mut small).is_none());
        assert!(small.affords(1000));
    }

    /// An engine that counts the samples it is handed, and finds one tall
    /// box per image so that the image is read turned both ways.
    struct Counting {
        samples: std::sync::Mutex<u64>,
        calls: std::sync::Mutex<usize>,
    }

    impl ImageOcr for Counting {
        fn ocr_image(&self, image: &DynamicImage) -> OcrResult<OcrOutput> {
            *self.samples.lock().unwrap() += samples_of(image);
            *self.calls.lock().unwrap() += 1;
            Ok(OcrOutput {
                spans: vec![OcrSpan {
                    text: "sideways".to_string(),
                    polygon: [[10.0, 10.0], [30.0, 10.0], [30.0, 300.0], [10.0, 300.0]],
                    confidence: 0.9,
                    char_confidences: vec![],
                }],
                total_confidence: 0.9,
            })
        }
    }

    /// Every reading is charged: an image read as it is, then turned each
    /// way, costs three times its samples, and a budget for two readings
    /// stops after two.
    #[test]
    fn test_readings_are_charged_to_the_budget_and_stop_when_it_runs_out() {
        let image = DynamicImage::ImageLuma8(GrayImage::from_pixel(600, 400, image::Luma([255])));
        let samples = samples_of(&image);
        let unlimited = Counting {
            samples: Default::default(),
            calls: Default::default(),
        };
        recognise_upright(&unlimited, &image, &mut Budget::new(u64::MAX)).expect("read");
        assert_eq!(*unlimited.calls.lock().unwrap(), 3, "as is, turned each way");

        let capped = Counting {
            samples: Default::default(),
            calls: Default::default(),
        };
        recognise_upright(&capped, &image, &mut Budget::new(samples * 2)).expect("read");
        assert_eq!(*capped.calls.lock().unwrap(), 2);
        assert!(*capped.samples.lock().unwrap() <= samples * 2);
    }

    /// An image that is not turned is read from the caller's copy, not a
    /// clone of it.
    #[test]
    fn test_an_image_that_is_not_turned_is_not_copied() {
        let image = DynamicImage::ImageLuma8(GrayImage::from_pixel(8, 8, image::Luma([255])));
        assert!(matches!(turn(&image, Quarter::None), Cow::Borrowed(_)));
        assert!(matches!(turn(&image, Quarter::Clockwise), Cow::Owned(_)));
    }

    #[test]
    fn test_quarter_turns_map_boxes_back_to_the_original_samples() {
        // A 300 x 100 image; a mark at (250, 20), 50 from its right edge.
        let (w, h) = (300u32, 100u32);
        let at = [250.0f32, 20.0];
        // Turned clockwise the image is 100 x 300 and the mark is at (80, 250).
        assert_eq!(unturn([80.0, 250.0], Quarter::Clockwise, w, h), at);
        // Turned counter-clockwise the mark is at (20, 50).
        assert_eq!(unturn([20.0, 50.0], Quarter::CounterClockwise, w, h), at);
        assert_eq!(unturn(at, Quarter::None, w, h), at);
    }

    fn tall(text: &str) -> OcrSpan {
        OcrSpan {
            text: text.to_string(),
            polygon: [[10.0, 10.0], [30.0, 10.0], [30.0, 200.0], [10.0, 200.0]],
            confidence: 0.9,
            char_confidences: vec![],
        }
    }

    #[test]
    fn test_a_reading_of_tall_boxes_is_sideways() {
        let sideways = OcrOutput {
            spans: vec![tall("a long line read sideways")],
            total_confidence: 0.9,
        };
        assert!(looks_sideways(&sideways));
        let mut upright = tall("a long line");
        upright.polygon = [[10.0, 10.0], [200.0, 10.0], [200.0, 30.0], [10.0, 30.0]];
        assert!(!looks_sideways(&OcrOutput {
            spans: vec![upright],
            total_confidence: 0.9,
        }));
        assert!(!looks_sideways(&OcrOutput {
            spans: vec![],
            total_confidence: 0.0,
        }));
    }
}
