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
