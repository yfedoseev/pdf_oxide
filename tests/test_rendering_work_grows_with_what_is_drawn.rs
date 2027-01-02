//! Rendering a page does work in proportion to what the page draws, not to
//! how often it draws the same thing: an image, a form or a Type 3 glyph
//! drawn many times is decoded or parsed once, a soft mask set once is
//! rendered once, and an image is scaled before it is expanded to RGBA.
//! Counted with the library's deterministic work counts, never with time.

#![cfg(all(feature = "rendering", feature = "test-support"))]

mod common;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

/// A letter-size document of one page per entry of `contents`, sharing the
/// page resources `resources` (a dictionary body), with `extra` objects
/// numbered from 10.
fn document(contents: &[String], resources: &str, extra: Vec<(u32, Vec<u8>)>) -> PdfDocument {
    let pages = contents.len() as u32;
    // Numbered after the extra objects, which a fixture may number into
    // the thousands.
    let first_page = extra.iter().map(|(id, _)| *id).max().unwrap_or(9) + 1;
    let page_id = |k: u32| first_page + 2 * k;
    let kids: Vec<String> = (0..pages).map(|k| format!("{} 0 R", page_id(k))).collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{}] /Count {pages} >>", kids.join(" ")).into_bytes(),
        ),
    ];
    for (k, content) in contents.iter().enumerate() {
        let k = k as u32;
        objects.push((
            page_id(k),
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources {resources} \
                 /Contents {} 0 R >>",
                page_id(k) + 1
            )
            .into_bytes(),
        ));
        objects.push((page_id(k) + 1, 0, common::stream_body("", content.as_bytes())));
    }
    for (id, body) in extra {
        assert!(
            objects.iter().all(|(taken, _, _)| *taken != id),
            "object {id} is numbered twice"
        );
        objects.push((id, 0, body));
    }
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

fn raw() -> RenderOptions {
    RenderOptions::with_dpi(72).as_raw()
}

/// The work of kind `w` one render of page `page` does.
fn work_of_render(doc: &PdfDocument, page: usize, w: Work) -> (usize, Vec<u8>) {
    work::reset();
    let image = render_page(doc, page, &raw()).expect("render");
    (work::count(w), image.data)
}

/// The RGBA pixel a 72 dpi raw render of a letter page shows at PDF point
/// `(x, y)`.
fn pixel(image: &[u8], x: usize, y: usize) -> [u8; 4] {
    let row = 792 - 1 - y;
    let off = (row * 612 + x) * 4;
    [image[off], image[off + 1], image[off + 2], image[off + 3]]
}

/// An 8×8 DeviceGray image XObject with a ramp of samples.
fn small_gray_image() -> Vec<u8> {
    let samples: Vec<u8> = (0..64u32).map(|i| (i * 4) as u8).collect();
    common::stream_body(
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 /ColorSpace /DeviceGray \
         /BitsPerComponent 8",
        &samples,
    )
}

#[test]
fn test_an_image_drawn_many_times_on_a_page_is_decoded_once() {
    let draws: String = (0..20)
        .map(|k| format!("q 40 0 0 40 {} {} cm /Im1 Do Q\n", 20 + 28 * k, 400))
        .collect();
    let doc =
        document(&[draws], "<< /XObject << /Im1 10 0 R >> >>", vec![(10, small_gray_image())]);
    let (decodes, first) = work_of_render(&doc, 0, Work::ImageDecodes);
    assert_eq!(decodes, 1, "one image drawn 20 times at one scale was decoded {decodes} times");
    // The same page again, and the page on a fresh document, read the same.
    let (_, again) = work_of_render(&doc, 0, Work::ImageDecodes);
    assert_eq!(first, again, "a page rendered twice reads differently");
}

#[test]
fn test_an_image_drawn_at_two_scales_is_decoded_for_each() {
    let draws = "q 40 0 0 40 20 400 cm /Im1 Do Q\nq 40 0 0 40 80 400 cm /Im1 Do Q\n\
                 q 300 0 0 300 150 50 cm /Im1 Do Q\nq 300 0 0 300 150 50 cm /Im1 Do Q\n"
        .to_string();
    let doc =
        document(&[draws], "<< /XObject << /Im1 10 0 R >> >>", vec![(10, small_gray_image())]);
    let (decodes, _) = work_of_render(&doc, 0, Work::ImageDecodes);
    assert_eq!(decodes, 2, "one image drawn at two scales was decoded {decodes} times");
}

/// A form XObject that fills a unit square.
fn unit_square_form() -> Vec<u8> {
    common::stream_body("/Type /XObject /Subtype /Form /BBox [0 0 1 1]", b"0 0 1 1 re f")
}

#[test]
fn test_a_form_drawn_many_times_on_a_page_is_parsed_once() {
    let draws: String = (0..500)
        .map(|k| format!("q 4 0 0 4 {} {} cm /Fm1 Do Q\n", 10 + 6 * (k % 90), 100 + 6 * (k / 90)))
        .collect();
    let doc =
        document(&[draws], "<< /XObject << /Fm1 10 0 R >> >>", vec![(10, unit_square_form())]);
    let (parses, _) = work_of_render(&doc, 0, Work::FormContentParses);
    assert_eq!(parses, 1, "one form drawn 500 times was parsed {parses} times");
}

#[test]
fn test_a_page_of_many_xobjects_looks_each_up_without_copying_the_dictionary() {
    let n = 2_000usize;
    let draws: String = (0..n)
        .map(|k| {
            format!("q 2 0 0 2 {} {} cm /Fm{k} Do Q\n", 10 + 3 * (k % 190), 50 + 3 * (k / 190))
        })
        .collect();
    let entries: String = (0..n).map(|k| format!("/Fm{k} {} 0 R ", 10 + k)).collect();
    let extra = (0..n)
        .map(|k| (10 + k as u32, unit_square_form()))
        .collect();
    let doc = document(&[draws], &format!("<< /XObject << {entries}>> >>"), extra);
    let (parsed, _) = work_of_render(&doc, 0, Work::FormContentParses);
    assert_eq!(parsed, n, "the {n} forms were not all drawn ({parsed} parsed)");
    let (copied, _) = work_of_render(&doc, 0, Work::DictEntriesCopiedByResolve);
    // A lookup per `Do` that copies the dictionary reads n entries each
    // time: n² in all. Looking each name up in place reads none.
    assert!(
        copied <= 4 * n,
        "{n} XObjects each drawn once copied {copied} dictionary entries (n² is {})",
        n * n
    );
}

/// A Type 3 font of two square glyphs, `a` and `b`.
fn type3_objects() -> Vec<(u32, Vec<u8>)> {
    vec![
        (
            10,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
               /FontMatrix [0.001 0 0 0.001 0 0] /CharProcs << /a 11 0 R /b 12 0 R >> \
               /Encoding << /Type /Encoding /Differences [97 /a /b] >> \
               /FirstChar 97 /LastChar 98 /Widths [1000 1000] /Resources << >> >>"
                .to_vec(),
        ),
        (11, common::stream_body("", b"1000 0 0 0 800 800 d1 0 0 800 800 re f")),
        (12, common::stream_body("", b"1000 0 0 0 800 800 d1 100 100 600 600 re f")),
    ]
}

#[test]
fn test_a_type3_glyph_shown_many_times_on_a_page_is_parsed_once() {
    let line = "ab".repeat(25);
    let content: String = (0..4)
        .map(|k| format!("BT /T3 10 Tf 20 {} Td ({line}) Tj ET\n", 700 - 20 * k))
        .collect();
    let doc = document(&[content], "<< /Font << /T3 10 0 R >> >>", type3_objects());
    let (parses, _) = work_of_render(&doc, 0, Work::Type3DescriptionParses);
    assert_eq!(parses, 2, "two Type 3 glyphs shown 200 times were parsed {parses} times");
}

/// A luminosity soft mask whose group fills the page with white.
fn soft_mask_objects() -> Vec<(u32, Vec<u8>)> {
    vec![
        (
            10,
            b"<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 11 0 R >> >>".to_vec(),
        ),
        (
            11,
            common::stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Group << /S /Transparency /CS /DeviceGray >>",
                b"0.6 g 0 0 612 792 re f",
            ),
        ),
    ]
}

#[test]
fn test_a_soft_mask_set_once_is_rendered_at_most_twice_for_many_paints() {
    let paints: String = (0..100)
        .map(|k| format!("{} {} 10 10 re f\n", 20 + 30 * (k % 18), 100 + 30 * (k / 18)))
        .collect();
    let content = format!("/GS1 gs 0 0 1 rg\n{paints}");
    let doc = document(&[content], "<< /ExtGState << /GS1 10 0 R >> >>", soft_mask_objects());
    let (renders, first) = work_of_render(&doc, 0, Work::SoftMaskRenders);
    // §11.6.5.2 fixes the mask when `gs` sets it. The first paint renders it
    // over the pixels that paint covers (its backdrop pre-fill is bounded
    // there); a paint outside those has it rendered once over the page,
    // which every later paint reads.
    assert_eq!(renders, 2, "one soft mask set once was rendered {renders} times for 100 paints");
    // The mask is applied: a 0.6 luminosity lets 60 % of the blue through
    // over the white page, neither white nor full blue.
    let [r, g, b, _] = pixel(&first, 25, 105);
    assert!(
        (60..=160).contains(&r) && (60..=160).contains(&g) && b >= 240,
        "the first paint under the mask shows ({r}, {g}, {b})"
    );
    // The 100th paint, k = 99: column 99 % 18, row 99 / 18.
    let [r, ..] = pixel(&first, 20 + 30 * 9 + 5, 100 + 30 * 5 + 5);
    assert!((60..=160).contains(&r), "the last paint under the mask shows red {r}");
    let (_, again) = work_of_render(&doc, 0, Work::SoftMaskRenders);
    assert_eq!(first, again, "a page rendered twice reads differently");
}

/// An image XObject of `w`×`h` samples, `components` a sample, `bits` a
/// component, every sample byte set to `fill`.
fn image_xobject(
    w: usize,
    h: usize,
    space: &str,
    components: usize,
    bits: usize,
    fill: u8,
) -> Vec<u8> {
    let row = (w * components * bits).div_ceil(8);
    let data = vec![fill; row * h];
    common::stream_body(
        &format!(
            "/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {space} \
             /BitsPerComponent {bits}"
        ),
        &data,
    )
}

#[test]
fn test_a_large_one_bit_image_drawn_small_is_scaled_before_it_is_expanded() {
    // A 2000×3000 1-bit page scan drawn over a 300×450 point area.
    let doc = document(
        &["q 300 0 0 450 100 100 cm /Im1 Do Q".to_string()],
        "<< /XObject << /Im1 10 0 R >> >>",
        vec![(10, image_xobject(2000, 3000, "/DeviceGray", 1, 1, 0b1010_0101))],
    );
    let (expanded, image) = work_of_render(&doc, 0, Work::RgbaSamplesExpanded);
    let footprint = 300 * 450;
    assert!(
        (footprint / 2..=2 * footprint).contains(&expanded),
        "a 6 M-sample image drawn over {footprint} pixels expanded {expanded} samples to RGBA"
    );
    let [r, ..] = pixel(&image, 250, 325);
    assert!(r < 250, "the scan is drawn (red {r} at its centre)");
}

#[test]
fn test_a_large_rgb_image_drawn_small_is_scaled_before_it_is_expanded() {
    let doc = document(
        &["q 100 0 0 100 100 100 cm /Im1 Do Q".to_string()],
        "<< /XObject << /Im1 10 0 R >> >>",
        vec![(10, image_xobject(1000, 1000, "/DeviceRGB", 3, 8, 0x5a))],
    );
    let (expanded, image) = work_of_render(&doc, 0, Work::RgbaSamplesExpanded);
    let footprint = 100 * 100;
    assert!(
        (footprint / 2..=2 * footprint).contains(&expanded),
        "a 1 M-sample image drawn over {footprint} pixels expanded {expanded} samples to RGBA"
    );
    assert_eq!(pixel(&image, 150, 150), [0x5a, 0x5a, 0x5a, 255], "the image is drawn");
}

#[test]
fn test_a_large_gray_image_drawn_small_is_scaled_before_it_is_expanded() {
    let doc = document(
        &["q 200 0 0 150 100 100 cm /Im1 Do Q".to_string()],
        "<< /XObject << /Im1 10 0 R >> >>",
        vec![(10, image_xobject(1600, 1200, "/DeviceGray", 1, 8, 0x40))],
    );
    let (expanded, image) = work_of_render(&doc, 0, Work::RgbaSamplesExpanded);
    let footprint = 200 * 150;
    assert!(
        (footprint / 2..=2 * footprint).contains(&expanded),
        "a 1.9 M-sample gray image drawn over {footprint} pixels expanded {expanded} samples"
    );
    assert_eq!(pixel(&image, 200, 175), [0x40, 0x40, 0x40, 255], "the image is drawn");
}

#[test]
fn test_a_turned_image_drawn_small_is_scaled_before_it_is_expanded() {
    // The 1000×1000 image turned a quarter, over 100×100 points.
    let doc = document(
        &["q 0 100 -100 0 300 300 cm /Im1 Do Q".to_string()],
        "<< /XObject << /Im1 10 0 R >> >>",
        vec![(10, image_xobject(1000, 1000, "/DeviceRGB", 3, 8, 0x5a))],
    );
    let (expanded, image) = work_of_render(&doc, 0, Work::RgbaSamplesExpanded);
    let footprint = 100 * 100;
    assert!(
        (footprint / 2..=2 * footprint).contains(&expanded),
        "a turned 1 M-sample image drawn over {footprint} pixels expanded {expanded} samples"
    );
    let [r, ..] = pixel(&image, 250, 350);
    assert!(r < 200, "the turned image is drawn (red {r})");
}

/// An image can be drawn smaller along one side and longer than any page along the other.
#[test]
fn test_an_image_enlarged_without_limit_along_one_side_is_not_scaled_to_that_size() {
    for height in [1_000_000, 100_000_000] {
        let doc = document(
            &[format!("10 0 0 {height} 100 -{} cm /Im1 Do", height / 2)],
            "<< /XObject << /Im1 10 0 R >> >>",
            vec![(10, image_xobject(100, 1, "/DeviceGray", 1, 8, 0x40))],
        );
        let (expanded, image) = work_of_render(&doc, 0, Work::RgbaSamplesExpanded);
        assert_eq!(expanded, 10, "the image has 100 samples and is 10 pixels wide");
        assert_eq!(pixel(&image, 105, 175), [0x40, 0x40, 0x40, 255], "the image is drawn");
    }
}

#[test]
fn test_an_image_with_a_soft_mask_is_expanded_at_its_own_size_before_it_is_masked() {
    // The mask is folded in at the image's own resolution, so the image keeps
    // the general path: expanded in full, then scaled.
    let mask = image_xobject(1000, 1000, "/DeviceGray", 1, 8, 0x80);
    let mut img = image_xobject(1000, 1000, "/DeviceRGB", 3, 8, 0x5a);
    let dict_end = img.windows(2).position(|w| w == b">>").expect("dict");
    img.splice(dict_end..dict_end, b" /SMask 11 0 R ".iter().copied());
    let doc = document(
        &["q 100 0 0 100 100 100 cm /Im1 Do Q".to_string()],
        "<< /XObject << /Im1 10 0 R >> >>",
        vec![(10, img), (11, mask)],
    );
    let (expanded, _) = work_of_render(&doc, 0, Work::RgbaSamplesExpanded);
    assert_eq!(expanded, 1_000_000, "a soft-masked image expanded {expanded} samples");
}

/// An image drawn again at one size is prepared for the page twice at most, and looks as
/// one that is another object each time does: plain, with a colour key and a soft mask.
#[test]
fn test_an_image_drawn_again_is_prepared_once_more_and_then_kept() {
    const DRAWS: usize = 12;
    let ramp: Vec<u8> = (0..40_000u32).map(|i| (i % 251) as u8).collect();
    for entries in ["", "/Mask [20 60]", "/SMask 9 0 R"] {
        let image = common::stream_body(
            &format!(
                "/Type /XObject /Subtype /Image /Width 200 /Height 200 /ColorSpace /DeviceGray \
                 /BitsPerComponent 8 {entries}"
            ),
            &ramp,
        );
        let page_of = |name: &dyn Fn(usize) -> usize| {
            let draw = |k: usize| format!("q 30 0 0 30 {} 100 cm /Im{} Do Q\n", k * 40, name(k));
            let content: String = (0..DRAWS).map(draw).collect();
            let names: Vec<String> = (0..DRAWS)
                .map(|k| format!("/Im{k} {} 0 R", 10 + k))
                .collect();
            let mut objects: Vec<(u32, Vec<u8>)> =
                (0..DRAWS as u32).map(|k| (10 + k, image.clone())).collect();
            objects.push((9, image_xobject(200, 200, "/DeviceGray", 1, 8, 0x80)));
            let resources = format!("<< /XObject << {} >> >>", names.join(" "));
            let doc = document(&[content], &resources, objects);
            work_of_render(&doc, 0, Work::RgbaSamplesExpanded)
        };
        let (apart, expected) = page_of(&|k| k);
        let (again, picture) = page_of(&|_| 0);
        assert_eq!(again * DRAWS, apart * 2, "{entries}");
        assert!(picture == expected, "{entries}: the pictures differ");
    }
}
