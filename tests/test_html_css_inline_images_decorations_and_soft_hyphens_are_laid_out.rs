//! Inline-level content of the HTML to PDF pipeline that is more than text:
//! an `<img>` in a line, the background, border and padding of an inline
//! element, the `::before` / `::after` text of an inline element, and the
//! hyphen a soft hyphen shows when a line breaks at it (CSS 2.1 §9.4.2,
//! §10.6.1, §10.8 and §12.1; CSS Text 3 §5.4).
//!
//! Before, an inline image was painted at a placeholder of its parent's
//! position, an inline element's background, border and generated text were
//! left out with a warning, and a line was filled as if the hyphen took no
//! room.

use pdf_oxide::api::Pdf;
use pdf_oxide::extractors::warnings::drain_global_warnings;
use pdf_oxide::PdfDocument;

const FONT: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

/// Left margin of the default page, in points (20 mm).
const MARGIN_PT: f32 = 20.0 * 72.0 / 25.4;

/// Points per CSS px.
const PT: f32 = 0.75;

/// A 20 x 10 pixel PNG of one colour.
const PNG_20_BY_10: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABQAAAAKCAIAAAA7N+mxAAAAFElEQVR4nGNgaPhPPhrVPKqZEAIAza8rSBhvBrcAAAAASUVORK5CYII=";

fn convert(html: &str, css: &str) -> PdfDocument {
    let pdf = Pdf::from_html_css(html, css, FONT.to_vec()).expect("convert");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("reopen")
}

/// `(bottom y, left x, right x, word)` of every word on the page: its
/// characters, split at spaces and at gaps between characters, so that the
/// pieces a line is painted in are told apart however the extractor merges
/// them into spans.
fn spans(doc: &PdfDocument) -> Vec<(f32, f32, f32, String)> {
    let mut words: Vec<(f32, f32, f32, String)> = Vec::new();
    let mut last: Option<(f32, f32)> = None;
    for c in doc.extract_chars(0).expect("chars") {
        let (x, y, w) = (c.bbox.x, c.bbox.y, c.bbox.width);
        if c.char.is_whitespace() {
            last = None;
            continue;
        }
        let joins =
            last.is_some_and(|(right, base)| (base - y).abs() < 0.5 && (x - right).abs() < 0.5);
        match words.last_mut() {
            Some(word) if joins => {
                word.2 = x + w;
                word.3.push(c.char);
            },
            _ => words.push((y, x, x + w, c.char.to_string())),
        }
        last = Some((x + w, y));
    }
    words
}

fn span_with<'a>(s: &'a [(f32, f32, f32, String)], needle: &str) -> &'a (f32, f32, f32, String) {
    s.iter()
        .find(|x| x.3.contains(needle))
        .unwrap_or_else(|| panic!("{needle:?} not on the page: {s:?}"))
}

/// What the page's content stream paints: filled rectangles with their fill
/// colour, and images with the rectangle their matrix maps the unit square to.
#[derive(Debug, Default)]
struct Painted {
    /// `(x, y, width, height, [r, g, b])`, in points.
    fills: Vec<(f32, f32, f32, f32, [f32; 3])>,
    /// `(x, y, width, height)`, in points.
    images: Vec<(f32, f32, f32, f32)>,
}

fn painted(doc: &PdfDocument) -> Painted {
    let content = String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string();
    let mut out = Painted::default();
    let mut stack: Vec<f32> = Vec::new();
    let mut fill = [0.0f32; 3];
    let mut pending: Vec<(f32, f32, f32, f32)> = Vec::new();
    let mut matrix = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
    for token in content.split_ascii_whitespace() {
        if let Ok(v) = token.parse::<f32>() {
            stack.push(v);
            continue;
        }
        let n = stack.len();
        match token {
            "rg" if n >= 3 => fill = [stack[n - 3], stack[n - 2], stack[n - 1]],
            "re" if n >= 4 => {
                pending.push((stack[n - 4], stack[n - 3], stack[n - 2], stack[n - 1]))
            },
            "f" | "f*" => {
                for r in pending.drain(..) {
                    out.fills.push((r.0, r.1, r.2, r.3, fill));
                }
            },
            "S" | "n" | "B" | "b" => pending.clear(),
            "cm" if n >= 6 => {
                matrix.copy_from_slice(&stack[n - 6..]);
            },
            "Q" => matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            "Do" => out
                .images
                .push((matrix[4], matrix[5], matrix[0], matrix[3])),
            _ => {},
        }
        stack.clear();
    }
    out
}

fn fills_of(p: &Painted, rgb: [f32; 3]) -> Vec<(f32, f32, f32, f32)> {
    p.fills
        .iter()
        .filter(|f| f.4.iter().zip(rgb).all(|(a, b)| (a - b).abs() < 0.01))
        .map(|f| (f.0, f.1, f.2, f.3))
        .collect()
}

#[test]
fn test_an_inline_image_takes_its_size_and_place_in_the_line() {
    let doc = convert(
        &format!("<p>before <img src='{PNG_20_BY_10}' width='40' height='30'> after</p>"),
        "",
    );
    let p = painted(&doc);
    assert_eq!(p.images.len(), 1, "{p:?}");
    let (ix, iy, iw, ih) = p.images[0];
    assert!((iw - 40.0 * PT).abs() < 0.1 && (ih - 30.0 * PT).abs() < 0.1, "{p:?}");
    let s = spans(&doc);
    let before = span_with(&s, "before");
    let after = span_with(&s, "after");
    assert!(ix >= before.2 - 0.5, "the image follows the text before it: {ix} {before:?}");
    assert!(
        after.1 >= ix + iw - 0.5,
        "the text after it follows the image: {after:?} {ix}+{iw}"
    );
    // The image sits on the baseline (its bottom edge on it), so its bottom is
    // close to the bottom of the text's box, a descent below the baseline.
    assert!((iy - before.0).abs() < 4.0, "image bottom {iy}, text bottom {}", before.0);
}

#[test]
fn test_an_inline_image_without_a_size_takes_its_own_pixels() {
    let doc = convert(&format!("<p>a <img src='{PNG_20_BY_10}'> b</p>"), "");
    let p = painted(&doc);
    assert_eq!(p.images.len(), 1, "{p:?}");
    let (_, _, iw, ih) = p.images[0];
    assert!((iw - 20.0 * PT).abs() < 0.1 && (ih - 10.0 * PT).abs() < 0.1, "{p:?}");
}

#[test]
fn test_an_inline_image_with_one_side_given_keeps_its_aspect_ratio() {
    let doc = convert(&format!("<p>a <img src='{PNG_20_BY_10}' style='width: 60px'> b</p>"), "");
    let p = painted(&doc);
    let (_, _, iw, ih) = p.images[0];
    assert!((iw - 60.0 * PT).abs() < 0.1 && (ih - 30.0 * PT).abs() < 0.1, "{p:?}");
}

#[test]
fn test_a_tall_inline_image_makes_its_line_taller() {
    let plain = convert("<p>one<br>two</p>", "");
    let tall = convert(
        &format!("<p>one <img src='{PNG_20_BY_10}' width='10' height='80'><br>two</p>"),
        "",
    );
    // The first line's baseline moves down to the image's bottom, and the
    // second line stays a line below it.
    let at = |doc: &PdfDocument, w: &str| span_with(&spans(doc), w).0;
    assert!(
        at(&tall, "one") < at(&plain, "one") - 50.0 * PT,
        "{} {}",
        at(&tall, "one"),
        at(&plain, "one")
    );
    let gap = |doc: &PdfDocument| at(doc, "one") - at(doc, "two");
    assert!((gap(&tall) - gap(&plain)).abs() < 1.0, "{} {}", gap(&tall), gap(&plain));
}

#[test]
fn test_the_background_of_an_inline_element_covers_its_text() {
    let _ = drain_global_warnings();
    let doc = convert("<p>one <span style='background-color: #ff0000'>two</span> three</p>", "");
    let reds = fills_of(&painted(&doc), [1.0, 0.0, 0.0]);
    assert_eq!(reds.len(), 1, "one fragment, one rectangle: {reds:?}");
    let (x, y, w, h) = reds[0];
    let s = spans(&doc);
    let two = span_with(&s, "two");
    assert!(x <= two.1 + 0.5 && x + w >= two.2 - 0.5, "{reds:?} covers {two:?}");
    assert!(x > span_with(&s, "one").1 + 1.0, "it starts after the text before it: {reds:?}");
    assert!(y <= two.0 + 0.5 && y + h > two.0 + 6.0, "{reds:?} spans the line of {two:?}");
    let said = drain_global_warnings();
    assert!(!said.iter().any(|w| w.message.contains("inline element")), "{said:?}");
}

#[test]
fn test_an_inline_background_is_painted_on_each_line_the_element_spans() {
    let doc = convert(
        "<div style='width: 120px'>one <span style='background-color: #00ff00'>alpha beta \
         gamma delta</span> two</div>",
        "",
    );
    let greens = fills_of(&painted(&doc), [0.0, 1.0, 0.0]);
    assert!(greens.len() >= 2, "a fragment per line: {greens:?}");
    let mut ys: Vec<i32> = greens.iter().map(|g| g.1.round() as i32).collect();
    ys.dedup();
    assert_eq!(ys.len(), greens.len(), "each on a line of its own: {greens:?}");
}

#[test]
fn test_the_border_and_padding_of_an_inline_element_take_room_in_the_line() {
    let plain = convert("<p>one <span>two</span> three</p>", "");
    let boxed = convert(
        "<p>one <span style='border: 2px solid #0000ff; padding: 0 4px'>two</span> three</p>",
        "",
    );
    let (sp, sb) = (spans(&plain), spans(&boxed));
    let shift_two = span_with(&sb, "two").1 - span_with(&sp, "two").1;
    let shift_three = span_with(&sb, "three").1 - span_with(&sp, "three").1;
    // Left border and padding before the text; both sides before what follows.
    assert!((shift_two - 6.0 * PT).abs() < 0.5, "{shift_two}");
    assert!((shift_three - 12.0 * PT).abs() < 0.5, "{shift_three}");
    let blues = fills_of(&painted(&boxed), [0.0, 0.0, 1.0]);
    assert_eq!(blues.len(), 4, "four sides of the border: {blues:?}");
    let left = blues.iter().map(|b| b.0).fold(f32::INFINITY, f32::min);
    let right = blues.iter().map(|b| b.0 + b.2).fold(0.0f32, f32::max);
    let two = span_with(&sb, "two");
    assert!((two.1 - left - 6.0 * PT).abs() < 0.5, "{left} {two:?}");
    assert!((right - two.2 - 6.0 * PT).abs() < 0.5, "{right} {two:?}");
}

#[test]
fn test_generated_content_of_an_inline_element_is_set_in_its_line() {
    let _ = drain_global_warnings();
    let css = "span::before { content: '[[' } span::after { content: ']]' }";
    let plain = convert("<p>one <span>two</span> three</p>", "");
    let doc = convert("<p>one <span>two</span> three</p>", css);
    let text = doc.extract_text(0).unwrap();
    let squashed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(squashed.contains("one [[two]] three"), "{text:?}");
    let (s, sp) = (spans(&doc), spans(&plain));
    let open = span_with(&s, "[[");
    let two = span_with(&s, "two");
    assert!((open.0 - two.0).abs() < 0.5, "on the line of the text: {open:?} {two:?}");
    assert!(
        span_with(&s, "three").1 > span_with(&sp, "three").1 + 5.0,
        "what follows makes room for it"
    );
    let said = drain_global_warnings();
    assert!(!said.iter().any(|w| w.message.contains("generated content")), "{said:?}");
}

#[test]
fn test_a_line_broken_at_a_soft_hyphen_has_room_for_the_hyphen() {
    // The width of the line "xx aaaa" plus one px: the hyphen does not fit
    // after "aaaa", so the line breaks before "aaaa" instead.
    let probe = convert("<p><span>xx aaaa</span></p>", "");
    let s = spans(&probe);
    let fit_px = (span_with(&s, "aaaa").2 - MARGIN_PT) / PT + 1.0;
    let doc = convert(&format!("<p style='width: {fit_px}px'>xx aaaa\u{ad}bbbb</p>"), "");
    let right_limit = MARGIN_PT + fit_px * PT + 0.3;
    let s = spans(&doc);
    for (_, _, right, text) in &s {
        assert!(
            *right <= right_limit,
            "{text:?} runs past the block: {right} > {right_limit} {s:?}"
        );
    }
    let all: String = s.iter().map(|x| x.3.as_str()).collect();
    assert!(all.contains("aaaa-"), "the word still breaks at its soft hyphen: {s:?}");
}

#[test]
fn test_the_background_of_an_inline_element_is_painted_under_those_inside_it() {
    let doc = convert(
        "<p><span style='background-color: #ffff00'>a <b style='background-color: #ff0000'>b</b> \
         c</span></p>",
        "",
    );
    let p = painted(&doc);
    let at = |rgb: [f32; 3]| {
        p.fills
            .iter()
            .position(|f| f.4.iter().zip(rgb).all(|(a, b)| (a - b).abs() < 0.01))
            .expect("painted")
    };
    assert!(at([1.0, 1.0, 0.0]) < at([1.0, 0.0, 0.0]), "outer first: {p:?}");
}

#[test]
fn test_an_image_wider_than_its_max_width_is_scaled_down_with_its_ratio() {
    let doc = convert(
        &format!("<div style='width: 100px'><img src='{PNG_20_BY_10}' width='400' style='max-width: 100%'></div>"),
        "",
    );
    let p = painted(&doc);
    let (_, _, iw, ih) = p.images[0];
    assert!((iw - 100.0 * PT).abs() < 0.1 && (ih - 50.0 * PT).abs() < 0.1, "{p:?}");
}

#[test]
fn test_an_image_in_no_line_is_left_out_and_that_is_said() {
    let _ = drain_global_warnings();
    let doc = convert(
        &format!("<div style='display: flex'><img src='{PNG_20_BY_10}' width='40' height='30'><div>x</div></div>"),
        "",
    );
    assert!(painted(&doc).images.is_empty());
    let said = drain_global_warnings();
    assert!(
        said.iter()
            .any(|w| w.message.contains("image that is in no line")),
        "{said:?}"
    );
}
