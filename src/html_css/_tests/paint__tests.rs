fn encoded(format: image::ImageFormat) -> Vec<u8> {
    let img = image::GrayImage::from_pixel(30, 20, image::Luma([9]));
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), format)
        .expect("encode");
    out
}

#[test]
fn test_the_budget_charges_png_and_jpeg_pixels_and_no_other_format() {
    assert_eq!(image_pixels(&encoded(image::ImageFormat::Png)), Some(600));
    assert_eq!(image_pixels(&encoded(image::ImageFormat::Jpeg)), Some(600));
    // The writer does not decode a TIFF, so it must not cost budget.
    assert_eq!(image_pixels(&encoded(image::ImageFormat::Tiff)), None);
    assert_eq!(image_pixels(b"not an image"), None);
}

#[test]
fn test_after_a_refusal_no_later_image_is_admitted() {
    let budget = ImageBudget::new();
    let small = encoded(image::ImageFormat::Png);
    assert!(budget.admit(&small));
    budget.used.set(MAX_TOTAL_IMAGE_PIXELS);
    assert!(!budget.admit(&small));
    // Even a tiny image is refused once the conversion has failed.
    budget.used.set(0);
    assert!(!budget.admit(&small));
    assert!(budget.check().is_err());
}

use super::*;
use crate::html_css::css::{parse_stylesheet, ComputedStyles};
use crate::html_css::html::parse_document;
use crate::html_css::layout::{build_box_tree, run_layout};
use crate::html_css::paginate::{paginate, PageConfig};
use crate::writer::{EmbeddedFont, PdfWriter};
use taffy::prelude::Size;

const DEJAVU: &[u8] = include_bytes!("../../../tests/fixtures/fonts/DejaVuSans.ttf");

#[test]
fn smoke_paint_produces_pdf_with_pages() {
    let html = "<html><body><p>Hello world</p></body></html>";
    let css = "";
    let dom: &'static _ = Box::leak(Box::new(parse_document(html)));
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let tree = build_box_tree(dom, ss).unwrap();
    let layout = run_layout(
        &tree,
        |id| {
            let node = tree.get(id);
            let Some(elem_id) = node.element else {
                return ComputedStyles::default();
            };
            let element = dom.element(elem_id).unwrap();
            crate::html_css::css::cascade(ss, element, None)
        },
        Size {
            width: 600.0,
            height: 800.0,
        },
        &crate::html_css::css::CalcContext::default(),
        12.0,
    );
    let doc = paginate(&tree, &layout, PageConfig::a4()).unwrap();
    assert!(!doc.pages.is_empty());

    let mut writer = PdfWriter::new();
    let font = EmbeddedFont::from_data(Some("DejaVuSans".to_string()), DEJAVU.to_vec())
        .expect("DejaVuSans");
    let rn = writer.register_embedded_font(font);

    paint_document(
        &mut writer,
        &doc,
        &tree,
        |id| {
            let node = tree.get(id);
            let elem_id = node.element?;
            let element = dom.element(elem_id).unwrap();
            Some(crate::html_css::css::cascade(ss, element, None))
        },
        &rn,
        12.0,
        |_id| None,
        |_id| None,
        |_id| None,
        |_id| None,
        |_id| None,
        |_id| None,
    );

    let bytes = writer.finish().expect("PDF emission");
    assert!(bytes.starts_with(b"%PDF-1.7"));
    assert!(bytes.len() > 1000); // Embedded font alone is hundreds of KB.
}

#[test]
fn decode_image_src_base64_png() {
    // 1×1 transparent PNG, pre-encoded base64.
    let src = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkAAIAAAoAAv/lxKUAAAAASUVORK5CYII=";
    let bytes = decode_image_src(src).expect("decode");
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "got {:?}",
        &bytes[..8.min(bytes.len())]
    );
}

#[test]
fn decode_image_src_rejects_http() {
    assert!(decode_image_src("https://example.com/x.png").is_none());
    assert!(decode_image_src("/local/path.png").is_none());
}

#[test]
fn opacity_absent_is_fully_opaque() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet("p { color: red; }").unwrap()));
    let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document("<p>x</p>")));
    let p_id = dom.iter_elements().find(|&id| {
        matches!(&dom.node(id).kind, crate::html_css::html::NodeKind::Element { tag, .. } if tag == "p")
    }).unwrap();
    let el = dom.element(p_id).unwrap();
    let styles = cascade(ss, el, None);
    assert_eq!(opacity_for(&styles), 1.0);
}

#[test]
fn opacity_number_parses() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet("p { opacity: 0.25; }").unwrap()));
    let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document("<p>x</p>")));
    let p_id = dom.iter_elements().find(|&id| {
        matches!(&dom.node(id).kind, crate::html_css::html::NodeKind::Element { tag, .. } if tag == "p")
    }).unwrap();
    let el = dom.element(p_id).unwrap();
    let styles = cascade(ss, el, None);
    assert!((opacity_for(&styles) - 0.25).abs() < 1e-4);
}

#[test]
fn translate_offset_parses_two_lengths() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    let ss: &'static _ =
        Box::leak(Box::new(parse_stylesheet("p { transform: translate(10px, 20px); }").unwrap()));
    let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document("<p>x</p>")));
    let p_id = dom.iter_elements().find(|&id| {
        matches!(&dom.node(id).kind, crate::html_css::html::NodeKind::Element { tag, .. } if tag == "p")
    }).unwrap();
    let el = dom.element(p_id).unwrap();
    let styles = cascade(ss, el, None);
    assert_eq!(translate_offset_for(&styles), (10.0, 20.0));
}

#[test]
fn translate_x_only_sets_dx() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    let ss: &'static _ =
        Box::leak(Box::new(parse_stylesheet("p { transform: translateX(7px); }").unwrap()));
    let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document("<p>x</p>")));
    let p_id = dom.iter_elements().find(|&id| {
        matches!(&dom.node(id).kind, crate::html_css::html::NodeKind::Element { tag, .. } if tag == "p")
    }).unwrap();
    let el = dom.element(p_id).unwrap();
    let styles = cascade(ss, el, None);
    assert_eq!(translate_offset_for(&styles), (7.0, 0.0));
}

#[test]
fn decode_image_src_percent_encoded() {
    let src = "data:text/plain,%48%69";
    let bytes = decode_image_src(src).expect("decode");
    assert_eq!(&bytes[..], b"Hi");
}

/// Regression: CSS `font-size` rules must affect the painted PDF.
/// Previously `paint_page` used a single global `font_size_px = 12`
/// for every box, so `h1 { font-size: 72pt }` had no effect.
#[test]
fn css_font_size_rule_changes_output() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    use crate::html_css::paginate::paginate;

    fn make_pdf(css: &'static str) -> Vec<u8> {
        let html = "<html><body><h1>Big</h1><p>Small</p></body></html>";
        let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document(html)));
        let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
        let tree = crate::html_css::layout::build_box_tree(dom, ss).unwrap();
        let layout = crate::html_css::layout::run_layout(
            &tree,
            |id| {
                let node = tree.get(id);
                let Some(elem_id) = node.element else {
                    return ComputedStyles::default();
                };
                cascade(ss, dom.element(elem_id).unwrap(), None)
            },
            taffy::prelude::Size {
                width: 600.0,
                height: 800.0,
            },
            &crate::html_css::css::CalcContext::default(),
            12.0,
        );
        let doc = paginate(&tree, &layout, crate::html_css::paginate::PageConfig::a4()).unwrap();
        let mut writer = PdfWriter::new();
        let font =
            EmbeddedFont::from_data(Some("DejaVuSans".to_string()), DEJAVU.to_vec()).unwrap();
        let rn = writer.register_embedded_font(font);
        paint_document(
            &mut writer,
            &doc,
            &tree,
            |id| {
                let node = tree.get(id);
                let elem_id = node.element?;
                Some(cascade(ss, dom.element(elem_id).unwrap(), None))
            },
            &rn,
            12.0,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
        );
        writer.finish().unwrap()
    }

    let no_css = make_pdf("");
    let with_css = make_pdf("h1 { font-size: 72pt; } p { font-size: 6pt; }");

    // The PDFs must differ: different font sizes produce different
    // content streams. Before the fix both were identical because
    // the global 12pt was used for every box.
    assert_ne!(
        no_css, with_css,
        "CSS font-size had no effect on output — paint_page is ignoring style_for"
    );
}

#[test]
fn css_color_rule_changes_output() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    use crate::html_css::paginate::paginate;

    fn make(css: &'static str) -> Vec<u8> {
        let html = "<html><body><p>text</p></body></html>";
        let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document(html)));
        let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
        let tree = crate::html_css::layout::build_box_tree(dom, ss).unwrap();
        let layout = crate::html_css::layout::run_layout(
            &tree,
            |id| {
                let node = tree.get(id);
                let Some(e) = node.element else {
                    return ComputedStyles::default();
                };
                cascade(ss, dom.element(e).unwrap(), None)
            },
            taffy::prelude::Size {
                width: 600.0,
                height: 800.0,
            },
            &crate::html_css::css::CalcContext::default(),
            12.0,
        );
        let doc = paginate(&tree, &layout, crate::html_css::paginate::PageConfig::a4()).unwrap();
        let mut writer = PdfWriter::new();
        let font =
            EmbeddedFont::from_data(Some("DejaVuSans".to_string()), DEJAVU.to_vec()).unwrap();
        let rn = writer.register_embedded_font(font);
        paint_document(
            &mut writer,
            &doc,
            &tree,
            |id| {
                let n = tree.get(id);
                let e = n.element?;
                Some(cascade(ss, dom.element(e).unwrap(), None))
            },
            &rn,
            12.0,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
        );
        writer.finish().unwrap()
    }

    let black = make("p { color: black; }");
    let red = make("p { color: red; }");
    assert_ne!(black, red, "CSS color had no effect");
}

#[test]
fn css_background_color_changes_output() {
    use crate::html_css::css::{cascade, parse_stylesheet};
    use crate::html_css::paginate::paginate;

    fn make(css: &'static str) -> Vec<u8> {
        let html = "<html><body><p>text</p></body></html>";
        let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document(html)));
        let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
        let tree = crate::html_css::layout::build_box_tree(dom, ss).unwrap();
        let layout = crate::html_css::layout::run_layout(
            &tree,
            |id| {
                let node = tree.get(id);
                let Some(e) = node.element else {
                    return ComputedStyles::default();
                };
                cascade(ss, dom.element(e).unwrap(), None)
            },
            taffy::prelude::Size {
                width: 600.0,
                height: 800.0,
            },
            &crate::html_css::css::CalcContext::default(),
            12.0,
        );
        let doc = paginate(&tree, &layout, crate::html_css::paginate::PageConfig::a4()).unwrap();
        let mut writer = PdfWriter::new();
        let font =
            EmbeddedFont::from_data(Some("DejaVuSans".to_string()), DEJAVU.to_vec()).unwrap();
        let rn = writer.register_embedded_font(font);
        paint_document(
            &mut writer,
            &doc,
            &tree,
            |id| {
                let n = tree.get(id);
                let e = n.element?;
                Some(cascade(ss, dom.element(e).unwrap(), None))
            },
            &rn,
            12.0,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
            |_| None,
        );
        writer.finish().unwrap()
    }

    let no_bg = make("");
    let yellow_bg = make("body { background-color: yellow; }");
    assert_ne!(no_bg, yellow_bg, "CSS background-color had no effect");
}

/// The page content stream of a one-paragraph document under `css`.
fn content_of(html: &'static str, css: &'static str) -> String {
    use crate::html_css::css::{cascade, parse_stylesheet};
    use crate::html_css::paginate::paginate;
    let dom: &'static _ = Box::leak(Box::new(crate::html_css::html::parse_document(html)));
    let ss: &'static _ = Box::leak(Box::new(parse_stylesheet(css).unwrap()));
    let tree = crate::html_css::layout::build_box_tree(dom, ss).unwrap();
    let layout = crate::html_css::layout::run_layout(
        &tree,
        |id| {
            let node = tree.get(id);
            let Some(e) = node.element else {
                return ComputedStyles::default();
            };
            cascade(ss, dom.element(e).unwrap(), None)
        },
        taffy::prelude::Size {
            width: 600.0,
            height: 800.0,
        },
        &crate::html_css::css::CalcContext::default(),
        12.0,
    );
    let doc = paginate(&tree, &layout, crate::html_css::paginate::PageConfig::a4()).unwrap();
    let mut writer = PdfWriter::new();
    let font = EmbeddedFont::from_data(Some("DejaVuSans".to_string()), DEJAVU.to_vec()).unwrap();
    let rn = writer.register_embedded_font(font);
    paint_document(
        &mut writer,
        &doc,
        &tree,
        |id| {
            let n = tree.get(id);
            let e = n.element?;
            Some(cascade(ss, dom.element(e).unwrap(), None))
        },
        &rn,
        12.0,
        |_| None,
        |_| None,
        |_| None,
        |_| None,
        |_| None,
        |_| None,
    );
    let bytes = writer.finish().unwrap();
    let doc = crate::document::PdfDocument::from_bytes(bytes).unwrap();
    String::from_utf8_lossy(&doc.get_page_content_data(0).unwrap()).to_string()
}

/// CSS 2.1 §14.2: `body`'s background propagates to the canvas when the
/// root's is transparent, and paints the whole page. `canvas_background`
/// read the root box's first element child as `body`, but the root box
/// is the anonymous initial containing block and that child is `html`;
/// `body`'s colour propagated nowhere, and `body { background-color }`
/// filled the body's own box only — the test that guarded it passed on
/// the bytes the font dictionaries' random order made different.
#[test]
fn body_background_paints_the_whole_page() {
    let content =
        content_of("<html><body><p>text</p></body></html>", "body { background-color: yellow; }");
    assert!(
        content.contains("1 1 0 rg\n0 0 595.27563 841.88983 re\nf"),
        "the body's yellow covers the A4 canvas; got:\n{content}"
    );
}

/// CSS `font-weight: bold` with one regular face registered painted the
/// same glyphs as normal weight — the bytes the guard compared differed
/// only by the font dictionaries' random order. A weight of 600 or more
/// with no heavier face to switch to is synthesised the way readers do
/// it: the glyphs are filled and stroked (`2 Tr`, §9.3.6) with a line a
/// few hundredths of an em wide in the text colour.
#[test]
fn bold_weight_is_synthesised_by_stroking_the_glyphs() {
    let content = content_of("<p>text</p>", "p { font-weight: bold; }");
    assert!(
        content.contains("2 Tr") && content.contains(" w\n"),
        "bold text is filled and stroked; got:\n{content}"
    );
    let normal = content_of("<p>text</p>", "");
    assert!(!normal.contains("Tr"), "normal weight is untouched; got:\n{normal}");
}

/// The counter-case: a fragment without `html`/`body`. Its first
/// element is a paragraph, and a paragraph's background is its own,
/// not the canvas's.
#[test]
fn a_fragments_first_element_background_is_not_the_canvas() {
    let content = content_of("<p>text</p>", "p { background-color: yellow; }");
    assert!(
        !content.contains("0 0 595.27563 841.88983 re"),
        "a paragraph's background stays on the paragraph; got:\n{content}"
    );
}

/// What is left of the generated text goes out in whole characters.
#[test]
fn test_generated_text_is_painted_up_to_its_limit() {
    let mut generated = GeneratedContent {
        pages: std::collections::HashMap::new(),
        left: 6,
    };
    let taken = ["abc", "éé", "é", "xy", "z"].map(|text| generated.take(text));
    assert_eq!(taken, ["abc", "é", "", "x", ""]);
}
