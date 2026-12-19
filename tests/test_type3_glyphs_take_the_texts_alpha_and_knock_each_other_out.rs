//! A Type 3 font's glyphs take part in the text state like any other font's:
//! the text's constant alpha (`/ca`, `/CA`) reaches a `d1` glyph, which is a mask
//! for the text's paint (ISO 32000-1 §9.6.5), and the glyphs of one text object
//! knock each other out (§9.3.8, `/TK true`, the initial value): two overlapping
//! half-transparent squares show one layer of alpha 0.5 in the overlap, not two.
#![cfg(feature = "rendering")]

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::rendering::{render_page, ImageFormat, RenderOptions};
use pdf_oxide::PdfDocument;

fn stream(extra: &str, content: &str) -> Vec<u8> {
    format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes()
}

/// The red channel of the pixel at column `x`, row `y` of a 100 x 100 pt page
/// rendered at 72 dpi.
fn red_at(pdf: Vec<u8>, x: u32, y: u32) -> u8 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    img.data[((y * img.width + x) * 4) as usize]
}

/// A page showing "aa" in a Type 3 font whose glyph `a` is a 100 x 100 square in
/// a 1000-unit em scaled by 0.01 (one text-space unit), 40 pt, with the glyphs
/// laid fully over each other (Tc = -40). Fill alpha 0.5, black.
fn type3_page(tk: &str) -> Vec<u8> {
    let content = "/GS gs 0 g BT /F1 40 Tf -40 Tc 20 20 Td (aa) Tj ET".to_string();
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS << /ca 0.5 {tk} >> >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", &content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
              /FontMatrix [0.01 0 0 0.01 0 0] /CharProcs << /sq 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /sq] >> \
              /FirstChar 97 /LastChar 97 /Widths [100] >>"
                .to_vec(),
        ),
        (6, 0, stream("", "100 0 0 0 100 100 d1 0 0 100 100 re f")),
    ])
}

#[test]
fn test_overlapping_type3_glyphs_of_one_text_object_show_one_layer() {
    // The overlap of the two squares, at the middle of the glyph: pixel (40, 60).
    let knocked_out = red_at(type3_page("/TK true"), 40, 60);
    let accumulated = red_at(type3_page("/TK false"), 40, 60);
    // Black at alpha 0.5 over white is 127/128; two layers are 63/64.
    assert!(
        (120..=135).contains(&knocked_out) && (55..=72).contains(&accumulated),
        "knocked out {knocked_out} (want one layer, ~128); accumulated {accumulated} (want two, ~64)"
    );
}

/// A large page showing `count` Type 3 glyphs at alpha 0.5 in a font that declares
/// no `/FontBBox`: there is no box to knock a glyph out within.
fn bbox_less_page(count: usize) -> Vec<u8> {
    let content = format!("/GS gs 0 g BT /F1 10 Tf 20 20 Td ({}) Tj ET", "a".repeat(count));
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 4000 4000] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS << /ca 0.5 >> >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", &content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontMatrix [0.01 0 0 0.01 0 0] \
              /CharProcs << /sq 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /sq] >> \
              /FirstChar 97 /LastChar 97 /Widths [100] >>"
                .to_vec(),
        ),
        (6, 0, stream("", "100 0 0 0 100 100 d1 0 0 100 100 re f")),
    ])
}

/// A glyph whose font gives no usable box is painted directly: knocking it out
/// against the whole raster would copy the page, three times, for every glyph of
/// a long text, so a few hundred glyphs on a large page would take minutes.
#[test]
fn test_a_type3_font_without_a_font_bbox_is_painted_directly_and_quickly() {
    use std::sync::mpsc;
    use std::time::Duration;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(bbox_less_page(400)).unwrap();
        let mut opts = RenderOptions::default();
        opts.dpi = 72;
        opts.format = ImageFormat::RawRgba8;
        let img = render_page(&doc, 0, &opts).unwrap();
        // The first glyph spans x 20..30, y 20..30 (page y up).
        let (x, y) = (25u32, img.height - 25);
        let _ = tx.send(img.data[((y * img.width + x) * 4) as usize]);
    });
    let red = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("the page rendered within twenty seconds");
    // Painted at alpha 0.5 over white: not white, and not opaque.
    assert!((100..=160).contains(&red), "the glyph is inked at half alpha: {red}");
}

/// One 100 x 100 unit glyph `a` at alpha 0.5 in 40 pt, with the font's
/// `/FontBBox` as given, and `proc_` as the glyph description.
fn glyph_page(font_bbox: &str, proc_: &str) -> Vec<u8> {
    glyph_page_drawn_by(font_bbox, proc_, "/GS gs 0 g BT /F1 40 Tf 20 20 Td (a) Tj ET")
}

/// [`glyph_page`], its content stream `content`.
fn glyph_page_drawn_by(font_bbox: &str, proc_: &str, content: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS << /ca 0.5 >> >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream("", content)),
        (
            5,
            0,
            format!(
                "<< /Type /Font /Subtype /Type3 /FontBBox {font_bbox} \
                 /FontMatrix [0.01 0 0 0.01 0 0] /CharProcs << /sq 6 0 R >> \
                 /Encoding << /Type /Encoding /Differences [97 /sq] >> \
                 /FirstChar 97 /LastChar 97 /Widths [100] >>"
            )
            .into_bytes(),
        ),
        (6, 0, stream("", proc_)),
    ])
}

/// A glyph larger than its font's declared box, or in a font that declares an
/// empty box (Table 110 allows `[0 0 0 0]`: "no assumptions"), is painted whole.
/// The knockout works in the box, so it must notice the glyph reaching its edge
/// and paint directly, never clip the glyph to the box.
#[test]
fn test_a_glyph_larger_than_its_font_bbox_is_painted_whole() {
    // The square covers x 20..60, y 20..60 (page y up). Pixel (50, 50 from the
    // top) is inside it and far outside any box a 10-unit or empty FontBBox gives.
    let proc_ = "100 0 0 0 100 100 d1 0 0 100 100 re f";
    for bbox in ["[0 0 0 0]", "[0 0 10 10]"] {
        let red = red_at(glyph_page(bbox, proc_), 50, 50);
        assert!(
            (120..=135).contains(&red),
            "FontBBox {bbox}: the glyph is inked at half alpha: {red}"
        );
    }
}

/// A `d0` glyph is painted in the text's graphics state apart from its colour,
/// which it sets itself (ISO 32000-1 9.6.5): the constant alpha reaches it too.
#[test]
fn test_a_d0_glyph_takes_the_texts_alpha() {
    let proc_ = "100 0 d0 0 0 100 100 re f";
    let red = red_at(glyph_page("[0 0 100 100]", proc_), 50, 50);
    assert!((120..=135).contains(&red), "the d0 glyph is inked at half alpha: {red}");
}

/// What a render reports as skipped content, for a page.
fn skipped_by_render(pdf: Vec<u8>) -> Vec<String> {
    use pdf_oxide::extractors::warnings::WarningCategory;
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    render_page(&doc, 0, &opts).unwrap();
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::ContentSkipped)
        .map(|w| w.message)
        .collect()
}

/// Knockout is a thing that opaque text never has to give up: a Type 3 font
/// without a `/FontBBox` that shows fully opaque text loses nothing, so the render
/// reports nothing about it. The same font under transparency does lose it, and says so.
#[test]
fn test_a_type3_glyph_that_loses_no_knockout_reports_nothing() {
    let transparent = bbox_less_page(1);
    // Same length, so the cross-reference offsets stay valid.
    let mut opaque = transparent.clone();
    let at = opaque
        .windows(7)
        .position(|w| w == b"/ca 0.5")
        .expect("the alpha entry");
    opaque[at..at + 7].copy_from_slice(b"/ca 1.0");
    let reported = |pdf: Vec<u8>| {
        skipped_by_render(pdf)
            .iter()
            .any(|m| m.contains("without text knockout"))
    };
    assert!(!reported(opaque), "opaque Type 3 text is not reported as degraded");
    assert!(reported(transparent), "transparent Type 3 text without a box is reported");
}

/// An empty `/FontBBox` (`[0 0 0 0]`, "no assumptions") is no box: the glyph is
/// painted directly and the render says the knockout was given up, instead of
/// padding the empty box into a small one and rendering the glyph twice to find out.
#[test]
fn test_an_empty_font_bbox_is_reported_as_no_usable_box() {
    let proc_ = "100 0 0 0 100 100 d1 0 0 100 100 re f";
    let reported = skipped_by_render(glyph_page("[0 0 0 0]", proc_));
    assert!(reported.iter().any(|m| m.contains("no usable /FontBBox")), "{reported:?}");
}

/// A 100 x 100 page: a (0.5, 0.5, 1) square under a red Type 3 glyph (40 pt, 100 x 100
/// units, covering x 20..60, y 20..60), shown with the graphics state `gs_dict`
/// (an ExtGState body).
fn blended_page(gs_dict: &str) -> Vec<u8> {
    let content = "0.5 0.5 1 rg 0 0 100 100 re f /GS gs 1 0 0 rg BT /F1 40 Tf 20 20 Td (a) Tj ET";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS << {gs_dict} >> >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
              /FontMatrix [0.01 0 0 0.01 0 0] /CharProcs << /sq 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /sq] >> \
              /FirstChar 97 /LastChar 97 /Widths [100] >>"
                .to_vec(),
        ),
        (6, 0, stream("", "100 0 0 0 100 100 d1 0 0 100 100 re f")),
    ])
}

fn rgb_at(pdf: Vec<u8>, x: u32, y: u32) -> [u8; 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    opts.format = ImageFormat::RawRgba8;
    let img = render_page(&doc, 0, &opts).unwrap();
    let i = ((y * img.width + x) * 4) as usize;
    [img.data[i], img.data[i + 1], img.data[i + 2]]
}

/// §11.3.5: under /BM /Multiply red (1,0,0) over the backdrop (0.5,0.5,1) is
/// (0.5,0,0); Normal would leave pure red. The glyph is a mask for the text's paint,
/// blend mode included -- with knockout on (the initial /TK) and off.
#[test]
fn test_a_type3_glyph_is_blended_with_the_texts_blend_mode() {
    for tk in ["/TK true", "/TK false"] {
        let [r, g, b] = rgb_at(blended_page(&format!("/BM /Multiply {tk}")), 40, 60);
        assert!((120..=135).contains(&r) && g < 8 && b < 8, "{tk}: multiplied pixel {r},{g},{b}");
    }
}

/// The page of `blended_page` with the text under a luminosity soft mask whose
/// group paints mid-grey (0.5) over the whole page, and `tk` in the same
/// graphics state.
fn soft_masked_page(tk: &str) -> Vec<u8> {
    let content = "0.5 0.5 1 rg 0 0 100 100 re f /GS gs 1 0 0 rg BT /F1 40 Tf 20 20 Td (a) Tj ET";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS << \
                 /SMask << /Type /Mask /S /Luminosity /G 7 0 R >> {tk} >> >> >> >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream("", content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type3 /FontBBox [0 0 100 100] \
              /FontMatrix [0.01 0 0 0.01 0 0] /CharProcs << /sq 6 0 R >> \
              /Encoding << /Type /Encoding /Differences [97 /sq] >> \
              /FirstChar 97 /LastChar 97 /Widths [100] >>"
                .to_vec(),
        ),
        (6, 0, stream("", "100 0 0 0 100 100 d1 0 0 100 100 re f")),
        (
            7,
            0,
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /S /Transparency /CS /DeviceRGB >>",
                "0.5 g 0 0 100 100 re f",
            ),
        ),
    ])
}

/// §11.6.5.1: the soft mask of the graphics state modulates every paint,
/// text shown in a Type 3 font included. A mid-grey luminosity mask makes the
/// red glyph half opaque over the backdrop (0.5, 0.5, 1): (0.75, 0.25, 0.5),
/// with knockout on (the initial /TK) and off. Unmasked it would be pure red.
#[test]
fn test_a_type3_glyph_is_painted_through_the_texts_soft_mask() {
    for tk in ["/TK true", "/TK false"] {
        let [r, g, b] = rgb_at(soft_masked_page(tk), 40, 60);
        assert!(
            (183..=199).contains(&r) && (56..=72).contains(&g) && (120..=136).contains(&b),
            "{tk}: half-masked pixel {r},{g},{b} (want ~191,64,128)"
        );
    }
}

/// `type3_page` with a `d0` glyph that sets its own colour (black) rather than
/// taking the text's.
fn d0_overlap_page(tk: &str) -> Vec<u8> {
    let mut page = type3_page(tk);
    // Same length as the d1 description, so the cross-reference offsets stay valid.
    let d1: &[u8] = b"100 0 0 0 100 100 d1 0 0 100 100 re f";
    let d0: &[u8] = b"100 0 d0     0 g 0 0 100 100 re f    ";
    assert_eq!(d1.len(), d0.len());
    let at = page
        .windows(d1.len())
        .position(|w| w == d1)
        .expect("the d1 description");
    page[at..at + d0.len()].copy_from_slice(d0);
    page
}

/// A `d0` glyph colours itself but is still an element of its text object's
/// knockout group (§9.3.8): two overlapping half-transparent `d0` squares of one
/// text object show one layer under /TK true and two under /TK false.
#[test]
fn test_overlapping_d0_glyphs_of_one_text_object_show_one_layer() {
    let knocked_out = red_at(d0_overlap_page("/TK true"), 40, 60);
    let accumulated = red_at(d0_overlap_page("/TK false"), 40, 60);
    assert!(
        (120..=135).contains(&knocked_out) && (55..=72).contains(&accumulated),
        "knocked out {knocked_out} (want one layer, ~128); accumulated {accumulated} (want two, ~64)"
    );
}

/// A glyph larger than its font's box is painted whole, also when the clip
/// blanks the box's edge: here the box ends at x = 40 and the clip keeps x < 38
/// and x > 42 only, so the glyph's coverage inside the box never touches the
/// edge while the glyph runs on to x = 60. Its part past the box (x = 50) is
/// painted, at the text's half alpha.
#[test]
fn test_a_glyph_past_its_box_is_painted_whole_under_a_clip_that_blanks_the_edge() {
    let page = glyph_page_drawn_by(
        "[0 0 50 100]",
        "100 0 0 0 100 100 d1 0 0 100 100 re f",
        "0 0 38 100 re 42 0 58 100 re W n /GS gs 0 g BT /F1 40 Tf 20 20 Td (a) Tj ET",
    );
    let red = red_at(page, 50, 50);
    assert!(
        (120..=135).contains(&red),
        "the glyph past its box is painted at half alpha: {red}"
    );
}
