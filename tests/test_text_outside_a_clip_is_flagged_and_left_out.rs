//! Text a clip hides is flagged `clipped` and left out of the page's text,
//! whatever the size of the form that clips it.
//!
//! ISO 32000-1:2008 Table 95: a form XObject's `/BBox` "shall be used to clip
//! the form XObject", and §8.5.4: the clipping path bounds what is painted.
//! Whether a glyph shows therefore does not depend on how much of the page a
//! form covers. Text outside a form's box was dropped only when the form
//! covered less than 60 % of the page, and a `re W n` clip was not followed
//! for text at all, so the same hidden words vanished or stayed by the
//! form's size and a clipped run read as page text.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::page_read_options::{ClippedText, PageReadOptions};
use pdf_oxide::PdfDocument;

const FONT: &[u8] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";

/// One 612 x 792 page with `content`, Helvetica as `/F1`, and the forms
/// `/Fm1`, `/Fm2` given as `(dictionary entries, content)`.
fn page(content: &str, forms: &[(&str, &str)]) -> Vec<u8> {
    let mut xobjects = String::new();
    let mut objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, FONT.to_vec()),
    ];
    for (i, (dict, body)) in forms.iter().enumerate() {
        let id = 6 + i as u32;
        xobjects.push_str(&format!("/Fm{} {id} 0 R ", i + 1));
        objects.push((
            id,
            0,
            stream_body(
                &format!(
                    "/Type /XObject /Subtype /Form {dict} /Resources << /Font << /F1 5 0 R >> >>"
                ),
                body.as_bytes(),
            ),
        ));
    }
    objects.push((
        3,
        0,
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> /XObject << {xobjects}>> >> /Contents 4 0 R >>"
        )
        .into_bytes(),
    ));
    build_pdf_from_objects(&objects)
}

fn keep(bytes: Vec<u8>) -> PdfDocument {
    PdfDocument::from_bytes(bytes)
        .unwrap()
        .with_page_read_options(PageReadOptions::default().with_clipped_text(ClippedText::Keep))
}

/// `(text, clipped)` of every span on page 0 read keeping clipped text.
fn flags(bytes: Vec<u8>) -> Vec<(String, bool)> {
    keep(bytes)
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| (s.text.trim().to_string(), s.clipped))
        .collect()
}

fn flag_of(spans: &[(String, bool)], word: &str) -> bool {
    spans
        .iter()
        .find(|(t, _)| t.contains(word))
        .unwrap_or_else(|| panic!("{word} not among {spans:?}"))
        .1
}

/// A form whose box covers `w` x `h` points from the origin, with one run
/// inside the box and one past its right edge.
fn form(w: u32, h: u32, inside: &str, outside: &str) -> (String, String) {
    (
        format!("/BBox [0 0 {w} {h}]"),
        format!(
            "BT /F1 12 Tf 20 20 Td ({inside}) Tj ET BT /F1 12 Tf {} 20 Td ({outside}) Tj ET",
            w + 40
        ),
    )
}

#[test]
fn test_a_form_clips_its_text_to_its_box_whatever_share_of_the_page_it_covers() {
    // 540 x 600 is 67 % of the page, 200 x 150 about 6 %.
    let (d1, c1) = form(540, 600, "Largeinside", "Largeoutside");
    let (d2, c2) = form(200, 150, "Smallinside", "Smalloutside");
    let pdf = page("q /Fm1 Do Q q 1 0 0 1 0 620 cm /Fm2 Do Q", &[(&d1, &c1), (&d2, &c2)]);

    let spans = flags(pdf.clone());
    assert!(!flag_of(&spans, "Largeinside"));
    assert!(!flag_of(&spans, "Smallinside"));
    assert!(flag_of(&spans, "Largeoutside"), "{spans:?}");
    assert!(flag_of(&spans, "Smalloutside"), "{spans:?}");

    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Largeinside") && text.contains("Smallinside"), "{text:?}");
    assert!(!text.contains("Largeoutside"), "{text:?}");
    assert!(!text.contains("Smalloutside"), "{text:?}");
}

#[test]
fn test_a_rectangle_clip_hides_a_run_from_the_text_and_flags_it_in_the_spans() {
    let pdf = page(
        "BT /F1 12 Tf 72 700 Td (Shownbefore) Tj ET \
         q 72 600 200 40 re W n \
         BT /F1 12 Tf 80 610 Td (Shownwithin) Tj ET \
         BT /F1 12 Tf 80 500 Td (Hiddenbelow) Tj ET \
         Q \
         BT /F1 12 Tf 80 400 Td (Shownafter) Tj ET",
        &[],
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    // The spans and characters carry it, flagged, by default.
    let spans: Vec<(String, bool)> = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| (s.text.trim().to_string(), s.clipped))
        .collect();
    assert!(flag_of(&spans, "Hiddenbelow"), "{spans:?}");
    for word in ["Shownbefore", "Shownwithin", "Shownafter"] {
        assert!(!flag_of(&spans, word), "{word}: {spans:?}");
    }
    let chars = doc.extract_chars(0).unwrap();
    let hidden: String = chars.iter().filter(|c| c.clipped).map(|c| c.char).collect();
    assert_eq!(hidden, "Hiddenbelow");
    // The page's reading leaves it out.
    let visible = doc.extract_visible_spans(0).unwrap();
    assert!(!visible.iter().any(|s| s.text.contains("Hiddenbelow")));
    assert!(doc
        .extract_visible_chars(0)
        .unwrap()
        .iter()
        .all(|c| !c.clipped));
    let words = doc.extract_words(0).unwrap();
    assert!(!words.iter().any(|w| w.text.contains("Hiddenbelow")), "words");
    let lines = doc.extract_text_lines(0).unwrap();
    assert!(!lines.iter().any(|l| l.text.contains("Hiddenbelow")), "lines");
    let options = pdf_oxide::search::SearchOptions::new().with_literal(true);
    let found = pdf_oxide::search::TextSearcher::search(&doc, "Hiddenbelow", &options).unwrap();
    assert!(found.is_empty(), "search found {found:?}");

    let text = doc.extract_text(0).unwrap();
    assert!(!text.contains("Hiddenbelow"), "{text:?}");
    assert!(text.contains("Shownwithin") && text.contains("Shownafter"), "{text:?}");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).unwrap();
    let html = doc.to_html(0, &options).unwrap();
    let plain = doc.to_plain_text(0, &options).unwrap();
    for (name, out) in [("markdown", &md), ("html", &html), ("plain", &plain)] {
        assert!(!out.contains("Hiddenbelow"), "{name}: {out:?}");
        assert!(out.contains("Shownwithin"), "{name}: {out:?}");
    }
}

#[test]
fn test_kept_clipped_text_reaches_every_text_surface() {
    let pdf = page("q 72 600 200 40 re W n BT /F1 12 Tf 80 500 Td (Hiddenbelow) Tj ET Q", &[]);
    let doc = keep(pdf);
    assert!(doc.extract_text(0).unwrap().contains("Hiddenbelow"));
    let chars = doc.extract_chars(0).unwrap();
    assert!(!chars.is_empty() && chars.iter().all(|c| c.clipped), "{chars:?}");
}

#[test]
fn test_two_rectangles_in_one_clip_show_text_in_either_and_hide_the_gap() {
    let pdf = page(
        "q 72 600 100 40 re 300 600 100 40 re W n \
         BT /F1 12 Tf 80 610 Td (Leftbox) Tj ET \
         BT /F1 12 Tf 310 610 Td (Rightbox) Tj ET \
         BT /F1 12 Tf 200 610 Td (Gapword) Tj ET Q",
        &[],
    );
    let spans = flags(pdf);
    assert!(!flag_of(&spans, "Leftbox"));
    assert!(!flag_of(&spans, "Rightbox"));
    assert!(flag_of(&spans, "Gapword"), "{spans:?}");
}

#[test]
fn test_successive_clips_intersect() {
    let pdf = page(
        "q 72 500 300 200 re W n 72 600 100 100 re W n \
         BT /F1 12 Tf 80 610 Td (Bothclips) Tj ET \
         BT /F1 12 Tf 250 520 Td (Firstonly) Tj ET Q",
        &[],
    );
    let spans = flags(pdf);
    assert!(!flag_of(&spans, "Bothclips"));
    assert!(flag_of(&spans, "Firstonly"), "{spans:?}");
}

#[test]
fn test_a_clip_of_another_shape_hides_what_lies_outside_its_box() {
    // A diamond: a glyph far outside its box is hidden; one in the box's
    // corner, outside the diamond itself, is not judged hidden.
    let pdf = page(
        "q 300 500 m 400 600 l 300 700 l 200 600 l h W n \
         BT /F1 12 Tf 60 100 Td (Faroutside) Tj ET \
         BT /F1 12 Tf 202 505 Td (Boxcorner) Tj ET Q",
        &[],
    );
    let spans = flags(pdf);
    assert!(flag_of(&spans, "Faroutside"), "{spans:?}");
    assert!(!flag_of(&spans, "Boxcorner"), "{spans:?}");
}

#[test]
fn test_a_form_matrix_moves_the_box_that_clips_the_form() {
    // The box [0 0 100 100] scaled by 2 and moved to (50, 50) covers 50..250:
    // a run at form (110, 20), page (270, 90), is outside it, one at form
    // (30, 20), page (110, 90), inside.
    let pdf = page(
        "q /Fm1 Do Q",
        &[(
            "/BBox [0 0 100 100] /Matrix [2 0 0 2 50 50]",
            "BT /F1 6 Tf 30 20 Td (Movedinside) Tj ET BT /F1 6 Tf 110 20 Td (Movedoutside) Tj ET",
        )],
    );
    let spans = flags(pdf);
    assert!(!flag_of(&spans, "Movedinside"), "{spans:?}");
    assert!(flag_of(&spans, "Movedoutside"), "{spans:?}");
}

#[test]
fn test_a_clip_set_before_a_form_clips_what_the_form_draws_past_it() {
    // The page clips to x 0..300 before drawing a form whose box is wider; a
    // run of the form past x 300 is hidden by the page's clip.
    let pdf = page(
        "q 0 0 300 792 re W n /Fm1 Do Q",
        &[(
            "/BBox [0 0 600 792]",
            "BT /F1 12 Tf 50 400 Td (Insideboth) Tj ET BT /F1 12 Tf 400 400 Td (Pastthepage) Tj ET",
        )],
    );
    let spans = flags(pdf);
    assert!(!flag_of(&spans, "Insideboth"), "{spans:?}");
    assert!(flag_of(&spans, "Pastthepage"), "{spans:?}");
}

#[test]
fn test_a_glyph_across_a_clip_edge_is_kept_and_one_only_grazing_it_is_hidden() {
    let pdf = page("q 0 0 100 792 re W n BT /F1 12 Tf 70 400 Td (Acrosstheedgeofit) Tj ET Q", &[]);
    let chars = keep(pdf).extract_chars(0).unwrap();
    let shown: String = chars
        .iter()
        .filter(|c| !c.clipped)
        .map(|c| c.char)
        .collect();
    let hidden: String = chars.iter().filter(|c| c.clipped).map(|c| c.char).collect();
    assert!(!shown.is_empty() && !hidden.is_empty(), "{shown:?} / {hidden:?}");
    // A glyph a tenth or more of whose box lies inside is kept; a hidden glyph
    // lies past the edge but for less than that.
    let inside = |c: &pdf_oxide::layout::TextChar| (101.0 - c.bbox.x).clamp(0.0, c.bbox.width);
    assert!(chars
        .iter()
        .filter(|c| !c.clipped)
        .all(|c| inside(c) >= 0.1 * c.bbox.width));
    assert!(chars
        .iter()
        .filter(|c| c.clipped)
        .all(|c| inside(c) < 0.1 * c.bbox.width));
}

#[test]
fn test_invisible_text_inside_a_clip_is_not_clipped() {
    let pdf = page("q 72 600 200 40 re W n BT 3 Tr /F1 12 Tf 80 610 Td (Searchlayer) Tj ET Q", &[]);
    let spans = flags(pdf.clone());
    assert!(!flag_of(&spans, "Searchlayer"));
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Searchlayer"), "{text:?}");
}

#[test]
fn test_a_clip_set_in_a_long_stream_is_followed() {
    // Over 256 kB of graphics before the text, and the clip outside any `q`:
    // the text parser then reads the stream's text regions alone, and must
    // still carry the clip to them.
    let mut content = String::from("72 600 200 40 re W n ");
    while content.len() < 300 * 1024 {
        content.push_str("0.5 g 10 10 5 5 re f ");
    }
    content.push_str("BT /F1 12 Tf 80 610 Td (Shownwithin) Tj ET ");
    content.push_str("BT /F1 12 Tf 80 500 Td (Hiddenbelow) Tj ET");
    let spans = flags(page(&content, &[]));
    assert!(!flag_of(&spans, "Shownwithin"));
    assert!(flag_of(&spans, "Hiddenbelow"), "{spans:?}");
}

#[test]
fn test_a_turned_run_is_judged_by_where_it_runs_not_by_an_upright_box() {
    // A long line turned a quarter round runs up the page by its advance,
    // close inside the right edge of a clip that covers the page. Taken as
    // an upright box it would run past the edge by its whole length.
    let pdf = page(
        "q 0 0 612 792 re W n \
         BT /F1 10 Tf 0 1 -1 0 600 100 Tm \
         [(Aturnedlinerunningupthepagejustinsideitsedge) -3000 (andonemore)] TJ ET \
         Q \
         q 0 0 300 792 re W n BT /F1 10 Tf 0 1 -1 0 400 100 Tm (Turnedbeyondtheclip) Tj ET Q",
        &[],
    );
    let spans = flags(pdf.clone());
    assert!(!flag_of(&spans, "Aturnedline"), "{spans:?}");
    assert!(!flag_of(&spans, "andonemore"), "{spans:?}");
    assert!(flag_of(&spans, "Turnedbeyond"), "{spans:?}");
    let text = PdfDocument::from_bytes(pdf.clone())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Aturnedline") && text.contains("andonemore"), "{text:?}");
    assert!(!text.contains("Turnedbeyond"), "{text:?}");
    let chars = keep_chars_flags(pdf);
    assert!(chars.iter().all(|&(x, clipped)| clipped == (x < 500.0)), "{chars:?}");
}

/// `(x of the glyph's box, clipped)` of every character on page 0, clipped
/// ones included.
fn keep_chars_flags(pdf: Vec<u8>) -> Vec<(f32, bool)> {
    keep(pdf)
        .extract_chars(0)
        .unwrap()
        .into_iter()
        .map(|c| (c.bbox.x, c.clipped))
        .collect()
}

/// Whether the run holding `word` is flagged clipped on a page drawing
/// `run` inside the clip `clip` (`x y w h`), and whether the text keeps it.
fn judged(clip: &str, run: &str, word: &str) -> (bool, bool) {
    let pdf = page(&format!("q {clip} re W n BT /F1 10 Tf {run} ET Q"), &[]);
    let clipped = flag_of(&flags(pdf.clone()), word);
    let text = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap();
    (clipped, text.contains(word))
}

#[test]
fn test_a_run_turned_half_or_three_quarters_round_is_judged_where_it_runs() {
    // Half round: the run reads leftwards from inside the clip's right edge.
    let half = "-1 0 0 -1 290 400 Tm (Halfturnedrunreadingleftwards) Tj";
    assert_eq!(judged("0 0 300 792", half, "Halfturned"), (false, true));
    // Three quarters round: it runs down the page from inside the clip's top.
    let three = "0 -1 1 0 560 390 Tm (Threequartersturnedrunningdown) Tj";
    assert_eq!(judged("0 0 612 400", three, "Threequarters"), (false, true));
    // Past the edge either way, it is hidden.
    let past = "-1 0 0 -1 500 400 Tm (Halfturnedpastit) Tj";
    assert_eq!(judged("0 0 300 792", past, "Halfturnedpast"), (true, false));
}

#[test]
fn test_a_skewed_or_mirrored_run_is_judged_where_its_matrix_draws_it() {
    // Advancing up the page, its glyphs leaning by a skewed matrix.
    let skewed = "0 1 -1 0.5 600 100 Tm (Askewedlinerunningupthepagejustinsideitsedge) Tj";
    assert_eq!(judged("0 0 612 792", skewed, "Askewedline"), (false, true));
    // Advancing up the page with its glyphs mirrored across the run.
    let mirrored = "0 1 1 0 590 100 Tm (Amirroredlinerunningupthepagejustinsideitsedge) Tj";
    assert_eq!(judged("0 0 612 792", mirrored, "Amirroredline"), (false, true));
    // Skewed past the clip, it is hidden.
    let past = "0 1 -1 0.5 400 100 Tm (Skewedbeyondtheclip) Tj";
    assert_eq!(judged("0 0 300 792", past, "Skewedbeyond"), (true, false));
}

/// One `w` x `h` page drawing `content` with Helvetica as `/F1`.
fn page_sized(w: u32, h: u32, content: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] \
                 /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, FONT.to_vec()),
    ])
}

fn text_of(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_a_glyph_in_a_clip_cut_to_its_ink_is_kept_though_its_box_is_taller() {
    // A symbol drawn in a clip cut close round its ink, its box (the font
    // size) running above the clip: the glyph shows.
    let pdf = page(
        "q 286.35 503.55 7.41 9.09 re W n BT /F1 20 Tf 287 504 Td (m) Tj ET Q \
         BT /F1 12 Tf 300 503.6 Td (Wavelength) Tj ET",
        &[],
    );
    let text = text_of(pdf);
    assert!(text.contains('m'), "{text:?}");
}

#[test]
fn test_a_label_at_a_plot_frame_edge_is_kept_while_one_past_it_is_hidden() {
    // An axis tick whose box straddles the right edge of the plot's clip is
    // kept; a label wholly past the edge is hidden.
    let pdf = page(
        "q 80 375 168.24 147.83 re W n \
         BT /F1 8 Tf 243 380 Td (100) Tj ET \
         BT /F1 8 Tf 270 380 Td (Beyond) Tj ET Q",
        &[],
    );
    let text = text_of(pdf);
    assert!(text.contains("100") && !text.contains("Beyond"), "{text:?}");
}

#[test]
fn test_clips_drawn_as_closed_line_paths_under_a_scaling_matrix_in_a_long_stream() {
    // A drawing scaled down by `cm`, each panel clipped by a rectangle
    // built from `m` and `l`, the stream past the length at which it is
    // read region by region: text inside a panel shows, text outside every
    // panel is hidden.
    let mut content = String::from(
        ".12 0 0 .12 2 2 cm q 225 75 m 9223 75 l 9223 6373 l 225 6373 l 225 75 l W n ",
    );
    while content.len() < 300_000 {
        content.push_str("2324 4859 m 7124 4859 l S ");
    }
    content.push_str(
        "BT /F1 60 Tf 1000 3000 Td (Generalnotes) Tj ET Q \
         q 9225 75 m 9973 75 l 9973 6373 l 9225 6373 l 9225 75 l W n \
         BT /F1 50 Tf 9300 300 Td (Foundationplan) Tj ET Q \
         q 188 75 m 223 75 l 223 6373 l 188 6373 l 188 75 l W n \
         BT /F1 50 Tf 3000 300 Td (Outsidethestrip) Tj ET Q",
    );
    let text = text_of(page_sized(1224, 792, &content));
    assert!(text.contains("Generalnotes") && text.contains("Foundationplan"), "{text:?}");
    assert!(!text.contains("Outsidethestrip"), "{text:?}");
}

#[test]
fn test_a_word_whose_box_only_grazes_a_clip_is_hidden() {
    // A large word drawn under a small clip that its box only touches at one
    // corner, beside a word the clip shows.
    let pdf = page(
        "q 100 100 200 200 re W n \
         BT /F1 40 Tf 297 297 Td (Grazing) Tj ET \
         BT /F1 12 Tf 120 150 Td (Shownwithin) Tj ET Q",
        &[],
    );
    let text = text_of(pdf);
    assert!(text.contains("Shownwithin") && !text.contains("Grazing"), "{text:?}");
}

#[test]
fn test_white_space_outside_a_clip_is_never_flagged() {
    // A space set in the margin a clip cuts off lays down no ink to hide.
    let pdf = page(
        "q 72 0 468 792 re W n \
         BT /F1 12 Tf 53.6 600 Td ( ) Tj ET \
         BT /F1 12 Tf 80 600 Td (Firstblock) Tj ET Q",
        &[],
    );
    let spans = keep(pdf).extract_spans(0).unwrap();
    assert!(
        spans
            .iter()
            .filter(|s| s.text.trim().is_empty())
            .all(|s| !s.clipped),
        "{spans:?}"
    );
}

#[test]
fn test_two_blocks_with_clipped_white_space_between_them_stay_two_paragraphs() {
    // Two blocks set apart, a margin space between them that a clip cuts off.
    let pdf = page(
        "q 72 0 468 792 re W n \
         BT /F1 12 Tf 80 700 Td (Forfinalrulesandmapsplease visit the agency site.) Tj ET \
         BT /F1 24 Tf 53.6 660 Td ( ) Tj ET \
         BT /F1 12 Tf 80 620 Td (Northatlanticwhale coastal and offshore waters.) Tj ET Q",
        &[],
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.matches("<p").count() >= 2, "{html}");
    let first = html.find("Forfinalrules").unwrap();
    let second = html.find("Northatlanticwhale").unwrap();
    assert!(html[first..second].contains("</p>"), "{html}");
}

#[test]
fn test_a_list_whose_hidden_neighbour_is_clipped_stays_a_list() {
    // A bulleted list inside the clip, and an overflow run past the clip's
    // edge beside it: the list reads in Markdown and HTML as it reads with
    // no overflow at all.
    let list = "BT /F1 12 Tf 80 600 Td (\\267 Productoverview) Tj ET \
                BT /F1 12 Tf 80 585 Td (\\267 Managementteam) Tj ET \
                BT /F1 12 Tf 80 570 Td (\\267 Pressreleases) Tj ET";
    let with_overflow = page(
        &format!(
            "q 72 0 300 792 re W n {list} BT /F1 12 Tf 420 585 Td (Overflowpasttheedge) Tj ET Q"
        ),
        &[],
    );
    let without = page(&format!("q 72 0 300 792 re W n {list} Q"), &[]);
    let read = |pdf: Vec<u8>| {
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        (
            doc.to_markdown(0, &ConversionOptions::default()).unwrap(),
            doc.to_html(0, &ConversionOptions::default()).unwrap(),
        )
    };
    let (md, html) = read(with_overflow);
    assert!(!md.contains("Overflowpasttheedge") && !html.contains("Overflowpasttheedge"));
    assert_eq!((md, html), read(without));
}
