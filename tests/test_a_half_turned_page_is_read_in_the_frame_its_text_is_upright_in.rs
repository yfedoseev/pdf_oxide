//! `/Rotate 180` turns a page for viewing; it does not change the page's text.
//!
//! ISO 32000-1:2008 §7.7.3.3, Table 30: `/Rotate` is the rotation applied when
//! the page is displayed. Two kinds of page carry 180:
//!
//! * Text upright in page space, which the entry then shows upside down. It
//!   reads and groups as drawn, as at 0, 90 and 270, and every method reports
//!   it in page space. Turning its words and lines alone left a word's box away
//!   from its own characters and listed the lines from last to first.
//! * Text upside down in page space, which the entry shows upright: its glyphs
//!   advance against +x, by a negative font size or a turned matrix (§9.4.4).
//!   It reads in the displayed frame. A negative size leaves the matrix's own
//!   rotation at zero, so the matrix alone cannot tell the two kinds apart; the
//!   direction of advance can.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const UPRIGHT: &str = "BT /F1 18 Tf 1 0 0 1 72 720 Tm (Quarterly Notes) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 72 680 Tm (First entry 1,000.00) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 72 660 Tm (Second entry 2,000.00) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 72 640 Tm (Third entry 3,000.00) Tj ET\n";

const LINES: [&str; 4] = [
    "Quarterly Notes",
    "First entry 1,000.00",
    "Second entry 2,000.00",
    "Third entry 3,000.00",
];

/// [`LINES`] upside down in page space, starting at the right of the page and
/// from its foot, as a producer draws a page it will turn: by the sign of the
/// font size, or by a turned text matrix.
fn upside_down(negative_size: bool) -> String {
    let mut content = String::new();
    for (i, line) in LINES.iter().enumerate() {
        let y = 72 + 20 * i;
        if negative_size {
            content += &format!("BT /F1 -10 Tf 1 0 0 1 540 {y} Tm ({line}) Tj ET\n");
        } else {
            content += &format!("BT /F1 10 Tf -1 0 0 -1 540 {y} Tm ({line}) Tj ET\n");
        }
    }
    content
}

/// One page per `/Rotate` value, all drawing `content`; `annots` are written on
/// each page's `/Annots`.
fn pages(content: &str, rotations: &[u32], annots: &str) -> Vec<u8> {
    let kids: String = (0..rotations.len())
        .map(|i| format!("{} 0 R ", 10 + i))
        .collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{kids}] /Count {} >>", rotations.len()).into_bytes(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    for (i, rotate) in rotations.iter().enumerate() {
        objects.push((
            10 + i as u32,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {rotate} \
                 /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> {annots} >>"
            )
            .into_bytes(),
        ));
    }
    build_pdf_from_objects(&objects)
}

fn rounded(r: &pdf_oxide::geometry::Rect) -> (i32, i32, i32, i32) {
    let two = |v: f32| (v * 100.0).round() as i32;
    (two(r.x), two(r.y), two(r.width), two(r.height))
}

#[test]
fn test_upright_text_reads_alike_at_every_page_rotation() {
    let doc = PdfDocument::from_bytes(pages(UPRIGHT, &[0, 90, 180, 270], "")).expect("open");
    let options = ConversionOptions::default();
    for page in 1..4 {
        assert_eq!(
            doc.extract_text(page).unwrap(),
            doc.extract_text(0).unwrap(),
            "text, page {page}"
        );
    }
    // Documents of one page each: a page's repeating another changes how a
    // converter reads it.
    let zero = PdfDocument::from_bytes(pages(UPRIGHT, &[0], "")).expect("open");
    let half = PdfDocument::from_bytes(pages(UPRIGHT, &[180], "")).expect("open");
    assert_eq!(half.to_markdown(0, &options).unwrap(), zero.to_markdown(0, &options).unwrap());
    assert_eq!(half.to_html(0, &options).unwrap(), zero.to_html(0, &options).unwrap());
}

#[test]
fn test_upright_text_lists_its_lines_first_to_last_on_a_half_turned_page() {
    let doc = PdfDocument::from_bytes(pages(UPRIGHT, &[180], "")).expect("open");
    let text = doc.extract_text(0).unwrap();
    let at: Vec<usize> = LINES
        .iter()
        .map(|l| text.find(l).unwrap_or_else(|| panic!("{l:?} in {text:?}")))
        .collect();
    assert!(at.windows(2).all(|w| w[0] < w[1]), "{text:?}");
}

#[test]
fn test_every_box_of_upright_text_is_in_page_space_at_every_page_rotation() {
    let doc = PdfDocument::from_bytes(pages(UPRIGHT, &[0, 90, 180, 270], "")).expect("open");
    let boxes = |page: usize| {
        let words: Vec<_> = doc
            .extract_words(page)
            .unwrap()
            .iter()
            .map(|w| (w.text.clone(), rounded(&w.bbox)))
            .collect();
        let lines: Vec<_> = doc
            .extract_text_lines(page)
            .unwrap()
            .iter()
            .map(|l| (l.text.clone(), rounded(&l.bbox)))
            .collect();
        let spans: Vec<_> = doc
            .extract_spans(page)
            .unwrap()
            .iter()
            .map(|s| (s.text.clone(), rounded(&s.bbox)))
            .collect();
        let chars: Vec<_> = doc
            .extract_chars(page)
            .unwrap()
            .iter()
            .map(|c| (c.char, rounded(&c.bbox)))
            .collect();
        (words, lines, spans, chars)
    };
    for page in 1..4 {
        assert_eq!(boxes(page), boxes(0), "page {page}");
    }
}

#[test]
fn test_a_words_box_holds_its_own_characters_on_a_half_turned_page() {
    let doc = PdfDocument::from_bytes(pages(UPRIGHT, &[180], "")).expect("open");
    let word = doc
        .extract_words(0)
        .unwrap()
        .into_iter()
        .find(|w| w.text == "First")
        .expect("the word");
    let chars = doc.extract_chars(0).unwrap();
    let first = chars
        .iter()
        .find(|c| c.char == 'F' && (c.bbox.y - word.bbox.y).abs() < 1.0)
        .unwrap_or_else(|| panic!("no F on the word's line, word at {:?}", word.bbox));
    assert!((first.bbox.x - word.bbox.x).abs() < 0.5, "{:?} {:?}", first.bbox, word.bbox);
}

#[test]
fn test_search_finds_upright_text_in_page_space_on_a_half_turned_page() {
    let doc = PdfDocument::from_bytes(pages(UPRIGHT, &[0, 180], "")).expect("open");
    let opts = pdf_oxide::search::SearchOptions::default();
    let found = pdf_oxide::search::TextSearcher::search(&doc, "Second", &opts).expect("search");
    assert_eq!(found.len(), 2);
    assert_eq!(rounded(&found[1].bbox), rounded(&found[0].bbox));
}

#[test]
fn test_text_upside_down_in_page_space_reads_upright_on_a_half_turned_page() {
    // Both spellings: the sign of the size says nothing to the matrix's angle.
    for negative_size in [true, false] {
        let doc =
            PdfDocument::from_bytes(pages(&upside_down(negative_size), &[180], "")).expect("open");
        let options = ConversionOptions::default();
        for (surface, read) in [
            ("text", doc.extract_text(0).unwrap()),
            ("markdown", doc.to_markdown(0, &options).unwrap()),
            ("html", doc.to_html(0, &options).unwrap()),
        ] {
            let at: Vec<usize> = LINES
                .iter()
                .map(|l| {
                    read.find(l)
                        .unwrap_or_else(|| panic!("{surface}: {l:?} in {read:?}"))
                })
                .collect();
            assert!(
                at.windows(2).all(|w| w[0] < w[1]),
                "{surface}, negative size {negative_size}: {read:?}"
            );
        }
    }
}

#[test]
fn test_a_sideways_label_on_a_half_turned_page_reads_as_on_the_page_drawn() {
    let label = "BT /F1 8 Tf 0 1 -1 0 40 300 Tm (Axis label) Tj ET\n";
    let content = format!("{UPRIGHT}{label}");
    let doc = PdfDocument::from_bytes(pages(&content, &[0, 180], "")).expect("open");
    assert_eq!(doc.extract_text(1).unwrap(), doc.extract_text(0).unwrap());
    let (at_zero, at_half) = (doc.extract_spans(0).unwrap(), doc.extract_spans(1).unwrap());
    let label_box = |spans: &[pdf_oxide::layout::TextSpan]| {
        rounded(
            &spans
                .iter()
                .find(|s| s.text.contains("Axis"))
                .expect("label")
                .bbox,
        )
    };
    assert_eq!(label_box(&at_half), label_box(&at_zero));
}

#[test]
fn test_an_annotation_follows_the_frame_of_the_pages_text() {
    let annots = "/Annots [ << /Type /Annot /Subtype /FreeText /Rect [100 300 300 330] \
                  /Contents (Margin remark) /DA (/F1 10 Tf 0 g) >> ]";
    // In page space with text upright in it, so at the same place at 0 and 180.
    let doc = PdfDocument::from_bytes(pages(UPRIGHT, &[0, 180], annots)).expect("open");
    let remark = |page: usize| {
        let spans = doc.extract_spans(page).unwrap();
        rounded(
            &spans
                .iter()
                .find(|s| s.text.contains("Margin"))
                .expect("remark")
                .bbox,
        )
    };
    assert_eq!(remark(1), remark(0));
    // In the displayed frame with text upside down in page space.
    let doc = PdfDocument::from_bytes(pages(&upside_down(true), &[180], annots)).expect("open");
    let spans = doc.extract_spans(0).unwrap();
    let b = spans
        .iter()
        .find(|s| s.text.contains("Margin"))
        .expect("remark")
        .bbox;
    assert!((b.y - (792.0 - 330.0)).abs() < 20.0, "{b:?}");
}

/// The direction of a run is its glyphs' own displacement. A `TJ` adjustment that
/// sets each glyph back past its own advance moves the text point, not the glyph:
/// these runs stand upright in page space, drawn from the right.
#[test]
fn test_text_set_right_to_left_by_tj_adjustments_is_still_upright_in_page_space() {
    let content = "BT /F1 10 Tf 1 0 0 1 500 700 Tm [(a) 1200 (b) 1200 (c) 1200 (d)] TJ ET\n\
                   BT /F1 10 Tf 1 0 0 1 500 680 Tm [(e) 1200 (f) 1200 (g) 1200 (h)] TJ ET\n";
    let doc = PdfDocument::from_bytes(pages(content, &[0, 180], "")).expect("open");
    assert_eq!(doc.extract_text(1).unwrap(), doc.extract_text(0).unwrap());
    let box_of = |page: usize| rounded(&doc.extract_spans(page).unwrap()[0].bbox);
    assert_eq!(box_of(1), box_of(0));
}

/// On a page drawn upside down and turned upright, every method reports one frame:
/// a word's box holds its own characters.
#[test]
fn test_a_words_box_holds_its_own_characters_on_a_page_drawn_upside_down() {
    for negative_size in [true, false] {
        let doc =
            PdfDocument::from_bytes(pages(&upside_down(negative_size), &[180], "")).expect("open");
        let chars = doc.extract_chars(0).unwrap();
        let word = doc
            .extract_words(0)
            .unwrap()
            .into_iter()
            .find(|w| w.text == "First")
            .expect("the word");
        let within = |c: &pdf_oxide::layout::TextChar| {
            let (x, y) = (c.bbox.x + c.bbox.width / 2.0, c.bbox.y + c.bbox.height / 2.0);
            x >= word.bbox.x - 0.5
                && x <= word.bbox.x + word.bbox.width + 0.5
                && y >= word.bbox.y - 0.5
                && y <= word.bbox.y + word.bbox.height + 0.5
        };
        for letter in ['F', 'i', 'r', 's', 't'] {
            assert!(
                chars.iter().any(|c| c.char == letter && within(c)),
                "{letter:?} of a word at {:?}, negative size {negative_size}: {:?}",
                word.bbox,
                chars.iter().find(|c| c.char == letter).map(|c| c.bbox)
            );
        }
        let span = doc
            .extract_spans(0)
            .unwrap()
            .into_iter()
            .find(|s| s.text.contains("First"))
            .expect("the span");
        let first = chars.iter().find(|c| c.char == 'F').expect("the letter");
        assert!(
            first.origin_x >= span.bbox.x - 0.5
                && first.origin_x <= span.bbox.x + span.bbox.width + 0.5,
            "origin {} of a span at {:?}",
            first.origin_x,
            span.bbox
        );
    }
}

/// A page left in page space reads as at 0 where its order depends on the rules it
/// draws, and on the lines of a sideways table.
#[test]
fn test_rules_and_sideways_lines_read_alike_on_a_page_left_in_page_space() {
    let sideways = "BT /F1 8 Tf 0 1 -1 0 40 300 Tm (Axis one) Tj ET\n\
                    BT /F1 8 Tf 0 1 -1 0 40 360 Tm (more of it) Tj ET\n\
                    BT /F1 8 Tf 0 1 -1 0 60 300 Tm (Axis two) Tj ET\n";
    let rule = "0.5 w 72 650 m 300 650 l S\n";
    let content = format!("{UPRIGHT}{sideways}{rule}");
    let options = ConversionOptions::default();
    let zero = PdfDocument::from_bytes(pages(&content, &[0], "")).expect("open");
    let half = PdfDocument::from_bytes(pages(&content, &[180], "")).expect("open");
    assert_eq!(half.extract_text(0).unwrap(), zero.extract_text(0).unwrap());
    assert_eq!(half.to_markdown(0, &options).unwrap(), zero.to_markdown(0, &options).unwrap());
    let words = |d: &PdfDocument| -> Vec<_> {
        d.extract_words(0)
            .unwrap()
            .iter()
            .map(|w| (w.text.clone(), rounded(&w.bbox)))
            .collect()
    };
    assert_eq!(words(&half), words(&zero));
}

/// A negative horizontal scaling mirrors a run in x; it turns nothing, and the page's
/// `/Rotate 180` does not stand it upright. The page reads as it does unturned.
#[test]
fn test_a_page_of_mirrored_text_is_not_read_as_drawn_upside_down() {
    let mirrored: String = LINES
        .iter()
        .enumerate()
        .map(|(i, line)| {
            format!("BT -100 Tz /F1 10 Tf 1 0 0 1 540 {} Tm ({line}) Tj ET\n", 720 - 20 * i)
        })
        .collect();
    let doc = PdfDocument::from_bytes(pages(&mirrored, &[0, 180], "")).expect("open");
    assert_eq!(doc.extract_text(1).unwrap(), doc.extract_text(0).unwrap());
    let spans = doc.extract_spans(1).unwrap();
    assert!(spans.iter().all(|s| s.page_rotation_applied == 0), "{spans:?}");
}

/// On a page drawn upside down and turned upright, a character says what its span
/// says: upright, in a positive size.
#[test]
fn test_characters_and_spans_agree_on_a_page_drawn_upside_down() {
    for negative_size in [true, false] {
        let doc =
            PdfDocument::from_bytes(pages(&upside_down(negative_size), &[180], "")).expect("open");
        let span = doc
            .extract_spans(0)
            .unwrap()
            .into_iter()
            .find(|s| s.text.contains("First"))
            .expect("the span");
        let first = doc
            .extract_chars(0)
            .unwrap()
            .into_iter()
            .find(|c| c.char == 'F')
            .expect("the letter");
        assert_eq!(first.rotation_degrees, span.rotation_degrees, "size {negative_size}");
        assert_eq!(first.font_size, span.font_size, "size {negative_size}");
        assert!(first.font_size > 0.0 && first.advance_width > 0.0, "{first:?}");
    }
}
