//! A flattened form's check boxes are glyphs on the page. The tagged
//! structure says which are checked (`PrintField` attributes), and Markdown
//! and HTML read them as `[x]` and `[ ]`.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn form() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Subscribe) Tj EMC\n\
            /Span <</MCID 1>> BDC 1 0 0 1 200 740 Tm <95> Tj EMC\n\
            /P <</MCID 2>> BDC 1 0 0 1 72 700 Tm (Renew) Tj EMC\n\
            /Span <</MCID 3>> BDC 1 0 0 1 200 700 Tm <95> Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R 12 0 R] >>"
                    .into(),
            ),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                "<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 1 \
                 /A << /O /PrintField /Role /cb /checked /on /Desc (subscribe) >> >>"
                    .into(),
            ),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
            (
                12,
                "<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 3 \
                 /A << /O /PrintField /Role /cb /checked /off >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_markdown_says_which_boxes_are_checked() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("[x]"), "{md:?}");
    assert!(md.contains("[ ]"), "{md:?}");
    assert!(md.find("Subscribe").unwrap() < md.find("[x]").unwrap(), "{md:?}");
    assert!(md.find("Renew").unwrap() < md.find("[ ]").unwrap(), "{md:?}");
    assert!(!md.contains('\u{2022}'), "the glyphs are replaced: {md:?}");
}

#[test]
fn test_html_says_which_boxes_are_checked() {
    let doc = PdfDocument::from_bytes(form()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("[x]") && html.contains("[ ]"), "{html:?}");
}

#[test]
fn test_a_span_that_is_not_a_check_box_is_left_alone() {
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (plain 4) Tj EMC ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
        ],
        ..Doc::default()
    });
    let md = PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("plain 4") && !md.contains("[x]"), "{md:?}");
}

fn doc_with(content: &str, objects: Vec<(usize, String)>) -> PdfDocument {
    let pdf = build(&Doc {
        content,
        root: "/K [8 0 R]",
        objects,
        ..Doc::default()
    });
    PdfDocument::from_bytes(pdf).unwrap()
}

/// As [`doc_with`], the page's `/F1` a symbol font whose codes carry no
/// Unicode mapping: a digit or a letter is what its box glyph reads as.
fn doc_with_symbol_font(content: &str, mut objects: Vec<(usize, String)>) -> PdfDocument {
    objects.push((
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Wingdings-Regular \
         /Encoding /WinAnsiEncoding >>"
            .into(),
    ));
    doc_with(content, objects)
}

const CB_ON: &str = "/A << /O /PrintField /Role /cb /checked /on >>";

#[test]
fn test_a_caption_in_the_glyph_run_is_kept() {
    let doc = doc_with(
        "BT /F1 12 Tf /Span <</MCID 0>> BDC 1 0 0 1 72 740 Tm <95> Tj ( Subscribe me) Tj EMC ET\n",
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 {CB_ON} >>")),
        ],
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Subscribe me"), "caption lost: {md:?}");
}

#[test]
fn test_a_caption_paragraph_under_the_box_element_is_kept_with_one_mark() {
    let doc = doc_with(
        "BT /F1 12 Tf\n\
         /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Subscribe) Tj EMC\n\
         /Span <</MCID 1>> BDC 1 0 0 1 200 740 Tm <95> Tj EMC ET\n",
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (
                9,
                format!("<< /Type /StructElem /S /Form /P 8 0 R /K [10 0 R 11 0 R] {CB_ON} >>"),
            ),
            (10, "<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (11, "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
        ],
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("Subscribe"), "caption lost: {md:?}");
    assert_eq!(md.matches("[x]").count(), 1, "{md:?}");
}

#[test]
fn test_two_glyph_spans_of_one_box_make_a_single_mark() {
    let doc = doc_with(
        "BT /F1 12 Tf /Span <</MCID 0>> BDC 1 0 0 1 72 740 Tm <95> Tj \
         1 0 0 1 300 740 Tm <95> Tj EMC ET\n",
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 {CB_ON} >>")),
        ],
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_eq!(md.trim(), "[x]", "{md:?}");
}

#[test]
fn test_neutral_and_unchecked_marks_reach_markdown_unescaped() {
    let doc = doc_with(
        "BT /F1 12 Tf\n\
         /Span <</MCID 0>> BDC 1 0 0 1 72 740 Tm <95> Tj EMC\n\
         /Span <</MCID 1>> BDC 1 0 0 1 72 700 Tm <95> Tj EMC ET\n",
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (
                9,
                "<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 \
                 /A << /O /PrintField /Role /cb /checked /neutral >> >>"
                    .into(),
            ),
            (
                10,
                "<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 1 \
                 /A << /O /PrintField /Role /cb /checked /off >> >>"
                    .into(),
            ),
        ],
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("[-]") && md.contains("[ ]"), "{md:?}");
}

/// A box glyph, a space and a caption in one marked-content sequence, the
/// caption `gap` points right of the glyph.
fn box_and_caption(glyph: &str, gap: u32) -> PdfDocument {
    doc_with_symbol_font(
        &format!(
            "BT /F1 12 Tf /Span <</MCID 0>> BDC 1 0 0 1 72 740 Tm {glyph} Tj \
             1 0 0 1 {} 740 Tm ( ) Tj 1 0 0 1 {} 740 Tm (Yes) Tj EMC ET\n",
            72 + gap / 2,
            72 + gap
        ),
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 {CB_ON} >>")),
        ],
    )
}

#[test]
fn test_a_box_glyph_that_reads_as_a_digit_still_reads_as_a_mark() {
    let doc = doc_with_symbol_font(
        "BT /F1 12 Tf /Span <</MCID 0>> BDC 1 0 0 1 72 740 Tm (4) Tj EMC ET\n",
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 {CB_ON} >>")),
        ],
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_eq!(md.trim(), "[x]", "{md:?}");
}

#[test]
fn test_a_letter_box_glyph_before_a_caption_reads_as_a_mark_and_keeps_the_caption() {
    let md = box_and_caption("(4)", 200)
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("[x]") && md.contains("Yes"), "{md:?}");
    assert!(!md.contains('4'), "{md:?}");
}

#[test]
fn test_a_caption_that_starts_with_a_bullet_is_not_taken_for_a_box_glyph() {
    let doc = doc_with(
        "BT /F1 12 Tf /Span <</MCID 0>> BDC 1 0 0 1 72 740 Tm <95> Tj \
         1 0 0 1 200 740 Tm (Yes) Tj 1 0 0 1 330 740 Tm <95> Tj \
         1 0 0 1 450 740 Tm (No) Tj EMC ET\n",
        vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
            (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 {CB_ON} >>")),
        ],
    );
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_eq!(md.matches("[x]").count(), 1, "{md:?}");
    assert!(md.contains("Yes") && md.contains("No"), "{md:?}");
    assert!(md.contains('\u{2022}'), "the caption's own bullet stays: {md:?}");
}

/// A box drawn as a path, its sequence holding only a one-character caption in
/// an ordinary text font: the character is the caption, not the box.
#[test]
fn test_a_lone_one_character_caption_beside_a_drawn_box_is_kept() {
    for caption in ["A", "1", "Q"] {
        let doc = doc_with(
            &format!(
                "72 738 10 10 re S BT /F1 12 Tf /Span <</MCID 0>> BDC \
                 1 0 0 1 90 740 Tm ({caption}) Tj EMC ET\n"
            ),
            vec![
                (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R] >>".into()),
                (9, format!("<< /Type /StructElem /S /Form /P 8 0 R /Pg 3 0 R /K 0 {CB_ON} >>")),
            ],
        );
        let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
        assert!(md.contains(caption), "the caption {caption:?} was replaced: {md:?}");
        assert!(!md.contains("[x]"), "a text character was read as the box: {md:?}");
    }
}
