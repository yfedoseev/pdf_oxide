//! A small-print page's section title stays a heading when the page's folio
//! is set in a regular weight at the title's size.
//!
//! Page: a running head in 9 pt bold (the office's name at the left edge of
//! the text block, the section held at the right), a section title in 10 pt
//! bold wrapped over two centred lines, twenty lines of 8 pt body text, and
//! the page number in 10 pt regular at the foot. The document's body is 8 pt, so the
//! page is measured against it where every line that stands out is bold.
//! The folio is a run of figures: it holds no line of text, and its weight
//! says nothing of how the page sets its heads.
//!
//! Expected: the two title lines are one heading; the body is not, and the
//! running head is not: a line in two pieces at the two edges of the text
//! block heads every page.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page(folio: Option<&str>) -> Vec<u8> {
    page_with(folio, true)
}

/// The page, with its section title or, as most of such a volume's pages
/// are, with none.
fn page_with(folio: Option<&str>, title: bool) -> Vec<u8> {
    page_drawing(folio, title, String::new())
}

/// The page, drawing `part_title` (content-stream operators) under its
/// running head.
fn page_drawing(folio: Option<&str>, title: bool, part_title: String) -> Vec<u8> {
    let mut c = String::new();
    c += "BT /F2 9 Tf 72 760 Td (Rules of the Hearing Office) Tj ET\n";
    c += "BT /F2 9 Tf 500 760 Td (\\247 2.10) Tj ET\n";
    if title {
        c += "BT /F2 10 Tf 228 730 Td (Part C\\227Notice of Hearing) Tj ET\n";
        c += "BT /F2 10 Tf 262 719.6 Td (Schedules) Tj ET\n";
    }
    c += &part_title;
    for i in 0..20 {
        c += &format!(
            "BT /F1 8 Tf 72 {} Td (Body line {i} of the small print rules text runs on to the edge.) Tj ET\n",
            696 - i * 11
        );
    }
    if let Some(f) = folio {
        c += &format!("BT /F1 10 Tf 300 60 Td ({f}) Tj ET\n");
    }
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 8];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, c.as_bytes());
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold /Encoding /WinAnsiEncoding >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

fn markdown(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    doc.to_markdown(0, &ConversionOptions::default()).unwrap()
}

fn title_is_a_heading(md: &str) -> bool {
    md.lines()
        .any(|l| l.starts_with('#') && l.contains("Notice of Hearing") && l.contains("Schedules"))
}

#[test]
fn test_a_wrapped_bold_title_stays_a_heading_beside_a_regular_folio() {
    let md = markdown(page(Some("22")));
    assert!(title_is_a_heading(&md), "{md}");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Body line")),
        "{md}"
    );
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Hearing Office")),
        "{md}"
    );
}

#[test]
fn test_a_wrapped_bold_title_is_a_heading_on_a_page_with_no_folio() {
    let md = markdown(page(None));
    assert!(title_is_a_heading(&md), "{md}");
}

#[test]
fn test_a_running_head_in_two_pieces_is_no_heading_on_a_page_with_no_title() {
    let md = markdown(page_with(Some("23"), false));
    assert!(md.contains("Hearing Office"), "{md}");
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
}

/// A part title wrapped over three centred lines, its middle line ending in
/// a divided word, is one title: no line of it is a heading of its own.
#[test]
fn test_a_part_title_wrapped_through_a_divided_word_leaves_no_heading_fragment() {
    // Courier-Bold advances 6 pt a glyph at 10 pt: each line centred on the
    // page's middle, one 10 pt line pitch under the last.
    let lines = [
        "PART 4\\227RULES FOR THE HEARING OF",
        "CLAIMS IN THE NORTHERN DIS-",
        "TRICT OFFICES",
    ];
    let part: String = lines
        .iter()
        .enumerate()
        .map(|(k, line)| {
            let glyphs = line.replace("\\227", "-").len() as f32;
            let x = 306.0 - 3.0 * glyphs;
            format!("BT /F3 10 Tf {x} {} Td ({line}) Tj ET\n", 740 - 10 * k)
        })
        .collect();
    let md = markdown(page_drawing(Some("24"), false, part));
    for fragment in ["PART 4", "CLAIMS", "TRICT"] {
        assert!(
            !md.lines()
                .any(|l| l.starts_with('#') && l.contains(fragment)),
            "a line of the part title is no heading of its own: {md}"
        );
    }
    assert!(md.contains("PART 4") && md.contains("OFFICES"), "{md}");
}

/// The HTML surface measures the page the same way: the wrapped title is a
/// heading element, the running head is not.
#[test]
fn test_the_html_surface_heads_the_wrapped_title_and_not_the_running_head() {
    let doc = PdfDocument::from_bytes(page(Some("22"))).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    let heading = |needle: &str| {
        html.split("<h").skip(1).any(|h| {
            h.starts_with(|c: char| c.is_ascii_digit())
                && h.split("</h")
                    .next()
                    .is_some_and(|inner| inner.contains(needle))
        })
    };
    assert!(heading("Notice of Hearing"), "{html}");
    assert!(!heading("Hearing Office"), "{html}");
}
