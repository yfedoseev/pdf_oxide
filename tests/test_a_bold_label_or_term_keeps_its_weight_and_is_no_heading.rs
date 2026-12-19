//! Bold runs inside a line keep their place in it:
//! - a numbered bold label drawn at a huge size scaled down by its text
//!   matrix, followed by a full-width colon in a regular face drawn with
//!   fill-and-stroke rendering and a regular value, stays bold in HTML;
//! - a bold term set after leading spaces with its regular description on
//!   the same baseline is a row of a term list, not a heading, and neither
//!   is the line of description above it.

#[allow(dead_code)]
#[path = "common/run_page.rs"]
mod run_page;
#[path = "common/stream_page.rs"]
mod stream_page;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use stream_page::{page, Font};

/// `3.1 Boats` in a bold composite font at 200 pt under a 0.05 matrix, a
/// full-width colon in a regular composite font in render mode 2, then the
/// value `Oars` in the regular font.
const LABEL_STREAM: &str = "\
BT /B1 200 Tf 0.05 0 0 0.05 60 660 Tm <000300010004> Tj ET\n\
BT /B1 200 Tf 0.05 0 0 0.05 77 660 Tm <00100011001200140013> Tj ET\n\
BT /C1 200 Tf 2 Tr 0.05 0 0 0.05 102 660 Tm <0001> Tj ET\n\
BT /R1 200 Tf 0.05 0 0 0.05 114 660 Tm <0010001100120013> Tj ET\n";

const LABEL_FONTS: &[Font] = &[
    Font {
        name: "B1",
        face: "PlainSerif-Bold",
        cid: true,
        glyphs: &[
            (1, 250.0, "."),
            (3, 500.0, "3"),
            (4, 500.0, "1"),
            (16, 667.0, "B"),
            (17, 500.0, "o"),
            (18, 500.0, "a"),
            (19, 389.0, "s"),
            (20, 333.0, "t"),
        ],
        flags: 262176,
        italic: 0.0,
        ascent: 890.0,
        descent: -210.0,
        cap: 660.0,
        bbox: [-100.0, -250.0, 1000.0, 1000.0],
    },
    Font {
        name: "R1",
        face: "PlainSerif",
        cid: true,
        glyphs: &[
            (16, 722.0, "O"),
            (17, 333.0, "a"),
            (18, 444.0, "r"),
            (19, 389.0, "s"),
        ],
        flags: 32,
        italic: 0.0,
        ascent: 890.0,
        descent: -210.0,
        cap: 660.0,
        bbox: [-100.0, -250.0, 1000.0, 1000.0],
    },
    Font {
        name: "C1",
        face: "PlainWide",
        cid: true,
        glyphs: &[(1, 1000.0, "：")],
        flags: 32,
        italic: 0.0,
        ascent: 860.0,
        descent: -140.0,
        cap: 680.0,
        bbox: [0.0, -140.0, 1000.0, 860.0],
    },
];

#[test]
fn test_a_scaled_bold_label_before_a_full_width_colon_stays_bold_in_html() {
    let pdf = page(LABEL_STREAM, LABEL_FONTS, [0.0, 0.0, 595.0, 842.0]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(html.contains("<strong>3.1 Boats</strong>"), "the label is bold:\n{html}");
    assert!(html.contains("Oars"), "the value is read:\n{html}");
}

/// Two 12 pt lines of a term list: the end of a description in the regular
/// face, then a bold term after leading spaces with its regular description
/// on the same baseline; smaller figures far below.
const TERM_LIST: &str = "\
R0\t12\t100\t180\t670\tused for rowing on calm water, light and long.
B0\t12\t100\t71\t654\t         Oar
R0\t12\t100\t136\t654\t   a wooden pole with a flat blade at one end
R0\t10\t100\t340\t397\t2,410
R0\t10\t100\t420\t397\t1,950
R0\t10\t100\t490\t397\t3,005
";

#[test]
fn test_a_bold_term_with_its_description_on_its_baseline_is_no_heading() {
    let md = run_page::read(TERM_LIST, "md");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("wooden pole")),
        "the description is not a heading:\n{md}"
    );
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("calm water")),
        "the line above is not a heading:\n{md}"
    );
    assert!(!md.contains("# Oar"), "the term is not a heading:\n{md}");
}

#[test]
fn test_the_figures_under_a_term_list_are_read() {
    let md = run_page::read(TERM_LIST, "md");
    assert!(md.contains("2,410") && md.contains("3,005"), "the figures are read:\n{md}");
}
