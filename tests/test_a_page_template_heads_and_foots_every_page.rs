//! The headers and footers of a page template: where they stand, what their
//! placeholders become, and which pages have them.

use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{Artifact, ArtifactStyle, DocumentBuilder, PageSize, PageTemplate};
use pdf_oxide::PdfDocument;

const WIDTH: f32 = 400.0;
const HEIGHT: f32 = 300.0;

fn document(template: PageTemplate) -> PdfDocument {
    let mut builder = DocumentBuilder::new()
        .title("Manual")
        .author("Someone")
        .template(template);
    for _ in 0..2 {
        builder.page(PageSize::Custom(WIDTH, HEIGHT)).done();
    }
    PdfDocument::from_bytes(builder.build().unwrap()).unwrap()
}

/// The text runs of a page with their boxes.
fn runs(document: &PdfDocument, page: usize) -> Vec<(String, Rect)> {
    let spans = document.extract_spans(page).unwrap();
    spans
        .into_iter()
        .map(|span| (span.text, span.bbox))
        .collect()
}

fn run_of(document: &PdfDocument, page: usize, text: &str) -> Rect {
    let runs = runs(document, page);
    let found = runs.iter().find(|(run, _)| run == text);
    found.unwrap_or_else(|| panic!("no {text:?} in {runs:?}")).1
}

fn assert_near(value: f32, expected: f32) {
    assert!((value - expected).abs() < 1.0, "{value} is not {expected}");
}

#[test]
fn test_each_part_stands_at_its_margin_or_in_the_middle() {
    let header = Artifact::left("left")
        .with_center("middle")
        .with_right("right");
    let footer = Artifact::center("foot").with_offset(20.0);
    let template = PageTemplate::new()
        .header(header.with_offset(30.0))
        .footer(footer)
        .margins(40.0, 60.0);
    let document = document(template);

    let left = run_of(&document, 1, "left");
    assert_near(left.x, 40.0);
    let middle = run_of(&document, 1, "middle");
    assert_near(middle.x + middle.width / 2.0, WIDTH / 2.0);
    let right = run_of(&document, 1, "right");
    assert_near(right.x + right.width, WIDTH - 60.0);
    // The offsets are from the top and from the bottom of the page.
    let foot = run_of(&document, 1, "foot");
    assert_near(left.y - foot.y, HEIGHT - 30.0 - 20.0);
}

#[test]
fn test_the_placeholders_name_the_page_and_the_document() {
    let template = PageTemplate::new()
        .header(Artifact::left("{title} by {author}"))
        .footer(Artifact::left("{page} of {pages}"));
    let document = document(template);
    for (page, number) in [(0, "1 of 2"), (1, "2 of 2")] {
        run_of(&document, page, "Manual by Someone");
        run_of(&document, page, number);
    }
}

#[test]
fn test_the_first_page_can_have_its_own_header_or_none() {
    let words = |template| {
        let document = document(template);
        [0, 1].map(|page| {
            runs(&document, page)
                .into_iter()
                .map(|(text, _)| text)
                .collect()
        })
    };
    let every_page = || PageTemplate::new().header(Artifact::left("every"));

    let own: [Vec<String>; 2] = words(every_page().first_page_header(Artifact::left("first")));
    assert_eq!(own, [vec!["first"], vec!["every"]]);
    let none: [Vec<String>; 2] = words(every_page().skip_first_page());
    assert_eq!(none, [vec![], vec!["every"]]);
}

#[test]
fn test_a_separator_line_parts_the_header_and_the_footer_from_the_page() {
    let style = ArtifactStyle::new()
        .color(1.0, 0.0, 0.0)
        .with_separator(2.0);
    let template = PageTemplate::new()
        .header(
            Artifact::left("head")
                .with_style(style.clone())
                .with_offset(30.0),
        )
        .footer(Artifact::left("foot").with_style(style))
        .margins(40.0, 60.0);
    let document = document(template);

    let paths = document.extract_paths(0).unwrap();
    assert_eq!(paths.len(), 2, "{paths:?}");
    for path in &paths {
        assert_near(path.bbox.x, 40.0);
        assert_near(path.bbox.x + path.bbox.width, WIDTH - 60.0);
        assert_eq!(path.stroke_width, 2.0);
        assert_eq!(path.stroke_color.map(|c| (c.r, c.g, c.b)), Some((1.0, 0.0, 0.0)));
    }
    let foot = run_of(&document, 0, "foot");
    // The header's text stands on a line 30 from the top.
    assert_near(paths[0].bbox.y, HEIGHT - 30.0 - 4.0);
    assert!(paths[1].bbox.y > foot.y + foot.height, "over the footer");
}
