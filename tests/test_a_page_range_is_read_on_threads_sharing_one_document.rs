//! A batch of pages read on threads that share one document gives, page for
//! page, what a loop of the one-page calls gives: text, Markdown, HTML and,
//! with rendering, the rendered pages.

mod common;

use common::text_pages::{line, text_pdf, Line};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A document of `pages` pages, each with a running head, a body and a page
/// number, so that the document-wide pass has heads and feet to find.
fn pages_pdf(pages: usize) -> Vec<u8> {
    let pages: Vec<Vec<Line>> = (0..pages)
        .map(|page| {
            vec![
                line(72.0, 760.0, 9.0, "Running head of the volume"),
                line(72.0, 600.0, 11.0, &format!("Body text of page {page} with several words")),
                line(72.0, 580.0, 11.0, "and a second line of the same paragraph."),
                line(300.0, 40.0, 9.0, &format!("{}", page + 1)),
            ]
        })
        .collect();
    text_pdf(&pages, &[])
}

#[test]
fn test_a_page_range_on_threads_reads_each_page_as_the_one_page_calls_do() {
    let bytes = pages_pdf(12);
    let options = ConversionOptions::default();
    let serial = PdfDocument::from_bytes(bytes.clone()).expect("open");
    let range = 3..9;
    let text: Vec<String> = range
        .clone()
        .map(|p| serial.extract_text(p).expect("text"))
        .collect();
    let md: Vec<String> = range
        .clone()
        .map(|p| serial.to_markdown(p, &options).expect("markdown"))
        .collect();
    let html: Vec<String> = range
        .clone()
        .map(|p| serial.to_html(p, &options).expect("html"))
        .collect();
    for threads in [1, 4] {
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        assert_eq!(
            doc.extract_text_pages(range.clone(), threads)
                .expect("text"),
            text
        );
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        assert_eq!(
            doc.to_markdown_pages(range.clone(), &options, threads)
                .expect("md"),
            md
        );
        let doc = PdfDocument::from_bytes(bytes.clone()).expect("open");
        assert_eq!(
            doc.to_html_pages(range.clone(), &options, threads)
                .expect("html"),
            html
        );
    }
    assert!(text[0].contains("Body text of page 3"), "{:?}", text[0]);
}

#[test]
fn test_a_page_range_past_the_last_page_is_an_error() {
    let doc = PdfDocument::from_bytes(pages_pdf(3)).expect("open");
    assert!(doc.extract_text_pages(1..4, 2).is_err());
    assert!(doc.extract_text_pages(1..3, 2).expect("in range").len() == 2);
    assert!(doc.extract_text_pages(2..2, 2).expect("empty").is_empty());
}

/// A range whose start lies past its end names no pages in order: it is an
/// error, as slicing with it is, not an empty batch.
#[test]
fn test_a_reversed_page_range_is_an_error() {
    let doc = PdfDocument::from_bytes(pages_pdf(6)).expect("open");
    #[expect(clippy::reversed_empty_ranges, reason = "the range under test")]
    let reversed = 4..2;
    assert!(doc.extract_text_pages(reversed.clone(), 2).is_err());
    let options = ConversionOptions::default();
    assert!(doc
        .to_markdown_pages(reversed.clone(), &options, 2)
        .is_err());
    assert!(doc.to_html_pages(reversed, &options, 2).is_err());
}

/// A document of `pages` pages whose pages in `broken` draw their second
/// line with a font that is no font dictionary, each its own: strict mode
/// refuses those pages.
fn pdf_with_unreadable_fonts_on(pages: usize, broken: &[usize]) -> Vec<u8> {
    let mut bodies = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            (0..pages)
                .map(|p| format!("{} 0 R", 4 + 3 * p))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    for page in 0..pages {
        let (font, second) = if broken.contains(&page) {
            (format!("/F{page} {} 0 R", 6 + 3 * page), format!("/F{page} 12 Tf"))
        } else {
            (String::new(), String::new())
        };
        let content = format!(
            "BT /F1 12 Tf 20 150 Td (Text of page {page}) Tj {second} 0 -20 Td (More) Tj ET"
        );
        bodies.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {} 0 R \
             /Resources << /Font << /F1 3 0 R {font} >> >> >>",
            5 + 3 * page
        ));
        bodies.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()));
        bodies.push(format!("[ {page} 2 3 ]"));
    }
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

/// A page in the middle of a range that cannot be read ends the batch with
/// its error: the first in page order, whichever thread met an error first.
#[test]
fn test_a_page_range_returns_the_error_of_its_first_page_that_fails() {
    let bytes = pdf_with_unreadable_fonts_on(8, &[3, 5]);
    let strict = || {
        PdfDocument::from_bytes(bytes.clone())
            .expect("open")
            .with_parser_options(pdf_oxide::parser_config::ParserOptions::strict())
    };
    let serial = strict();
    assert!(serial.extract_text(2).is_ok());
    let first = serial
        .extract_text(3)
        .expect_err("page 3 is refused")
        .to_string();
    let later = serial
        .extract_text(5)
        .expect_err("page 5 is refused")
        .to_string();
    assert_ne!(first, later, "the two errors name their own fonts");
    for threads in [1, 4] {
        let err = strict()
            .extract_text_pages(1..8, threads)
            .expect_err("the batch fails");
        assert_eq!(err.to_string(), first, "{threads} threads");
    }
}

#[cfg(feature = "rendering")]
#[test]
fn test_a_page_range_renders_each_page_as_render_page_does() {
    use pdf_oxide::rendering::{render_page, render_pages, RenderOptions};
    let bytes = pages_pdf(6);
    let options = RenderOptions::with_dpi(36);
    let serial = PdfDocument::from_bytes(bytes.clone()).expect("open");
    let one_by_one: Vec<Vec<u8>> = (1..5)
        .map(|p| render_page(&serial, p, &options).expect("render").data)
        .collect();
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let batch: Vec<Vec<u8>> = render_pages(&doc, 1..5, &options, 3)
        .expect("render")
        .into_iter()
        .map(|image| image.data)
        .collect();
    assert_eq!(batch, one_by_one);
}
