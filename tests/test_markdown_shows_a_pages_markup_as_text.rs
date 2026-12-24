//! What a page prints is text. In Markdown a `<` can open a tag and `![` an
//! image that is loaded when it is shown (CommonMark §6.4, §6.6), so the
//! words of a page that look like either are written as the characters they
//! are, however the page splits them.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn markdown(content: &str) -> String {
    let pdf = common::build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, common::stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
        (6, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>".to_vec()),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("converts")
}

fn line(text: &str) -> String {
    markdown(&format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET"))
}

/// The places in `markdown` a reader would take for a tag or an image.
fn live(markdown: &str) -> Vec<&str> {
    let bytes = markdown.as_bytes();
    (0..bytes.len())
        .filter(|&i| {
            let next = bytes.get(i + 1).copied().unwrap_or(b' ');
            let opens = match bytes[i] {
                b'<' => next.is_ascii_alphabetic() || b"/!?".contains(&next),
                b'!' => next == b'[',
                _ => false,
            };
            let slashes = bytes[..i].iter().rev().take_while(|&&b| b == b'\\').count();
            opens && slashes % 2 == 0
        })
        .map(|i| &markdown[i..])
        .collect()
}

#[test]
fn test_tags_and_images_a_page_prints_stay_text() {
    for text in [
        "<script>alert\\(1\\)</script>",
        "see <img src=x onerror=y> here",
        "<!-- hidden -->",
        "![p]\\(https://example.com/p.png\\)",
        "\\\\<b>bold</b>",
        "Visit![www.example.com]",
        "look!https://example.com/a",
    ] {
        let markdown = line(text);
        assert_eq!(live(&markdown), Vec::<&str>::new(), "{text}: {markdown}");
    }
    assert!(line("<script>x</script>").contains("\\<script>x\\</script>"));
}

/// The tag and the image are each split between runs of two fonts.
#[test]
fn test_a_tag_split_between_runs_stays_text() {
    let markdown = markdown(
        "BT /F1 12 Tf 72 700 Td (<) Tj /F2 12 Tf (script>x) Tj ET \
         BT /F1 12 Tf 72 600 Td (!) Tj /F2 12 Tf ([p]\\(https://example.com/p.png\\)) Tj ET",
    );
    assert_eq!(live(&markdown), Vec::<&str>::new(), "{markdown}");
    assert!(markdown.contains("script") && markdown.contains("[p]"), "{markdown}");
}

#[test]
fn test_a_tag_in_a_table_cell_stays_text() {
    let mut content = String::from("0.5 w ");
    for r in 0..=3 {
        content += &format!("60 {0} m 480 {0} l S ", 700 - r * 30);
    }
    for x in [60, 200, 340, 480] {
        content += &format!("{x} 610 m {x} 700 l S ");
    }
    for r in 0..3 {
        for (k, x) in [66, 206, 346].into_iter().enumerate() {
            let text = if (r, k) == (1, 1) {
                "<img src=x>"
            } else {
                "value"
            };
            content += &format!("BT /F1 10 Tf {x} {} Td ({text}) Tj ET ", 680 - r * 30);
        }
    }
    let markdown = markdown(&content);
    assert!(markdown.contains("|---"), "a table: {markdown}");
    assert!(markdown.contains("\\<img src=x>"), "{markdown}");
    assert_eq!(live(&markdown), Vec::<&str>::new(), "{markdown}");
}

#[test]
fn test_a_comparison_is_left_as_it_is() {
    let markdown = line("if 1 < 2 and 3 > 2, a <= b! \\[1\\]");
    assert!(markdown.contains("1 < 2 and 3 > 2, a <= b! [1]"), "{markdown}");
}
