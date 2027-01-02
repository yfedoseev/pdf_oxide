//! What a page's forms add to its text is bounded as a whole: each draw of a
//! form in another place is text of its own (ISO 32000-1:2008 §8.10.1), and a
//! few bytes of page content draw one hundreds of times.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::content::parser::set_max_ops_per_stream;
use pdf_oxide::PdfDocument;

/// A page drawing form 5 `draws` times, each at another place. The form shows
/// `lines` lines, after drawing itself moved when it `draws_itself`.
fn page_of_forms(draws: usize, lines: usize, draws_itself: bool) -> PdfDocument {
    let page: String = (0..draws)
        .map(|at| format!("q 1 0 0 1 {} 0 cm /Form Do Q\n", 40 * at))
        .collect();
    let itself = if draws_itself {
        "q 1 0 0 1 40 0 cm /Form Do Q "
    } else {
        ""
    };
    let form = format!("{itself}BT /F1 10 Tf 10 TL 0 700 Td {} ET", "(a)' ".repeat(lines));
    PdfDocument::from_bytes(build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 -2000 4000 2000] /Contents 4 0 R \
              /Resources << /XObject << /Form 5 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", page.as_bytes())),
        (
            5,
            0,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 -2000 4000 2000] \
                 /Resources << /Font << /F1 6 0 R >> /XObject << /Form 5 0 R >> >>",
                form.as_bytes(),
            ),
        ),
        (6, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ]))
    .expect("the document opens")
}

// One test: the limit is the process's. The others here stay under it.
#[test]
fn test_the_text_of_forms_ends_at_the_operator_limit() {
    let previous = set_max_ops_per_stream(Some(1_000));
    let limit = "text piece limit of 1000 reached; form XObjects past it were not read, so this \
                 page's text is incomplete";
    let nesting = "XObject nesting depth limit of 32 reached; form XObjects past it were not \
                   read, so this page's text is incomplete";

    let whole = page_of_forms(9, 100, false);
    assert_eq!(whole.extract_spans(0).expect("read").len(), 900);
    assert_eq!(said(&whole), Vec::<String>::new());

    for draws_itself in [false, true] {
        let cut = page_of_forms(60, 100, draws_itself);
        assert_eq!(cut.extract_spans(0).expect("read").len(), 1_000, "{draws_itself}");
        // One limit of a page is said: the first it came to.
        let first = if draws_itself { nesting } else { limit };
        assert_eq!(said(&cut), [first], "{draws_itself}");
        let chars = page_of_forms(60, 100, draws_itself);
        assert_eq!(chars.extract_chars(0).expect("read").len(), 1_000, "{draws_itself}");
    }

    // A form that the limit cuts is read whole where there is room for it, and
    // what it opened is closed.
    let lines = |count: usize| format!("BT /F1 3 Tf 4 TL 0 1900 Td {} ET", "(a)' ".repeat(count));
    let form = |content: String| {
        stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 -2000 4000 2000] \
             /Resources << /Font << /F1 9 0 R >> >>",
            content.as_bytes(),
        )
    };
    let page = |content: u32| {
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 -2000 4000 2000] /Contents {content} 0 R \
             /Resources << /Font << /F1 9 0 R >> /XObject << /A 7 0 R /B 8 0 R >> >> >>"
        )
        .into_bytes()
    };
    let doc = document(vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R 10 0 R 4 0 R] /Count 3 >>".to_vec(),
        page(5),
        page(6),
        stream_body(
            "",
            b"/A Do q 1 0 0 1 400 0 cm /B Do Q q 1 0 0 1 800 0 cm /B Do Q \
          BT /F1 10 Tf 0 1950 Td (end) Tj ET",
        ),
        stream_body("", b"q 1 0 0 1 800 0 cm /B Do Q"),
        form(lines(800)),
        form(format!(
            "/Artifact << /Type /Pagination /Subtype /Header >> BDC {} EMC",
            lines(150)
        )),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        page(5),
    ]);
    let cut = doc.extract_spans(0).expect("read");
    // The run that was open at the limit is closed with its sequence.
    assert_eq!(cut.len(), 1_000 + 1 + 1);
    let end: Vec<_> = cut.iter().filter(|span| span.text == "end").collect();
    assert_eq!(end.len(), 1);
    assert_eq!(end[0].artifact_type, None);
    assert_eq!(said(&doc), [limit, limit], "once for each of the two pages");
    assert_eq!(doc.extract_spans(1).expect("read").len(), cut.len());
    assert_eq!(doc.extract_spans(2).expect("read").len(), 150);
    set_max_ops_per_stream(previous);
}

fn document(objects: Vec<Vec<u8>>) -> PdfDocument {
    let numbered: Vec<_> = (1..).zip(objects).map(|(id, body)| (id, 0, body)).collect();
    PdfDocument::from_bytes(build_pdf_from_objects(&numbered)).expect("the document opens")
}

fn said(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .map(|warning| warning.message)
        .collect()
}

const TEXT_LIMIT: &str = "the page's form XObjects and replacement texts hold more than 268435456 \
                          bytes of text; those past them were not read, so this page's text is \
                          incomplete";

/// §14.9.4: a replacement text stands in a property list that any number of
/// sequences may name.
#[test]
fn test_replacement_texts_named_again_and_again_are_bounded() {
    const LENGTH: usize = 1 << 20;
    let text_of_page = |uses: usize| {
        let content = format!(
            "BT /F1 10 Tf 12 TL 20 3000 Td {}ET",
            "/Span /Long BDC (b) Tj EMC T*\n".repeat(uses)
        );
        let doc = document(vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 3100] /Contents 4 0 R \
              /Resources << /Font << /F1 6 0 R >> /Properties << /Long 5 0 R >> >> >>"
                .to_vec(),
            stream_body("", content.as_bytes()),
            format!("<< /ActualText ({}) >>", "a".repeat(LENGTH)).into_bytes(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ]);
        let lengths: Vec<usize> = doc
            .extract_spans(0)
            .expect("read")
            .iter()
            .map(|span| span.text.len())
            .collect();
        (lengths, said(&doc))
    };
    assert_eq!(text_of_page(3), (vec![LENGTH; 3], vec![]));
    // Past the limit, what the sequence shows is read.
    let expected = [vec![LENGTH; 51], vec![1; 9]].concat();
    assert_eq!(text_of_page(60), (expected, vec![TEXT_LIMIT.to_string()]));
}

/// The bytes of a form's text are bounded, not only its pieces.
#[test]
fn test_a_form_of_long_text_drawn_again_and_again_is_bounded() {
    const LENGTH: usize = 1 << 20;
    let form = format!("BT /F1 10 Tf ({}) Tj ET", "a".repeat(LENGTH));
    let page: String = (0..60)
        .map(|at| format!("q 1 0 0 1 20 {} cm /Form Do Q\n", 20 + 20 * at))
        .collect();
    let doc = document(vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 3100] /Contents 4 0 R \
          /Resources << /XObject << /Form 5 0 R >> >> >>"
            .to_vec(),
        stream_body("", page.as_bytes()),
        stream_body(
            "/Type /XObject /Subtype /Form /BBox [0 0 9000000 3100] \
             /Resources << /Font << /F1 6 0 R >> >>",
            form.as_bytes(),
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ]);
    let spans = doc.extract_spans(0).expect("read");
    assert!((20..40).contains(&spans.len()), "{}", spans.len());
    assert!(spans.iter().all(|span| span.text.len() == LENGTH));
    assert_eq!(said(&doc), [TEXT_LIMIT]);
}
