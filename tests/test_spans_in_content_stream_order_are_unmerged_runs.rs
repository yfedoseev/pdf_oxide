//! Spans asked for in content-stream order come back one per run, unmerged,
//! in the order the page draws them, counting into a form XObject where it
//! is invoked. The default order sorts the runs top to bottom and joins the
//! ones that sit side by side on a line.
//!
//! ISO 32000-1:2008 §9.4: text is shown in the order the text-showing
//! operators appear in the content stream, and §8.10.1: "When the Do operator
//! is applied to a form XObject, a conforming reader shall ... paint the form
//! XObject" at that point of the stream.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::document::ReadingOrder;
use pdf_oxide::ffi::*;
use pdf_oxide::PdfDocument;

/// A run on the right of the lower line, then (in a form XObject) a run on
/// the upper line, then the lower line's start drawn as two touching runs.
///
/// Helvetica 10 pt: `B` 667 + `o` 556 = 12.23 pt, so the second half of the
/// word starts where the first one ends.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 6 0 R >> >> >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 10 Tf 300 700 Td (tail) Tj ET \
          /Fm0 Do \
          BT /F1 10 Tf 72 700 Td (Bo) Tj ET \
          BT /F1 10 Tf 84.23 700 Td (dy) Tj ET",
    );
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    let form = b"BT /F1 10 Tf 72 720 Td (Title) Tj ET";
    off[6] = buf.len();
    buf.extend_from_slice(
        format!(
            "6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n",
            form.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(form);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);
    buf
}

fn texts(spans: &[pdf_oxide::layout::TextSpan]) -> Vec<String> {
    spans.iter().map(|s| s.text.clone()).collect()
}

#[test]
fn test_the_default_span_order_merges_and_sorts_the_runs() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let joined = texts(&spans).join("|");
    // The fixture exercises the merge: the touching runs are one span.
    assert!(joined.contains("Body"), "{joined}");
    assert!(joined.starts_with("Title"), "{joined}");
}

#[test]
fn test_content_stream_order_returns_each_run_unmerged_in_drawing_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let spans = doc
        .extract_spans_with_reading_order(0, ReadingOrder::ContentStream)
        .unwrap();
    assert_eq!(texts(&spans), ["tail", "Title", "Bo", "dy"]);
    let sequences: Vec<usize> = spans.iter().map(|s| s.sequence).collect();
    assert!(sequences.windows(2).all(|w| w[0] < w[1]), "{sequences:?}");
}

#[test]
fn test_the_c_abi_takes_a_reading_order_for_spans_and_chars() {
    let bytes = page();
    let mut err = -1;
    let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
    assert!(!doc.is_null(), "open: {err}");

    let list = pdf_page_get_elements_with_reading_order(
        doc,
        0,
        PDF_READING_ORDER_CONTENT_STREAM,
        &mut err,
    );
    assert!(!list.is_null(), "spans: {err}");
    let n = pdf_oxide_element_count(list);
    let mut got = Vec::new();
    let mut sequences = Vec::new();
    for i in 0..n {
        let mut code = -1;
        let p = pdf_oxide_element_get_text(list, i, &mut code);
        assert_eq!(code, 0);
        got.push(
            unsafe { std::ffi::CStr::from_ptr(p) }
                .to_str()
                .unwrap()
                .to_string(),
        );
        free_string(p);
        code = -1;
        sequences.push(pdf_oxide_element_get_sequence(list, i, &mut code));
        assert_eq!(code, 0);
    }
    assert_eq!(got, ["tail", "Title", "Bo", "dy"]);
    assert!(sequences.windows(2).all(|w| w[0] < w[1]), "{sequences:?}");
    let mut code = 0;
    assert_eq!(pdf_oxide_element_get_sequence(list, n, &mut code), -1);
    assert_ne!(code, 0);
    // The elements' JSON carries each span's sequence too.
    let mut code = -1;
    let p = pdf_oxide_elements_to_json(list, &mut code);
    assert_eq!(code, 0);
    let json: serde_json::Value =
        serde_json::from_str(unsafe { std::ffi::CStr::from_ptr(p) }.to_str().unwrap()).unwrap();
    free_string(p);
    let from_json: Vec<i64> = json
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["sequence"].as_i64().expect("each element has a sequence"))
        .collect();
    assert_eq!(from_json, sequences);
    pdf_oxide_elements_free(list);

    // Chars in drawing order come sorted by their sequence.
    let chars = pdf_document_extract_chars_with_reading_order(
        doc,
        0,
        PDF_READING_ORDER_CONTENT_STREAM,
        &mut err,
    );
    assert!(!chars.is_null(), "chars: {err}");
    let mut drawn = String::new();
    for i in 0..pdf_oxide_char_count(chars) {
        let mut code = -1;
        drawn.push(char::from_u32(pdf_oxide_char_get_char(chars, i, &mut code)).unwrap());
    }
    assert!(drawn.starts_with("tailTitleBo"), "{drawn}");
    pdf_oxide_char_list_free(chars);

    // An order the library does not know is refused, not defaulted.
    err = 0;
    let none = pdf_page_get_elements_with_reading_order(doc, 0, 99, &mut err);
    assert!(none.is_null());
    assert_ne!(err, 0);
    err = 0;
    let none = pdf_document_extract_chars_with_reading_order(doc, 0, 99, &mut err);
    assert!(none.is_null());
    assert_ne!(err, 0);
    // Characters have no column or structure order of their own.
    err = 0;
    let none = pdf_document_extract_chars_with_reading_order(
        doc,
        0,
        PDF_READING_ORDER_COLUMN_AWARE,
        &mut err,
    );
    assert!(none.is_null());
    assert_ne!(err, 0);

    pdf_document_free(doc);
}

#[test]
fn test_an_erased_run_stays_out_of_content_stream_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    // The run on the right of the lower line.
    doc.erase_region(0, pdf_oxide::geometry::Rect::new(290.0, 690.0, 100.0, 30.0))
        .unwrap();
    let spans = doc
        .extract_spans_with_reading_order(0, ReadingOrder::ContentStream)
        .unwrap();
    assert_eq!(texts(&spans), ["Title", "Bo", "dy"]);
    // As in every other order.
    let default = doc
        .extract_spans_with_reading_order(0, ReadingOrder::TopToBottom)
        .unwrap();
    assert!(!texts(&default).join("|").contains("tail"));
}

#[test]
fn test_content_stream_order_honours_the_excluded_layers_and_inks_call() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    doc.erase_region(0, pdf_oxide::geometry::Rect::new(290.0, 690.0, 100.0, 30.0))
        .unwrap();
    let mut layers = std::collections::HashSet::new();
    layers.insert("NoSuchLayer".to_string());
    let spans = doc
        .extract_spans_filtered_with_reading_order(
            0,
            ReadingOrder::ContentStream,
            layers,
            Default::default(),
        )
        .unwrap();
    assert_eq!(texts(&spans), ["Title", "Bo", "dy"]);
}

/// One line of text on a page displayed rotated by a quarter turn.
fn rotated_page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 90 /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 10 Tf 72 700 Td (Rotated line) Tj ET");
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

/// A paragraph opened by a drop cap: a large initial beside two lines of
/// body text.
fn drop_cap_page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 30 Tf 72 690 Td (L) Tj ET \
          BT /F1 10 Tf 92 710 Td (orem ipsum dolor sit amet) Tj ET \
          BT /F1 10 Tf 92 698 Td (consectetur adipiscing elit) Tj ET \
          BT /F1 10 Tf 72 680 Td (sed do eiusmod tempor) Tj ET",
    );
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

fn element_rects(list: *mut FfiElementList) -> Vec<(String, [f32; 4])> {
    (0..pdf_oxide_element_count(list))
        .map(|i| {
            let mut code = -1;
            let p = pdf_oxide_element_get_text(list, i, &mut code);
            let text = unsafe { std::ffi::CStr::from_ptr(p) }
                .to_str()
                .unwrap()
                .to_string();
            free_string(p);
            let (mut x, mut y, mut w, mut h) = (0f32, 0f32, 0f32, 0f32);
            pdf_oxide_element_get_rect(list, i, &mut x, &mut y, &mut w, &mut h, &mut code);
            (text, [x, y, w, h])
        })
        .collect()
}

#[test]
fn test_the_top_to_bottom_order_is_the_order_of_the_call_without_one() {
    for bytes in [page(), rotated_page(), drop_cap_page()] {
        let mut err = -1;
        let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
        let plain = pdf_page_get_elements(doc, 0, &mut err);
        let ordered = pdf_page_get_elements_with_reading_order(
            doc,
            0,
            PDF_READING_ORDER_TOP_TO_BOTTOM,
            &mut err,
        );
        assert_eq!(element_rects(ordered), element_rects(plain));
        pdf_oxide_elements_free(plain);
        pdf_oxide_elements_free(ordered);
        pdf_document_free(doc);
    }
}

/// The C call reads the fonts by their `/ToUnicode`, or without it.
#[test]
fn test_the_c_abi_reads_characters_with_and_without_to_unicode() {
    let path = std::ffi::CString::new("tests/fixtures/to_unicode_one_letter_off.pdf").unwrap();
    let mut err = 0;
    let doc = pdf_document_open(path.as_ptr(), &mut err);
    assert!(!doc.is_null(), "open: {err}");
    for (use_to_unicode, expected) in [(true, "tbu"), (false, "sat")] {
        let chars = pdf_document_extract_chars_with_options(
            doc,
            0,
            PDF_READING_ORDER_CONTENT_STREAM,
            use_to_unicode,
            &mut err,
        );
        assert!(!chars.is_null(), "chars: {err}");
        let text: String = (0..pdf_oxide_char_count(chars))
            .map(|i| char::from_u32(pdf_oxide_char_get_char(chars, i, &mut 0)).unwrap())
            .collect();
        assert_eq!(text, expected);
        pdf_oxide_char_list_free(chars);
    }
    pdf_document_free(doc);
}
