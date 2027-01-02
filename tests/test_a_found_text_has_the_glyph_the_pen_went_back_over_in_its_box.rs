//! The boxes of a text found by a search are what is redacted or marked next: they have the
//! last glyph of a run that ends by taking the pen back over it (ISO 32000-1:2008 §9.4.3),
//! on turned text and in a form drawn on several pages too.

mod common;

use pdf_oxide::search::{SearchOptions, SearchResult, TextSearcher};
use pdf_oxide::PdfDocument;

fn search(document: &PdfDocument) -> Vec<SearchResult> {
    TextSearcher::search(document, "Account 12345", &SearchOptions::default()).expect("searched")
}

/// The boxes of "Account 12345" in what `shown` shows with the text matrix `matrix` on a
/// page: left, bottom, width and height.
fn found(matrix: &str, shown: &str) -> Vec<[f32; 4]> {
    let content = format!("BT /F1 12 Tf {matrix} Tm {shown} TJ ET");
    let file = common::sized_page(&content, (600.0, 800.0), "", "", &[]);
    let document = PdfDocument::from_bytes(file).expect("opened");
    let results = search(&document);
    assert_eq!(results.len(), 1, "{matrix} {shown}");
    let boxes = results[0].span_boxes.iter();
    boxes
        .map(|bbox| [bbox.x, bbox.y, bbox.width, bbox.height])
        .collect()
}

fn in_tenths(boxes: &[[f32; 4]]) -> Vec<[i32; 4]> {
    let tenths = |edges: &[f32; 4]| edges.map(|edge| (edge * 10.0).round() as i32);
    boxes.iter().map(tenths).collect()
}

#[test]
fn test_a_text_found_on_upright_text_is_as_wide_wherever_the_pen_was_left() {
    let plain = found("1 0 0 1 200 400", "[(Account 12345)]");
    assert_eq!(in_tenths(&plain), [[2000, 4000, 801, 120]]);
    // Alone, before more text, and before text in the same place.
    for shown in [
        "[(Account 12345) 556]",
        "[(Account 12345) 600]",
        "[(Account 12345) 600 ( due)]",
        "[(Account 12345) 900 ( due)]",
    ] {
        let boxes = found("1 0 0 1 200 400", shown);
        assert_eq!(in_tenths(&boxes), in_tenths(&plain), "{shown}");
    }
}

/// The box of a match has the text that was looked for and nothing beside it, wherever in
/// the run it is and however far the pen went back.
#[test]
fn test_a_match_has_no_glyph_beside_it() {
    let edges = |text: &str, shown: &str| {
        let content = format!("BT /F1 12 Tf 200 400 Td {shown} TJ ET");
        let document = PdfDocument::from_bytes(common::one_page(&content)).expect("opened");
        let results = TextSearcher::search(&document, text, &SearchOptions::default());
        let results = results.expect("searched");
        assert_eq!(results.len(), 1, "{text} in {shown}");
        let boxes = results[0].span_boxes.iter();
        boxes
            .map(|bbox| [bbox.x, bbox.right()].map(|edge| (edge * 10.0).round() as i32))
            .collect::<Vec<_>>()
    };
    for text in ["Account", "1234", "12345", "5"] {
        let plain = edges(text, "[(Account 12345)]");
        for back in [300, 556, 600, 900, 3000, 8000] {
            let shown = format!("[(Account 12345) {back}]");
            assert_eq!(edges(text, &shown), plain, "{text} in {shown}");
        }
    }
    for text in ["Name", "John", "Smith"] {
        let plain = edges(text, "[(Name: John Smith)]");
        let shown = "[(Name: John Smith) 8000]";
        assert_eq!(edges(text, shown), plain, "{text} in {shown}");
    }
    // The blank begins where the last figure does.
    assert_eq!(edges("due", "[(Account 12345) 556 ( due)]"), [[2767, 2967]]);
}

/// A turned run is given whole: its box, which ends at the pen, and that of its last glyph.
#[test]
fn test_a_text_found_on_turned_text_has_its_last_glyph() {
    let boxes = |matrix| {
        let boxes = found(matrix, "[(Account 12345) 600]");
        in_tenths(&boxes)
    };
    assert_eq!(boxes("0 1 -1 0 200 400"), [[2000, 4000, 729, 120], [2000, 4734, 67, 120]]);
    assert_eq!(boxes("0 -1 1 0 200 400"), [[2000, 4000, 729, 120], [2000, 3266, 67, 120]]);
}

/// A box the run has already is not given a second time.
#[test]
fn test_a_text_found_on_turned_text_is_one_box_where_the_pen_went_on() {
    let boxes = found("0 1 -1 0 200 400", "[(Account 12345) 300 (6)]");
    assert_eq!(in_tenths(&boxes), [[2000, 4000, 831, 120]]);
}

/// A negative size or scale turns the way of the whole run, which goes back over nothing.
/// Its box goes from where it begins by a negative width.
#[test]
fn test_a_text_found_in_a_run_set_with_a_negative_size_is_one_box() {
    for (matrix, set) in [
        ("-1 0 0 -1 200 400", "/F1 -12 Tf"),
        ("-1 0 0 1 200 400", "-100 Tz"),
    ] {
        let content = format!("BT /F1 12 Tf {set} {matrix} Tm (Account 12345) Tj ET");
        let document = PdfDocument::from_bytes(common::one_page(&content)).expect("opened");
        let results = search(&document);
        assert_eq!(results.len(), 1, "{set}");
        let boxes = results[0].span_boxes.iter();
        let boxes: Vec<_> = boxes
            .map(|bbox| [bbox.x, bbox.right()].map(|edge| (edge * 10.0).round() as i32))
            .collect();
        assert_eq!(boxes, [[1199, 2000]], "{set}");
    }
}

/// The one box of a match is around all of them, also where they go back.
#[test]
fn test_the_box_around_a_match_is_around_its_boxes() {
    let content = "BT /F1 -12 Tf 200 400 Td (Account ) Tj /F1 -11 Tf (12345) Tj ET";
    let document = PdfDocument::from_bytes(common::one_page(content)).expect("opened");
    let results = TextSearcher::search(&document, r"12345\s*Account", &SearchOptions::default());
    let results = results.expect("searched");
    assert_eq!(results.len(), 1);
    let edges = |bbox: &pdf_oxide::geometry::Rect| [bbox.x, bbox.y, bbox.width, bbox.height];
    let boxes: Vec<_> = results[0].span_boxes.iter().map(edges).collect();
    assert_eq!(in_tenths(&boxes), [[1227, 3890, 306, 110], [1533, 3880, 467, 120]]);
    assert_eq!(in_tenths(&[edges(&results[0].bbox)]), [[1227, 3880, 773, 120]]);
}

/// A file whose pages all draw one form, which shows `shown`.
fn form_on_pages(pages: usize, shown: &str) -> Vec<u8> {
    let text = |body: String| body.into_bytes();
    let content = format!("BT /F1 12 Tf 0 1 -1 0 200 400 Tm {shown} TJ ET");
    let kids: String = (0..pages)
        .map(|page| format!("{} 0 R ", page + 6))
        .collect();
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 600 800] \
                /Resources << /Font << /F1 3 0 R >> >>";
    let mut objects = vec![
        (1, 0, text("<< /Type /Catalog /Pages 2 0 R >>".into())),
        (2, 0, text(format!("<< /Type /Pages /Kids [{kids}] /Count {pages} >>"))),
        (3, 0, text("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into())),
        (4, 0, common::stream_body(form, content.as_bytes())),
        (5, 0, common::stream_body("", b"/Fm Do")),
    ];
    objects.extend((0..pages).map(|page| {
        let body = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Contents 5 0 R \
                    /Resources << /XObject << /Fm 4 0 R >> >> >>";
        (page as u32 + 6, 0, text(body.into()))
    }));
    common::build_pdf_from_objects(&objects)
}

/// The text of a form drawn on several pages is read once and given to each.
#[test]
fn test_a_text_found_in_a_form_has_its_last_glyph_on_every_page() {
    let document = PdfDocument::from_bytes(form_on_pages(4, "[(Account 12345) 600]")).unwrap();
    for page in 0..4 {
        document.extract_text(page).expect("text");
    }
    let boxes: Vec<_> = search(&document)
        .iter()
        .map(|result| {
            let boxes = result.span_boxes.iter();
            let edges: Vec<_> = boxes.map(|b| [b.x, b.y, b.width, b.height]).collect();
            in_tenths(&edges)
        })
        .collect();
    let on_a_page = vec![[2000, 4000, 729, 120], [2000, 4734, 67, 120]];
    assert_eq!(boxes, vec![on_a_page; 4]);
}

/// A search changes nothing of what is read after it.
#[test]
fn test_the_runs_of_a_page_are_the_same_before_and_after_a_search() {
    let spans = |searched: bool| {
        let document = PdfDocument::from_bytes(form_on_pages(4, "[(Account 12345) 600]")).unwrap();
        if searched {
            search(&document);
        }
        format!("{:?}", document.extract_spans(1).expect("spans"))
    };
    assert_eq!(spans(true), spans(false));
}
