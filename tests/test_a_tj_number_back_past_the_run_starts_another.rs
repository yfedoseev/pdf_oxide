//! ISO 32000-1:2008 §9.4.4: a `TJ` number moves the pen as `Td` and `Tm` do.
//! One that takes it back past the start of the text shown before it places
//! the next string elsewhere on the line; the two were one run, whose text
//! read in drawing order and whose letters the words took from each other.

mod common;

use common::raw_pdf::{one_page, stream_body, HELVETICA};
use pdf_oxide::PdfDocument;

fn document(content: &str) -> PdfDocument {
    let fonts = "/Resources << /Font << /F1 5 0 R >> >>";
    PdfDocument::from_bytes(one_page(fonts, content, HELVETICA, Vec::new())).unwrap()
}

fn words(document: &PdfDocument) -> Vec<(String, i32)> {
    document
        .extract_words(0)
        .unwrap()
        .into_iter()
        .map(|w| (w.text, w.bbox.x.round() as i32))
        .collect()
}

#[test]
fn test_text_drawn_left_of_the_run_before_it_reads_in_its_place() {
    let expected = [
        ("Supplier:".to_string(), 40),
        ("NORTH".to_string(), 95),
        ("TRADE".to_string(), 133),
        ("Ordered:".to_string(), 260),
    ];
    // The pen stands at 79.46 after `Supplier:` and at 299.46 after `Ordered:`.
    for content in [
        "BT /F1 10 Tf 40 150 Td [(Supplier:)-18054(Ordered:)20446(NORTH TRADE)] TJ ET",
        "BT /F1 10 Tf 1 0 0 1 40 150 Tm (Supplier:) Tj 1 0 0 1 260 150 Tm (Ordered:) Tj \
         1 0 0 1 95 150 Tm (NORTH TRADE) Tj ET",
    ] {
        let page = document(content);
        assert_eq!(words(&page), expected, "{content}");
        assert_eq!(
            page.extract_text(0).unwrap().trim_end(),
            "Supplier: NORTH TRADE Ordered:",
            "{content}"
        );
    }
}

#[test]
fn test_each_piece_is_a_span_of_its_own() {
    let page = document("BT /F1 10 Tf 200 150 Td [(Ordered:)20000(NORTH TRADE)] TJ ET");
    let texts: Vec<String> = page
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .map(|s| s.text)
        .collect();
    assert_eq!(texts, ["NORTH TRADE", "Ordered:"]);
}

/// Kerns, however many, and an accent set back over its letter stay inside
/// their run.
#[test]
fn test_a_kern_back_splits_no_run() {
    for (array, text) in [
        ("[(A)120(W)120(A)95(Y)]", "AWAY"),
        ("[(Off)30(er)]", "Offer"),
        ("[(To)400(tal)]", "Total"),
    ] {
        let page = document(&format!("BT /F1 10 Tf 200 150 Td {array} TJ ET"));
        let spans: Vec<String> = page
            .extract_spans(0)
            .unwrap()
            .into_iter()
            .map(|s| s.text)
            .collect();
        assert_eq!(spans, [text], "{array}");
    }
}

fn span_places(content: &str) -> Vec<(String, i32)> {
    document(content)
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .map(|s| (s.text, s.bbox.x.round() as i32))
        .collect()
}

/// A kern that takes the pen a hair before the start keeps no later move from
/// ending the run.
#[test]
fn test_a_move_back_from_before_the_start_ends_the_run() {
    assert_eq!(
        span_places("BT /F1 10 Tf 200 150 Td [(N)800 5000(X)] TJ ET"),
        [("X".to_string(), 149), ("N".to_string(), 200)]
    );
}

/// Letters that a negative `Tc` sets each before the last are one run,
/// whatever kerns stand between them.
#[test]
fn test_letters_set_backwards_by_the_spacing_stay_one_run() {
    let kerned = span_places("BT /F1 10 Tf -8 Tc 200 150 Td [(A)50(B)50(C)50(D)] TJ ET");
    let plain = span_places("BT /F1 10 Tf -8 Tc 200 150 Td (ABCD) Tj ET");
    // Letters that take hardly more room than one of them are a pile, whose box begins where
    // the run does. Set farther apart, the box begins at the glyph farthest to the left.
    assert_eq!(plain, [("ABCD".to_string(), 200)]);
    assert_eq!(kerned, [("ABCD".to_string(), 195)]);
}

/// A negative font size turns the direction of writing round: the text goes
/// left, and the move back past its start goes right.
#[test]
fn test_a_move_back_ends_a_run_of_a_negative_font_size() {
    let texts = |content| {
        span_places(content)
            .into_iter()
            .map(|(text, _)| text)
            .collect::<Vec<_>>()
    };
    assert_eq!(texts("BT /F1 -10 Tf 200 150 Td [(AB)20000(CD)] TJ ET"), ["AB", "CD"]);
    assert_eq!(texts("BT /F1 -10 Tf 200 150 Td [(A)120(W)120(A)] TJ ET"), ["AWA"]);
}

/// Text written right to left sets each glyph before the one drawn last. A
/// number among its letters has no direction of its own and ends no run.
#[test]
fn test_right_to_left_letters_with_a_number_after_them_stay_one_run() {
    let to_unicode = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /X def\n1 begincodespacerange <00> <FF> endcodespacerange\n\
         2 beginbfchar\n<61> <05D0>\n<62> <05D1>\nendbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end";
    let page = PdfDocument::from_bytes(one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        "BT /F1 10 Tf 200 150 Td [(ab)2500(12)2500(ab)] TJ ET",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
        vec![stream_body("", to_unicode.as_bytes())],
    ))
    .unwrap();
    let texts: Vec<String> = page
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .map(|span| span.text)
        .collect();
    assert_eq!(texts, ["אב12אב"]);
}
