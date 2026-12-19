//! What the library infers to be page chrome (a stamp over text, a constant
//! line at the page edge) must not catch content: the labels a stamp covers,
//! the header row of a table that continues over pages, a fixed template's
//! labels, a deck's titles.

mod layout_support;

use layout_support::pages_from_streams;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::layout::TextSpan;
use pdf_oxide::PdfDocument;

fn spans_of(doc: &PdfDocument, page: usize, text: &str) -> Vec<TextSpan> {
    doc.extract_spans(page)
        .unwrap()
        .into_iter()
        .filter(|s| s.text.contains(text))
        .collect()
}

fn text_at(x: f32, y: f32, size: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

// ---- a stamp over a template ------------------------------------------------

fn template_with_stamp(stamp: &str) -> PdfDocument {
    // The same labels at the same places on every page; the stamp is drawn
    // last, across them.
    let page = |_p: usize| {
        let mut c = String::new();
        c.push_str(&text_at(72.0, 600.0, 12.0, "Account name and holder details"));
        c.push_str(&text_at(72.0, 580.0, 12.0, "Reference number of the order"));
        c.push_str(&text_at(72.0, 560.0, 12.0, "Total amount due on receipt"));
        c.push_str(stamp);
        c
    };
    let contents: Vec<String> = (0..4).map(page).collect();
    PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap()
}

#[test]
fn test_only_the_stamp_over_constant_labels_is_taken_for_chrome() {
    let doc = template_with_stamp("BT /F2 40 Tf 1 0 0 rg 1 0 0 1 150 570 Tm (PAID) Tj ET\n");
    for page in 0..4 {
        for label in ["Account name", "Reference number", "Total amount due"] {
            for s in spans_of(&doc, page, label) {
                assert!(s.artifact_type.is_none(), "page {page}: {label:?} was taken for chrome");
            }
        }
        let stamp = spans_of(&doc, page, "PAID");
        assert!(!stamp.is_empty());
        assert!(
            stamp.iter().all(|s| s.artifact_type.is_some()),
            "page {page}: the stamp is body"
        );
    }
    let md = doc.to_markdown(1, &ConversionOptions::default()).unwrap();
    for label in ["Account name", "Reference number", "Total amount due"] {
        assert!(md.contains(label), "{md:?}");
    }
}

#[test]
fn test_a_turned_stamp_over_constant_labels_is_chrome_and_the_labels_are_not() {
    // 45 degrees: cos = sin = 0.7071.
    let doc = template_with_stamp(
        "BT /F2 40 Tf 1 0 0 rg 0.7071 0.7071 -0.7071 0.7071 150 520 Tm (PAID) Tj ET\n",
    );
    for page in 0..4 {
        for label in ["Account name", "Reference number", "Total amount due"] {
            for s in spans_of(&doc, page, label) {
                assert!(s.artifact_type.is_none(), "page {page}: {label:?} was taken for chrome");
            }
        }
    }
}

// ---- constant lines that are content ---------------------------------------------

#[test]
fn test_the_header_row_of_a_table_that_continues_over_pages_is_content() {
    let page = |p: usize| {
        let mut c = String::new();
        // Header cells at the top of the page, a row of cells directly
        // under them, then more rows.
        for (x, h) in [
            (72.0, "Item"),
            (200.0, "Quantity"),
            (330.0, "Unit price"),
            (460.0, "Amount"),
        ] {
            c.push_str(&text_at(x, 740.0, 10.0, h));
        }
        for r in 0..30 {
            let y = 724.0 - 14.0 * r as f32;
            for (x, v) in [(72.0, "part"), (200.0, "n"), (330.0, "p"), (460.0, "a")] {
                c.push_str(&text_at(x, y, 10.0, &format!("{v}{p}-{r}")));
            }
        }
        c
    };
    let contents: Vec<String> = (0..6).map(page).collect();
    let doc = PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap();
    for p in 0..6 {
        for h in ["Item", "Quantity", "Unit price", "Amount"] {
            for s in spans_of(&doc, p, h) {
                assert!(
                    s.artifact_type.is_none(),
                    "page {p}: header cell {h:?} was taken for chrome"
                );
            }
        }
    }
}

#[test]
fn test_a_fixed_templates_total_label_beside_its_amount_is_content() {
    let page = |p: usize| {
        let mut c = String::new();
        for r in 0..20 {
            c.push_str(&text_at(
                72.0,
                700.0 - 14.0 * r as f32,
                10.0,
                &format!("Line item {p} number {r}"),
            ));
        }
        c.push_str(&text_at(72.0, 40.0, 10.0, "Total"));
        c.push_str(&text_at(400.0, 40.0, 10.0, &format!("{}.00", 100 + p)));
        c
    };
    let contents: Vec<String> = (0..6).map(page).collect();
    let doc = PdfDocument::from_bytes(pages_from_streams(&contents)).unwrap();
    for p in 0..6 {
        for s in spans_of(&doc, p, "Total") {
            assert!(s.artifact_type.is_none(), "page {p}: the Total label was taken for chrome");
        }
    }
}

#[test]
fn test_titles_of_a_landscape_deck_are_content() {
    let page = |p: usize| {
        let mut c = String::new();
        c.push_str(&text_at(60.0, 520.0, 28.0, "Quarterly review"));
        for r in 0..5 {
            c.push_str(&text_at(
                60.0,
                400.0 - 40.0 * r as f32,
                18.0,
                &format!("Point {r} of slide {p}"),
            ));
        }
        c
    };
    let contents: Vec<String> = (0..6).map(page).collect();
    let mut bytes = pages_from_streams(&contents);
    // The same document on a landscape page: the box is written in place,
    // with the same number of bytes, so the offsets stay right.
    let (from, to) = (b"[0 0 612 792]", b"[0 0 720 540]");
    let mut at = 0;
    while let Some(i) = bytes[at..].windows(from.len()).position(|w| w == from) {
        bytes[at + i..at + i + from.len()].copy_from_slice(to);
        at += i + from.len();
    }
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    for p in 0..6 {
        for s in spans_of(&doc, p, "Quarterly review") {
            assert!(s.artifact_type.is_none(), "slide {p}: the title was taken for chrome");
        }
    }
}
