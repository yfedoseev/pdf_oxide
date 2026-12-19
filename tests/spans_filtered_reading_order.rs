//! `extract_spans_filtered_with_reading_order` combines reading order with
//! optional-content / ink filtering.
//!
//! The motivating real-world shape (found in a web-crawl corpus): a PDF whose
//! `/OCProperties/D` turns a layer OFF, where that hidden layer holds a COPY of
//! the visible content. `render_page` honours `/D` and shows one copy; span
//! extraction ignores `/D` unless told otherwise and yields TWO - so every word
//! on the page is emitted twice. Nothing in the existing API could fix that: the
//! reading-order call cannot filter, and the filtered call returns assembled
//! text rather than positioned spans.

use std::collections::HashSet;

use pdf_oxide::document::{PdfDocument, ReadingOrder};
use pdf_oxide::optional_content;

/// A page that draws "REPORT" plainly, and draws "REPORT" a SECOND time inside
/// a `BDC /OC /MC0` scope whose OCG ("Hidden") is listed in `/D/OFF`. The two
/// copies sit at different y so neither can be dismissed as a dedup artifact.
fn pdf_with_default_off_duplicate_layer() -> Vec<u8> {
    pdf_with_duplicate_layer("/OFF [6 0 R]")
}

/// The same page with the OCG left ON in `/D`, so both copies are visible by
/// default. This is the fixture that still exercises the *filter argument*
/// after an earlier report — see `test_explicitly_excluded_on_layer_is_dropped`.
fn pdf_with_visible_duplicate_layer() -> Vec<u8> {
    pdf_with_duplicate_layer("/ON [6 0 R]")
}

/// `config` is the body of `/OCProperties/D`.
fn pdf_with_duplicate_layer(config: &str) -> Vec<u8> {
    let mut pdf = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");

    // Catalog: the OCG is declared AND explicitly turned off in the default config.
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        format!(
            "1 0 obj\n<< /Type /Catalog /Pages 2 0 R\n\
             /OCProperties << /OCGs [6 0 R] /D << {config} >> >> >>\nendobj\n\n"
        )
        .as_bytes(),
    );

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\n\
           /Contents 4 0 R\n\
           /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 6 0 R >> >> >>\nendobj\n\n",
    );

    // Visible copy at y=700; hidden copy at y=600 inside the OFF layer.
    let content = b"BT /F1 24 Tf 72 700 Td (REPORT) Tj ET\n\
                    /OC /MC0 BDC BT /F1 24 Tf 72 600 Td (REPORT) Tj ET EMC\n";
    offsets.push(pdf.len());
    let hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
    pdf.extend_from_slice(hdr.as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica\n\
           /Encoding /WinAnsiEncoding >>\nendobj\n\n",
    );

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"6 0 obj\n<< /Type /OCG /Name /Hidden >>\nendobj\n\n");

    let xref_offset = pdf.len();
    let n_obj = offsets.len() + 1;
    let mut xref = format!("xref\n0 {n_obj}\n0000000000 65535 f \n");
    for off in &offsets {
        xref.push_str(&format!("{off:010} 00000 n \n"));
    }
    pdf.extend_from_slice(xref.as_bytes());
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n_obj} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

fn count_report(spans: &[pdf_oxide::layout::TextSpan]) -> usize {
    spans.iter().filter(|s| s.text.contains("REPORT")).count()
}

/// The default-off layer's copy is gone on **both** calls.
///
/// This test was written when the unfiltered call returned 2, and its first
/// assertion said so in as many words: *"without a filter BOTH copies are
/// extracted - this is the bug being fixed."* an earlier report fixed it at the source —
/// `extract_spans_with_reading_order` now consults `/OCProperties/D` itself, so
/// a caller no longer has to know to pass the set. Leaving the old
/// `assert_eq!(…, 2)` in place would have turned this file into a demand for
/// the defect back, which is why it now asserts 1 on both sides.
///
/// What that costs: the filter *argument* is no longer under test here, because
/// both paths agree for the wrong reason. `test_explicitly_excluded_on_layer_is_dropped`
/// is the replacement that still exercises it.
#[test]
fn excluding_default_off_layer_drops_the_duplicate_copy() {
    let doc = PdfDocument::from_bytes(pdf_with_default_off_duplicate_layer()).expect("parse");

    let unfiltered = doc
        .extract_spans_with_reading_order(0, ReadingOrder::ColumnAware)
        .expect("unfiltered");
    assert_eq!(
        count_report(&unfiltered),
        1,
        "the unfiltered call honours /OCProperties/D on its own, so \
         it already shows what render_page shows"
    );

    let hidden = optional_content::compute_default_off_ocgs(&doc);
    assert!(hidden.contains("Hidden"), "/D/OFF must mark the OCG off; got {hidden:?}");

    let filtered = doc
        .extract_spans_filtered_with_reading_order(
            0,
            ReadingOrder::ColumnAware,
            hidden,
            HashSet::new(),
        )
        .expect("filtered");
    assert_eq!(
        count_report(&filtered),
        1,
        "the default-off layer's copy must be gone, matching what render_page shows"
    );
}

/// The filter argument, on a layer the document leaves **on**.
///
/// With `/D << /ON [6 0 R] >>` both copies are visible by default, so this is
/// the shape where passing the exclusion set is the only thing that can drop
/// one — the assertion an earlier report took away from the test above.
#[test]
fn test_explicitly_excluded_on_layer_is_dropped() {
    let doc = PdfDocument::from_bytes(pdf_with_visible_duplicate_layer()).expect("parse");

    let unfiltered = doc
        .extract_spans_with_reading_order(0, ReadingOrder::ColumnAware)
        .expect("unfiltered");
    assert_eq!(
        count_report(&unfiltered),
        2,
        "premise: an ON layer's copy must be extracted, or the filter below \
         has nothing to remove"
    );

    let mut exclude = HashSet::new();
    exclude.insert("Hidden".to_string());
    let filtered = doc
        .extract_spans_filtered_with_reading_order(
            0,
            ReadingOrder::ColumnAware,
            exclude,
            HashSet::new(),
        )
        .expect("filtered");
    assert_eq!(count_report(&filtered), 1, "the caller asked for the layer to be excluded");
}

/// Empty filter sets must be EXACTLY the unfiltered call - the new method is a
/// superset of the old one, so existing callers cannot shift.
#[test]
fn empty_filters_are_identical_to_the_unfiltered_call() {
    let doc = PdfDocument::from_bytes(pdf_with_default_off_duplicate_layer()).expect("parse");
    for order in [ReadingOrder::TopToBottom, ReadingOrder::ColumnAware] {
        let plain: Vec<String> = doc
            .extract_spans_with_reading_order(0, order)
            .expect("plain")
            .into_iter()
            .map(|s| s.text)
            .collect();
        let empty: Vec<String> = doc
            .extract_spans_filtered_with_reading_order(0, order, HashSet::new(), HashSet::new())
            .expect("empty-filtered")
            .into_iter()
            .map(|s| s.text)
            .collect();
        assert_eq!(plain, empty, "empty filters must not change {order:?} output");
    }
}

/// Filtering must not disturb the requested ordering: the surviving span is the
/// visible one whatever strategy is asked for.
#[test]
fn filtering_preserves_the_requested_reading_order() {
    let doc = PdfDocument::from_bytes(pdf_with_default_off_duplicate_layer()).expect("parse");
    let hidden = optional_content::compute_default_off_ocgs(&doc);
    for order in [ReadingOrder::TopToBottom, ReadingOrder::ColumnAware] {
        let spans = doc
            .extract_spans_filtered_with_reading_order(0, order, hidden.clone(), HashSet::new())
            .expect("filtered");
        assert_eq!(count_report(&spans), 1, "{order:?}: duplicate must be gone");
    }
}
