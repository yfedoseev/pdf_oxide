use super::super::CheckBoxSpans;
use super::*;

/// A document with one page whose annotations are `annotations`, and `objects`
/// from number 10 on.
fn page_with(annotations: &str, objects: &[String]) -> PdfDocument {
    let mut all = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".to_string()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            3,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{annotations}] >>"
            ),
        ),
    ];
    all.extend((10..).zip(objects.iter().cloned()));
    let mut pdf = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (number, body) in &all {
        offsets.push((*number, pdf.len()));
        pdf += &format!("{number} 0 obj\n{body}\nendobj\n");
    }
    let start = pdf.len();
    pdf += "xref\n";
    for (number, offset) in offsets {
        pdf += &format!("{number} 1\n{offset:010} 00000 n \n");
    }
    pdf += &format!("trailer\n<< /Size 100 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n");
    PdfDocument::from_bytes(pdf.into_bytes()).expect("open")
}

fn stream(entries: &str, data: &str) -> String {
    format!("<< {entries} /Length {} >>\nstream\n{data}\nendstream", data.len())
}

fn appearance(content: &str) -> String {
    stream(
        "/Type /XObject /Subtype /Form /BBox [0 0 100 20] /Resources << /Font << /F << \
         /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >> >> >>",
        content,
    )
}

const WIDGET: &str = "/Type /Annot /Subtype /Widget /Rect [10 10 110 30] /F 4";

/// The texts of the widgets of the page.
fn shown(document: &PdfDocument) -> Vec<String> {
    document
        .extract_widget_spans(0, &[], CheckBoxSpans::CheckedOnly)
        .into_iter()
        .map(|span| span.text)
        .collect()
}

/// Widgets that share one appearance are each given its text, which is read once.
#[test]
fn test_an_appearance_many_widgets_share_is_read_once() {
    let widget = format!("<< {WIDGET} /FT /Tx /AP << /N 10 0 R >> >>");
    let document = page_with(&widget.repeat(50), &[appearance("BT /F 10 Tf 2 5 Td (Shown) Tj ET")]);
    let before = crate::work::count(crate::work::Work::FontDictReads);
    assert_eq!(shown(&document), vec!["Shown"; 50]);
    let read = crate::work::count(crate::work::Work::FontDictReads) - before;
    assert!(read < 50, "{read} font dictionaries");
}

/// Comb fields of different cells that share one appearance read it once, each
/// with its own cells.
#[test]
fn test_combs_of_different_cells_read_their_shared_appearance_once() {
    let widgets: String = (1..=50)
        .map(|cells| {
            format!("<< {WIDGET} /FT /Tx /Ff 16777216 /MaxLen {cells} /AP << /N 10 0 R >> >>")
        })
        .collect();
    let document =
        page_with(&widgets, &[appearance("BT /F 10 Tf 0 5 Td (A) Tj 50 0 Td (B) Tj ET")]);
    let before = crate::work::count(crate::work::Work::FontDictReads);
    let texts = shown(&document);
    let read = crate::work::count(crate::work::Work::FontDictReads) - before;
    assert_eq!(texts.len(), 50);
    assert_eq!([&texts[0][..], &texts[1][..], &texts[9][..]], ["AB", "AB", "A B"]);
    assert!(read < 50, "{read} font dictionaries");
}

/// A value, type, flags and appearance string come from the nearest field above
/// that has each.
#[test]
fn test_a_widget_has_what_the_fields_above_it_state() {
    let document = page_with(
        "<< /Type /Annot /Subtype /Widget /Rect [10 10 110 30] /Parent 10 0 R >>",
        &[
            "<< /T (near) /V (Near) /Parent 11 0 R >>".into(),
            "<< /T (far) /FT /Tx /V (Far) /DA (/F 7 Tf) /Parent 10 0 R >>".into(),
        ],
    );
    let spans = document.extract_widget_spans(0, &[], CheckBoxSpans::CheckedOnly);
    let read: Vec<(&str, f32)> = spans
        .iter()
        .map(|span| (span.text.as_str(), span.font_size))
        .collect();
    assert_eq!(read, [("Near", 7.0)]);
}

/// A value any number of widgets have from one field is given to them until the
/// page shows more than it may, which is reported once.
#[test]
fn test_a_value_very_many_widgets_share_is_left_out_past_the_limit() {
    let widget = "<< /Type /Annot /Subtype /Widget /Rect [10 10 11 11] /Parent 10 0 R >>";
    let value = "v".repeat(MAX_SHOWN_BYTES / 4);
    let document = page_with(&widget.repeat(40), &[format!("<< /T (f) /FT /Ch /V ({value}) >>")]);
    assert!(shown(&document) == vec![value; 4]);
    let messages: Vec<String> = document
        .structured_warnings()
        .into_iter()
        .map(|warning| warning.message)
        .collect();
    assert_eq!(
        messages,
        [
            "the annotations of the page show more than 1048576 bytes of values and appearances; \
          the rest was left out"
        ]
    );
}
