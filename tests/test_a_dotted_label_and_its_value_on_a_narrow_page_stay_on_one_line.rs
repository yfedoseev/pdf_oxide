//! On a narrow page a label ending in dot leaders and its value, a currency
//! prefix and a long value, read on one line, not as a column of labels and
//! then a column of values.

mod layout_support;

use layout_support::page_from_stream_sized;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

#[test]
fn test_a_dotted_label_and_a_prefixed_long_value_on_a_narrow_page_stay_on_one_line() {
    let rows = [
        ("Coffee large ..........", "EUR 3.50"),
        ("Croissant with butter ....", "EUR 2.75"),
        ("Subtotal incl. service and local taxes", "EUR 10.35 paid in cash by card"),
    ];
    let mut c = String::new();
    for (i, (label, value)) in rows.iter().enumerate() {
        let y = 300.0 - 14.0 * i as f32;
        c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 10 {y} Tm ({label}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 120 {y} Tm ({value}) Tj ET\n"));
    }
    for (what, out) in surfaces(page_from_stream_sized(&c, 227.0, 400.0)) {
        for (label, value) in rows {
            let l = out
                .find(label)
                .unwrap_or_else(|| panic!("{what}: {label} missing: {out:?}"));
            let rest = &out[l..];
            let v = rest
                .find(value)
                .unwrap_or_else(|| panic!("{what}: {value} missing: {out:?}"));
            assert!(
                !rest[..v].contains('\n'),
                "{what}: {label:?} and {value:?} are on different lines: {out:?}"
            );
        }
    }
}
