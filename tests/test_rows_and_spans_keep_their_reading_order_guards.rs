//! Guards for reading order on shapes the reports describe: the spans of a
//! page with full-width lines over two columns come out of `extract_spans`
//! in reading order, a label and its value on a narrow page stay on one line
//! when the label ends in dot leaders and the value carries a currency prefix,
//! and a ruled table's caption and header cells are read in place.

mod layout_support;

use layout_support::{in_order, page, page_from_stream, page_from_stream_sized, prose_line, run};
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
fn test_spans_of_full_width_lines_over_two_columns_come_out_in_reading_order() {
    let mut runs = vec![
        run(110.0, 740.0, 14.0, "Annual Report Of The Working Group"),
        run(
            72.0,
            712.0,
            10.0,
            "Full measure lead line that runs across the whole width of the page body text",
        ),
    ];
    for n in 0..20 {
        runs.push(run(72.0, 670.0 - 13.0 * n as f32, 10.0, &prose_line(1, n, 10.0, 222.0)));
        runs.push(run(330.0, 670.0 - 13.0 * n as f32, 10.0, &prose_line(2, n, 10.0, 222.0)));
    }
    let doc = PdfDocument::from_bytes(page(&runs)).unwrap();
    let spans = doc.extract_spans(0).unwrap();
    let at = |t: &str| {
        spans
            .iter()
            .position(|s| s.text.contains(t))
            .unwrap_or_else(|| panic!("{t:?} missing"))
    };
    assert!(at("Annual Report") < at("Full measure lead"));
    assert!(at("Full measure lead") < at(&prose_line(1, 0, 10.0, 222.0)));
    assert!(at(&prose_line(1, 19, 10.0, 222.0)) < at(&prose_line(2, 0, 10.0, 222.0)));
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

#[test]
fn test_a_ruled_tables_caption_and_header_cells_are_read_in_place() {
    // Caption above a ruled 3 x 4 grid, a sentence before it, a footer after.
    let mut c = String::new();
    c.push_str(
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm (The effects are listed in the table below.) Tj ET\n",
    );
    c.push_str("BT /F1 10 Tf 1 0 0 1 72 670 Tm (Table 2-1. Mode and Effects Table) Tj ET\n");
    let xs = [72.0f32, 200.0, 330.0, 460.0];
    let ys = [650.0f32, 630.0, 610.0, 590.0, 570.0];
    c.push_str("0.5 w\n");
    for y in ys {
        c.push_str(&format!("{} {y} m {} {y} l S\n", xs[0], xs[3]));
    }
    for x in xs {
        c.push_str(&format!("{x} {} m {x} {} l S\n", ys[0], ys[4]));
    }
    let head = ["Mode", "Button", "Description"];
    for (h, x) in head.iter().zip(xs) {
        c.push_str(&format!("BT /F2 9 Tf 1 0 0 1 {} 636 Tm ({h}) Tj ET\n", x + 4.0));
    }
    for r in 0..3 {
        for col in 0..3 {
            let y = 616.0 - 20.0 * r as f32;
            c.push_str(&format!(
                "BT /F1 9 Tf 1 0 0 1 {} {y} Tm (cell{r}{col}) Tj ET\n",
                xs[col] + 4.0
            ));
        }
    }
    c.push_str("BT /F1 8 Tf 1 0 0 1 72 60 Tm (DOCUMENT FOOTER 2015) Tj ET\n");
    let mut failed = Vec::new();
    for (what, out) in surfaces(page_from_stream(&c)) {
        if in_order(
            &out,
            &[
                "The effects are listed",
                "Table 2-1. Mode and Effects Table",
                "Mode",
                "Description",
                "cell00",
                "cell22",
                "DOCUMENT FOOTER",
            ],
        )
        .is_err()
        {
            failed.push((what, out));
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}
