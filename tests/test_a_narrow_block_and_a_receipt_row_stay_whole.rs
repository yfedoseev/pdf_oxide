//! Guards: a narrow block of wrapped lines is one paragraph, and a label and
//! its amount on a narrow receipt stay on one line.

mod layout_support;

use layout_support::{page, page_from_stream_sized, run};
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

fn markdown(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap()
}

#[test]
fn test_a_wrapped_citation_in_a_narrow_sidebar_is_one_paragraph() {
    let side = [
        "Quill, R. Notes on a Narrow Margin Of",
        "Sample-Related Wrapped Citation",
        "Lines in Sidebars. J.",
        "Example 2020, 4, 100-110. https://",
        "refs.example.test/id/0000000",
    ];
    let mut runs = Vec::new();
    for (i, l) in side.iter().enumerate() {
        runs.push(run(40.0, 600.0 - 10.5 * i as f32, 8.0, l));
    }
    for i in 0..30 {
        runs.push(run(
            200.0,
            700.0 - 13.0 * i as f32,
            10.0,
            &format!("Body line {i:02} of the main column goes on and on across"),
        ));
    }
    let md = markdown(page(&runs));
    let start = md.find("Quill").expect("sidebar present");
    let end = md.find("0000000").expect("sidebar end present");
    assert!(start < end, "{md:?}");
    assert!(
        !md[start..end].contains("\n\n"),
        "the sidebar's wrapped lines are separate paragraphs: {:?}",
        &md[start..end]
    );
}

#[test]
fn test_a_label_and_its_amount_on_a_narrow_receipt_stay_on_one_line() {
    let mut c = String::new();
    let rows = [
        ("Coffee large", "3.50"),
        ("Croissant", "2.75"),
        ("Orange juice", "4.10"),
        ("Total", "10.35"),
    ];
    for (i, (label, price)) in rows.iter().enumerate() {
        let y = 300.0 - 14.0 * i as f32;
        c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 10 {y} Tm ({label}) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 170 {y} Tm ({price}) Tj ET\n"));
    }
    let pdf = page_from_stream_sized(&c, 227.0, 400.0);
    for (what, out) in surfaces(pdf) {
        for (label, price) in rows {
            let l = out
                .find(label)
                .unwrap_or_else(|| panic!("{what}: {label} missing: {out:?}"));
            let rest = &out[l..];
            let p = rest
                .find(price)
                .unwrap_or_else(|| panic!("{what}: {price} missing: {out:?}"));
            assert!(
                !rest[..p].contains("\n\n") && rest[..p].matches('\n').count() == 0,
                "{what}: {label} and {price} are on different lines: {out:?}"
            );
        }
    }
}
