//! Header scope, header associations and the summary of a tagged table reach
//! the HTML a converter writes.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn table_with_row_headers() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /TH <</MCID 0>> BDC 1 0 0 1 72 700 Tm (North) Tj EMC\n\
            /TD <</MCID 1>> BDC 1 0 0 1 200 700 Tm (120) Tj EMC\n\
            /TH <</MCID 2>> BDC 1 0 0 1 72 676 Tm (South) Tj EMC\n\
            /TD <</MCID 3>> BDC 1 0 0 1 200 676 Tm (90) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] \
                 /A << /O /Table /Summary (Sales by region) >> >>"
                    .into(),
            ),
            (9, "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".into()),
            (
                11,
                "<< /Type /StructElem /S /TH /P 9 0 R /Pg 3 0 R /K 0 /ID (rn) \
                 /A << /O /Table /Scope /Row >> >>"
                    .into(),
            ),
            (
                12,
                "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 1 \
                 /A << /O /Table /Headers [(rn)] >> >>"
                    .into(),
            ),
            (
                13,
                "<< /Type /StructElem /S /TH /P 10 0 R /Pg 3 0 R /K 2 /ID (rs) \
                 /A << /O /Table /Scope /Row >> >>"
                    .into(),
            ),
            (
                14,
                "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 3 \
                 /A << /O /Table /Headers [(rs)] >> >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    })
}

#[test]
fn row_header_cells_are_th_with_scope_row() {
    let doc = PdfDocument::from_bytes(table_with_row_headers()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("<th id=\"h-rn\" scope=\"row\">North</th>"), "{html:?}");
    assert!(html.contains("<th id=\"h-rs\" scope=\"row\">South</th>"), "{html:?}");
}

#[test]
fn data_cells_carry_the_headers_they_name() {
    let doc = PdfDocument::from_bytes(table_with_row_headers()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("<td headers=\"h-rn\">120</td>"), "{html:?}");
    assert!(html.contains("<td headers=\"h-rs\">90</td>"), "{html:?}");
}

#[test]
fn table_summary_is_kept_in_html() {
    let doc = PdfDocument::from_bytes(table_with_row_headers()).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("<table summary=\"Sales by region\">"), "{html:?}");
}

#[test]
fn a_table_tagged_with_data_cells_only_has_no_header_cells() {
    // The first row and the first column look like headers; the tree tags
    // every cell TD, so none is a header.
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf\n\
            /TD <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Region) Tj EMC\n\
            /TD <</MCID 1>> BDC 1 0 0 1 200 700 Tm (Sales) Tj EMC\n\
            /TD <</MCID 2>> BDC 1 0 0 1 72 676 Tm (North) Tj EMC\n\
            /TD <</MCID 3>> BDC 1 0 0 1 200 676 Tm (120) Tj EMC\n\
            ET\n",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R 12 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /TR /P 8 0 R /K [13 0 R 14 0 R] >>".into()),
            (11, "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 0 >>".into()),
            (12, "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 1 >>".into()),
            (13, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
            (14, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 3 >>".into()),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(html.contains("<td>Region</td>") && html.contains("<td>North</td>"), "{html:?}");
    assert!(!html.contains("<th"), "{html:?}");
}
