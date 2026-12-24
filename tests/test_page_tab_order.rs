//! A page's tab order is read.
//!
//! Table 30: /Tabs gives the order a viewer moves between the page's
//! annotations: R (row), C (column), S (structure); ISO 32000-2 adds A
//! (annotations array) and W (widgets). The writer emitted it; the reader
//! never read it.

use pdf_oxide::presentation::TabOrder;
use pdf_oxide::PdfDocument;

fn pdf(tabs: &[&str]) -> Vec<u8> {
    let kids: Vec<String> = (0..tabs.len()).map(|i| format!("{} 0 R", 3 + i)).collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids.join(" "), tabs.len()),
    ];
    for t in tabs {
        objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] {t} >>"));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_a_pages_tab_order_is_read() {
    let doc = PdfDocument::from_bytes(pdf(&[
        "/Tabs /R", "/Tabs /C", "/Tabs /S", "/Tabs /A", "/Tabs /W", "/Tabs /Q", "",
    ]))
    .unwrap();
    let got: Vec<Option<TabOrder>> = (0..7).map(|i| doc.page_tab_order(i).unwrap()).collect();
    assert_eq!(
        got,
        [
            Some(TabOrder::Row),
            Some(TabOrder::Column),
            Some(TabOrder::Structure),
            Some(TabOrder::Annotations),
            Some(TabOrder::Widgets),
            Some(TabOrder::Other("Q".to_string())),
            None,
        ]
    );
}

#[test]
fn test_the_tab_order_given_to_the_builder_is_the_pages() {
    use pdf_oxide::writer::{DocumentBuilder, PageSize, TabOrder as Order};
    let mut builder = DocumentBuilder::new();
    for order in [Order::Row, Order::Column, Order::Structure] {
        builder.page(PageSize::A4).tab_order(order).done();
    }
    builder.page(PageSize::A4).done();
    let document = PdfDocument::from_bytes(builder.build().unwrap()).unwrap();
    let read = |page| document.page_tab_order(page).unwrap();
    assert_eq!(read(0), Some(TabOrder::Row));
    assert_eq!(read(1), Some(TabOrder::Column));
    assert_eq!(read(2), Some(TabOrder::Structure));
    assert_eq!(read(3), None);
}
