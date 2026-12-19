//! A page that has a block quotation is measured as one page: a heading is
//! the same heading with or without the quotation between the text.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

fn page(with_quote: bool) -> Vec<u8> {
    let quote_open = if with_quote { "/BlockQuote " } else { "/P " };
    let content = format!(
        "BT /F1 10 Tf\n\
         /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (First body paragraph of ordinary text here.) Tj EMC\n\
         /P <</MCID 1>> BDC 1 0 0 1 72 720 Tm (Second body paragraph of ordinary text here.) Tj EMC\n\
         /P <</MCID 2>> BDC 1 0 0 1 72 700 Tm (Third body paragraph of ordinary text here.) Tj EMC\n\
         {quote_open}<</MCID 3>> BDC 1 0 0 1 72 680 Tm (A quoted sentence of the book.) Tj EMC\n\
         /Span <</MCID 4>> BDC /F1 15 Tf 1 0 0 1 72 640 Tm (Appendix Notes) Tj /F1 10 Tf EMC\n\
         ET\n"
    );
    let quote_elem = if with_quote { "BlockQuote" } else { "P" };
    build(&Doc {
        content: &content,
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R 11 0 R 12 0 R 13 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (10, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 >>".into()),
            (11, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 2 >>".into()),
            (12, format!("<< /Type /StructElem /S /{quote_elem} /P 8 0 R /Pg 3 0 R /K 3 >>")),
            (13, "<< /Type /StructElem /S /H2 /P 8 0 R /Pg 3 0 R /K 4 >>".into()),
        ],
        ..Doc::default()
    })
}

#[test]
fn a_run_after_a_quotation_is_measured_against_the_whole_page() {
    let heading_line = |md: &str| {
        md.lines()
            .find(|l| l.contains("Appendix Notes"))
            .unwrap_or("")
            .to_string()
    };
    let o = ConversionOptions::default();
    let plain = PdfDocument::from_bytes(page(false)).unwrap();
    let quoted = PdfDocument::from_bytes(page(true)).unwrap();
    let a = heading_line(&plain.to_markdown(0, &o).unwrap());
    let b = heading_line(&quoted.to_markdown(0, &o).unwrap());
    assert_eq!(a, b, "same heading with and without the quotation");
}
