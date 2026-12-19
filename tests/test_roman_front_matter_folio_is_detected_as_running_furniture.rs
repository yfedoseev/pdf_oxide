//! A roman-numbered footer repeats across the front matter, and the reader
//! has to see that it does.
//!
//! ISO 32000-1:2008 §14.8.2.2 classifies running heads and folios as
//! `Pagination` artifacts, and §12.4.2 with Table 159 defines the five
//! numbering styles a document may label its pages with — decimal, uppercase
//! and lowercase roman, uppercase and lowercase letters. Nothing in the
//! standard says how to *detect* a folio on an untagged page; that is our
//! heuristic, and its job is to notice that the same furniture recurs.
//!
//! The way it noticed was to collapse digit runs, so `Page 1 of 10` and
//! `Page 2 of 10` became one signature. Roman front matter has no digits.
//! `Page i` and `Page ii` therefore produced different signatures, neither
//! repeated, and both stayed in the body text — for the commonest
//! non-decimal folio there is.
//!
//! `src/extractors/page_labels.rs` has been a complete §12.4.2 implementation
//! all along, exported through the C ABI and Python, and simply never
//! consulted by the code deciding whether a span is a page number. It is now,
//! and this file is the end-to-end assertion that it changed the outcome.
//!
//! **Corroborating, not authoritative.** The label only ever lets a signature
//! collapse where it would not have. Geometry still decides whether a span is
//! in the chrome band and whether it recurs in a consistent position, so a
//! document whose `/PageLabels` is wrong or absent behaves exactly as before.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A four-page document whose pages are labelled `i`..`iv` by `/PageLabels`,
/// each carrying a footer `Page <numeral>` in the bottom chrome band plus a
/// body paragraph that must survive.
fn roman_front_matter_pdf() -> Vec<u8> {
    const NUMERALS: [&str; 4] = ["i", "ii", "iii", "iv"];
    let page_count = NUMERALS.len();

    let mut objs: Vec<Vec<u8>> = vec![
        // 1: catalog, with the page-label number tree.
        b"<< /Type /Catalog /Pages 2 0 R /PageLabels << /Nums [0 << /S /r >>] >> >>".to_vec(),
    ];

    // 2: page tree. Pages are objects 3..3+n, contents 3+n..3+2n, font last.
    let kids: Vec<String> = (0..page_count).map(|i| format!("{} 0 R", 3 + i)).collect();
    objs.push(
        format!("<< /Type /Pages /Kids [{}] /Count {page_count} >>", kids.join(" ")).into_bytes(),
    );

    let font_obj = 3 + page_count * 2;
    for i in 0..page_count {
        objs.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 700] /Contents {} 0 R \
                 /Resources << /Font << /F1 {font_obj} 0 R >> >> >>",
                3 + page_count + i
            )
            .into_bytes(),
        );
    }
    for (i, numeral) in NUMERALS.iter().enumerate() {
        // Body text in the middle of the page — well clear of the head/foot
        // bands, which a folio detector is entitled to treat as chrome.
        let content = format!(
            "BT /F1 11 Tf 60 400 Td (Body paragraph number {i} of the front matter.) Tj ET\n\
             BT /F1 11 Tf 60 380 Td (It continues for a second line on every page.) Tj ET\n\
             BT /F1 9 Tf 180 30 Td (Page {numeral}) Tj ET\n"
        );
        let mut o = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        o.extend_from_slice(content.as_bytes());
        o.extend_from_slice(b"\nendstream");
        objs.push(o);
    }
    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn markdown_with_stripping(page: usize) -> String {
    let doc = PdfDocument::from_bytes(roman_front_matter_pdf()).expect("open fixture");
    let opts = ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    };
    doc.to_markdown(page, &opts).expect("to_markdown")
}

#[test]
fn test_document_labels_its_pages_in_lowercase_roman() {
    // The premise. If `/PageLabels` did not parse, the assertions below would
    // pass or fail for a reason that has nothing to do with folio detection.
    let doc = PdfDocument::from_bytes(roman_front_matter_pdf()).expect("open fixture");
    let ranges = pdf_oxide::api::PageLabelExtractor::extract(&doc).expect("page labels");
    let labels: Vec<String> = (0..4)
        .map(|i| pdf_oxide::api::PageLabelExtractor::get_label(&ranges, i))
        .collect();
    assert_eq!(labels, vec!["i", "ii", "iii", "iv"]);
}

#[test]
fn test_roman_folio_is_stripped_from_a_middle_page() {
    // Page iii: the folio recurs on all four pages in the same place, so with
    // stripping on it must not reach the output.
    let md = markdown_with_stripping(2);
    assert!(
        !md.contains("Page iii"),
        "a folio that repeats on every page of the front matter is running \
         furniture and must be stripped — got {md:?}"
    );
}

#[test]
fn test_body_text_survives() {
    // The control that stops the assertion above being satisfied by a page
    // that lost everything. Without it, "strip the whole page" would pass.
    let md = markdown_with_stripping(2);
    assert!(
        md.contains("Body paragraph number 2"),
        "the body must survive the strip — got {md:?}"
    );
    assert!(
        md.contains("continues for a second line"),
        "the whole body must survive, not just its first line — got {md:?}"
    );
}
