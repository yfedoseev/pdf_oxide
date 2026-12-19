//! Stripping running heads and feet (`strip_running_headers_footers`) finds
//! the heads of one section as well as the document's own.
//!
//! A newspaper or a manual sets a section's name at the head of each of the
//! section's pages, on a run of pages that is a small share of the document.
//! Judged against the whole document such a head never repeated often
//! enough. A line at one place at the page edge on three consecutive pages
//! or more is a running head of the pages it runs on. A head set in large
//! type, whose line reaches below the band, is judged by the band its line
//! enters, not only by a line wholly inside it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf(pages: &[String]) -> Vec<u8> {
    let n = pages.len();
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {n} >>",
            (0..n)
                .map(|i| format!("{} 0 R", 4 + 2 * i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    for (i, content) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {} 0 R \
             /Resources << /Font << /F1 3 0 R >> >> >>",
            5 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let size = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn body(i: usize) -> String {
    format!(
        "BT /F1 11 Tf 72 600 Td (The report on page {i} opens with this line.) Tj ET \
         BT /F1 11 Tf 72 586 Td (Its second line carries on the same paragraph.) Tj ET \
         BT /F1 11 Tf 72 400 Td (A closing paragraph of page {i}.) Tj ET"
    )
}

fn strip() -> ConversionOptions {
    ConversionOptions {
        strip_running_headers_footers: true,
        ..Default::default()
    }
}

#[test]
fn test_a_section_head_on_a_run_of_pages_is_stripped_on_those_pages() {
    // Twelve pages; a section's head stands on pages 4 to 6 alone (a
    // quarter of the document), and the one-off top line of page 9 is not a
    // running head.
    let pages: Vec<String> = (0..12)
        .map(|i| {
            let head = match i {
                4..=6 => "BT /F1 12 Tf 250 760 Td (SECTION FIELD NOTES) Tj ET ",
                9 => "BT /F1 12 Tf 250 760 Td (A NOTICE FOR THIS PAGE) Tj ET ",
                _ => "",
            };
            format!("{head}{}", body(i))
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages)).expect("open");
    for page in 4..=6 {
        let md = doc.to_markdown(page, &strip()).expect("markdown");
        assert!(!md.contains("FIELD NOTES"), "page {page}:\n{md}");
        assert!(md.contains(&format!("report on page {page}")), "page {page}:\n{md}");
    }
    let md = doc.to_markdown(9, &strip()).expect("markdown");
    assert!(md.contains("A NOTICE FOR THIS PAGE"), "{md}");
    // Off by default.
    let md = doc
        .to_markdown(5, &ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("FIELD NOTES"), "{md}");
}

#[test]
fn test_a_section_head_that_moves_between_its_pages_is_not_a_running_head() {
    // The same words at a different place on each page: a body phrase, not
    // a head at one place.
    let pages: Vec<String> = (0..12)
        .map(|i| {
            let head = match i {
                4 => "BT /F1 12 Tf 60 760 Td (SECTION FIELD NOTES) Tj ET ",
                5 => "BT /F1 12 Tf 250 700 Td (SECTION FIELD NOTES) Tj ET ",
                6 => "BT /F1 12 Tf 420 40 Td (SECTION FIELD NOTES) Tj ET ",
                _ => "",
            };
            format!("{head}{}", body(i))
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages)).expect("open");
    for page in 4..=6 {
        let md = doc.to_markdown(page, &strip()).expect("markdown");
        assert!(md.contains("FIELD NOTES"), "page {page}:\n{md}");
    }
}

#[test]
fn test_a_running_head_in_large_type_reaching_below_the_band_is_stripped() {
    // 40 pt type with its baseline at 650: the line's top is inside the
    // page's top band, its foot below it.
    let pages: Vec<String> = (0..4)
        .map(|i| format!("BT /F1 40 Tf 72 650 Td (DAILY LEDGER) Tj ET {}", body(i)))
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages)).expect("open");
    for page in 1..4 {
        let md = doc.to_markdown(page, &strip()).expect("markdown");
        assert!(!md.contains("DAILY LEDGER"), "page {page}:\n{md}");
        assert!(md.contains(&format!("report on page {page}")), "page {page}:\n{md}");
    }
}

#[test]
fn test_a_section_head_alternating_between_facing_pages_is_stripped() {
    let pages: Vec<String> = (0..12)
        .map(|i| {
            let head = match i {
                4 | 6 => "BT /F1 12 Tf 60 760 Td (SECTION FIELD NOTES) Tj ET ",
                5 | 7 => "BT /F1 12 Tf 420 760 Td (SECTION FIELD NOTES) Tj ET ",
                _ => "",
            };
            format!("{head}{}", body(i))
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages)).expect("open");
    for page in 4..=7 {
        let md = doc.to_markdown(page, &strip()).expect("markdown");
        assert!(!md.contains("FIELD NOTES"), "page {page}:\n{md}");
    }
}

#[test]
fn test_a_table_header_row_reaching_into_the_band_on_a_few_pages_is_kept() {
    // A table runs over pages 4 to 6 and repeats its header row at the top
    // of each; the row reaches into the head band from the body below.
    let pages: Vec<String> = (0..12)
        .map(|i| {
            let header = if (4..=6).contains(&i) {
                "BT /F1 14 Tf 72 664 Td (Item Quantity Price) Tj ET "
            } else {
                ""
            };
            format!("{header}{}", body(i))
        })
        .collect();
    let doc = PdfDocument::from_bytes(pdf(&pages)).expect("open");
    for page in 4..=6 {
        let md = doc.to_markdown(page, &strip()).expect("markdown");
        assert!(md.contains("Item Quantity Price"), "page {page}:\n{md}");
    }
}
