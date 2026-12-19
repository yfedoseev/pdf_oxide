//! In a Tagged PDF a hyphen at a line end is kept when the lines join.
//!
//! ISO 32000-1 §14.8.2.2.3: in Tagged PDF an incidental word division is a
//! soft hyphen (U+00AD), "distinct from an ordinary hard hyphen" (U+002D),
//! and the producer "shall distinguish explicitly between soft and hard
//! hyphens so that the consumer does not have to guess". A line ending in
//! U+002D before a lowercase word was read as a wrap in every document and
//! its hyphen deleted: `frozen-` / `thawed` became `frozenthawed`. On a page
//! of a marked document the hyphen now stays — unless the document shows
//! its producer divides words with U+002D (many marked files write every
//! wrap so), by breaking at a line-end hyphen a word it also draws whole.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A paragraph whose first line ends `frozen-` and whose second starts
/// `thawed`, then, when `soft`, a line with a soft hyphen (WinAnsi 0xAD);
/// the catalog carries `mark_info`.
fn pdf_with(mark_info: &str, soft: bool) -> Vec<u8> {
    let third = if soft {
        " 0 -28 Td (A co\\255operative trial.) Tj"
    } else {
        ""
    };
    let content = format!(
        "BT /F1 12 Tf 72 700 Td (The samples were stored frozen-) Tj \
         0 -14 Td (thawed before every assay was run.) Tj{third} ET"
    );
    let objects = [
        format!("<< /Type /Catalog /Pages 2 0 R {mark_info} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn outputs(mark_info: &str, soft: bool) -> [String; 3] {
    let doc = PdfDocument::from_bytes(pdf_with(mark_info, soft)).unwrap();
    let opts = ConversionOptions::default();
    [
        doc.extract_text(0).unwrap(),
        doc.to_markdown(0, &opts).unwrap(),
        doc.to_html(0, &opts).unwrap(),
    ]
}

#[test]
fn test_a_marked_document_keeps_its_line_end_hyphen() {
    for soft in [true, false] {
        for out in outputs("/MarkInfo << /Marked true >>", soft) {
            assert!(out.contains("frozen-thawed"), "{soft}: {out}");
        }
    }
}

/// **The controls.** Unmarked, or marked with /Suspects, the hyphen is read
/// as a wrap as before.
#[test]
fn test_an_unmarked_or_suspect_document_joins_the_wrap() {
    for (mark_info, soft) in [
        ("", true),
        ("", false),
        ("/MarkInfo << /Marked true /Suspects true >>", true),
    ] {
        for out in outputs(mark_info, soft) {
            assert!(out.contains("frozenthawed"), "{mark_info} {soft}: {out}");
        }
    }
}

/// A marked document of two pages: the first sets a soft hyphen and draws
/// `income` whole, the second wraps that word at a U+002D, as producers that
/// set both do. A soft hyphen on another page does not vouch for this one,
/// and the word drawn whole shows the producer divides at U+002D: the wrap
/// on the second page joins.
#[test]
fn test_a_soft_hyphen_on_another_page_does_not_keep_this_pages_wrap_hyphen() {
    let first = "BT /F1 12 Tf 72 700 Td (A co\\255operative trial of income rules.) Tj ET";
    let second = "BT /F1 12 Tf 72 700 Td (The report counts household in-) Tj \
                  0 -14 Td (come for every state in the year.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 5 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 6 0 R \
         /Resources << /Font << /F1 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{first}\nendstream", first.len()),
        format!("<< /Length {} >>\nstream\n{second}\nendstream", second.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(1).unwrap();
    assert!(text.contains("income"), "{text}");
}
