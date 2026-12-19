//! In a Tagged PDF a hyphen at a line end is the word's own unless the
//! document shows it divides words with U+002D.
//!
//! ISO 32000-1 §14.8.2.2.3: in Tagged PDF an incidental word division is a
//! soft hyphen (U+00AD), and the producer "shall distinguish explicitly
//! between soft and hard hyphens so that the consumer does not have to
//! guess". A compound wrapped at its own hyphen (`self-` / `contained`) on a
//! page with no soft hyphen was joined as `selfcontained`.
//!
//! Many marked files still divide ordinary words with U+002D. Such a
//! document shows it: a word broken at a line-end hyphen that it also draws
//! whole inside a line (`tempera-` / `ture` and `temperature`). There the
//! declaration is not kept and a line-end hyphen is read as a wrap, as in an
//! unmarked document.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// One tagged page: a `P` element owning MCID 0, which holds `lines`, set
/// 14 points apart.
fn tagged_page(lines: &[&str]) -> Vec<u8> {
    let mut content = String::from("/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td");
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            content.push_str(" 0 -14 Td");
        }
        content.push_str(&format!(" ({line}) Tj"));
    }
    content.push_str(" ET EMC");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> \
         /StructTreeRoot 6 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 800] /Contents 4 0 R \
         /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K 7 0 R /ParentTree 8 0 R >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>".to_string(),
        "<< /Nums [0 [7 0 R]] >>".to_string(),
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

fn outputs(lines: &[&str]) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(tagged_page(lines)).unwrap();
    let opts = ConversionOptions::default();
    [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// No soft hyphen on the page and no word divided at U+002D anywhere: the
/// hyphen is the compound's.
#[test]
fn test_a_compound_wrapped_at_its_hyphen_keeps_the_hyphen_on_a_tagged_page() {
    let lines = [
        "The new layout keeps every panel fully self-",
        "contained, so each one can be moved or",
        "printed on its own sheet.",
    ];
    for (surface, out) in outputs(&lines) {
        assert!(out.contains("self-contained"), "{surface}: hard hyphen removed: {out:?}");
        assert!(!out.contains("selfcontained"), "{surface}: {out:?}");
    }
}

/// **The control.** The same tagged page also breaks `tempera-` / `ture`
/// and draws `temperature` whole inside a line: its producer divides words
/// with U+002D, so its line-end hyphens are wraps.
#[test]
fn test_a_tagged_page_that_divides_words_at_a_hyphen_joins_its_wraps() {
    let lines = [
        "Each panel was held at a fixed tempera-",
        "ture for an hour; the temperature log was",
        "kept by hand, and the readings were care-",
        "fully checked against the probe on every run.",
    ];
    for (surface, out) in outputs(&lines) {
        assert!(out.contains("temperature for"), "{surface}: wrap not joined: {out:?}");
        assert!(!out.contains("tempera-ture"), "{surface}: {out:?}");
        assert!(out.contains("carefully"), "{surface}: wrap not joined: {out:?}");
    }
}
