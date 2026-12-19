//! A link region that ends inside a word anchors the whole word, not a slice
//! of it.
//!
//! A link anchors the glyphs whose centres its `/Rect` holds (ISO 32000-1:2008
//! §12.5.6.5 gives the annotation's active area as that rectangle). A
//! producer that places link annotations over pictures lets a rectangle's
//! edge fall across a line of text, so the edge cut a word: Markdown wrote
//! `PNG Alpha [Channel Sample test PNG Alpha C](…)hannel` and HTML split
//! `Alpha` into `A` and `lpha`. A word the region reaches is one link target;
//! the anchor grows to the word's edges and never divides it.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // One line of 18 pt Helvetica; the link rect runs from inside "Channel"
    // (x ≈ 150) to inside "Alpha" (x ≈ 330).
    let content = "BT /F1 18 Tf 45 700 Td (Sample test PNG Alpha Channel Sample test PNG Alpha Channel) Tj ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Link /Rect [150 690 330 720] /Border [0 0 0] \
         /A << /S /URI /URI (http://www.tcpdf.org) >> >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// The visible words of a surface, with its markup and link targets removed.
fn words(out: &str) -> Vec<String> {
    let no_targets = out.replace("](http://www.tcpdf.org)", " ");
    let no_tags: String = {
        let mut s = String::new();
        let mut in_tag = false;
        for c in no_targets.chars() {
            match c {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => s.push(c),
                _ => {},
            }
        }
        s
    };
    no_tags
        .split(|c: char| c.is_whitespace() || matches!(c, '[' | ']' | '#' | '*'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

#[test]
fn test_a_link_region_ending_inside_a_word_anchors_the_whole_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let expected: Vec<String> = "Sample test PNG Alpha Channel Sample test PNG Alpha Channel"
        .split(' ')
        .map(str::to_string)
        .collect();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(out.contains("http://www.tcpdf.org"), "{surface}: the link is lost: {out}");
        assert_eq!(words(&out), expected, "{surface} split a word at the link's edge: {out}");
    }
}
