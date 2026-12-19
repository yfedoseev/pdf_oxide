//! A link annotation anchors only the glyphs its region covers.
//!
//! A `/Link`'s `/Rect` (or `/QuadPoints`, §12.5.6.5) marks an area of the
//! page; the text it links is the text drawn inside it. The converters
//! attached a link to every span that overlapped its region — and a span is
//! a whole run, often a whole line — so a link over two words of a line
//! anchored the line: on pdf.js's Wikipedia page `[Mozilla
//! Corporationafter](…/Mozilla_Corporation)`, the word after the link glued
//! to its label because the run's text was cut nowhere, and the whole
//! sentence before it carried the previous link. A span that a region
//! covers in part is now split at the glyphs the region covers, using the
//! per-glyph positions the extractor records, so the anchor is the linked
//! words and the words either side keep their own runs and their spaces.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const URI: &str = "https://example.org/corporation";

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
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

/// Helvetica advances (AFM, 1000/em) for the line's characters.
fn advance(s: &str, size: f32) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'j' | 'l' | 'I' | '.' | ',' => 222.0,
            ' ' | 't' | 'f' => 278.0,
            'r' => 333.0,
            'c' | 's' | 'z' | 'y' | 'k' | 'v' | 'x' => 500.0,
            'T' | 'L' | 'Z' => 611.0,
            'C' | 'D' | 'G' | 'O' | 'Q' => 722.0,
            'm' | 'w' | 'M' | 'W' => 833.0,
            _ => 556.0,
        })
        .map(|w| w / 1000.0 * size)
        .sum()
}

const LINE: &str = "The harbour is kept by the Lantern Guild after its long opening";
const LINKED: &str = "Lantern Guild";

/// One line of Helvetica 12 pt with a link over each of `links`' words.
fn page_with_links(links: &[(&str, &str)]) -> Vec<u8> {
    let (x0, y, size) = (60.0, 700.0, 12.0);
    let content = format!("BT /F1 {size} Tf 1 0 0 1 {x0} {y} Tm ({LINE}) Tj ET\n");
    let annot_refs: Vec<String> = (0..links.len()).map(|i| format!("{} 0 R", 6 + i)).collect();
    let mut objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [{}] >>",
            annot_refs.join(" ")
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    for (word, uri) in links {
        let before = &LINE[..LINE.find(word).unwrap()];
        let lx0 = x0 + advance(before, size);
        let lx1 = lx0 + advance(word, size);
        objs.push(
            format!(
                "<< /Type /Annot /Subtype /Link /Rect [{lx0:.2} {} {lx1:.2} {}] \
                 /A << /S /URI /URI ({uri}) >> /Border [0 0 0] >>",
                y - 2.0,
                y + 10.0
            )
            .into_bytes(),
        );
    }
    build(&objs)
}

fn page() -> Vec<u8> {
    page_with_links(&[(LINKED, URI)])
}

#[test]
fn test_two_links_a_space_apart_keep_the_space_between_them() {
    // Two regions over neighbouring words: the space between the words
    // belongs to neither anchor and is not lost between them.
    const SECOND: &str = "https://example.org/corp";
    let doc = PdfDocument::from_bytes(page_with_links(&[("Lantern", URI), ("Guild", SECOND)]))
        .expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let flat: String = md.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains(&format!("the [Lantern]({URI}) [Guild]({SECOND}) after")),
        "each word is its own anchor and the space between them stays; got:\n{md}"
    );
}

#[test]
fn test_the_markdown_link_labels_the_linked_words_only() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let flat: String = md.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains(&format!("the [{LINKED}]({URI}) after its long opening")),
        "the link labels its two words and the words either side keep their spaces; got:\n{md}"
    );
}

#[test]
fn test_the_html_anchor_covers_the_linked_words_only() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let start = html.find("<a ").expect("an anchor is emitted");
    let rest = &html[start..];
    let gt = rest.find('>').unwrap();
    let end = rest.find("</a>").unwrap();
    let anchor = rest[gt + 1..end].trim();
    assert_eq!(anchor, LINKED, "the anchor is the linked words; html:\n{html}");
}
