//! Right-to-left words drawn one show string each come out in reading order.
//!
//! A producer that draws a right-to-left line word by word places the words
//! left to right across the page — the last word first — and draws each
//! word's glyphs left to right too. The extractor puts each word's letters in
//! logical order (a three-letter word is too short for the geometric detector,
//! so the advance-sign fallback does it) and then merges the words of the line
//! into one span in x order. That is the visual order: the line comes out
//! word-reversed, on every surface, though every word in it is right.
//!
//! `نام استاندارد گری ريخته روش به شده توليد شمشال و شمشه` was the Farsi
//! form's `شمشه و شمشال توليد شده به روش ريخته گری`, in v0.3.78 as well.
//!
//! Merging in x order is right for a left-to-right line and backwards for a
//! right-to-left one. When every piece of a merged span is a right-to-left
//! word, the pieces are re-joined rightmost first.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Four three-letter words, `ABC` `DEF` `GHI` `JKL` in code, mapped to Arabic
/// letters through ToUnicode. Drawn as the page shows them: the last word at
/// the left margin, each word's glyphs left to right (last letter first).
fn document() -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                /CMapName /Custom def 1 begincodespacerange <20> <7E> endcodespacerange\n\
                12 beginbfchar <41> <0627> <42> <0628> <43> <062A> <44> <062B> <45> <062C> <46> <062D>\n\
                <47> <062E> <48> <062F> <49> <0630> <4A> <0631> <4B> <0632> <4C> <0633> endbfchar\n\
                endcmap CMapName currentdict /CMap defineresource pop end end\n";
    // Visual order, left to right: JKL, GHI, DEF, ABC — each drawn reversed,
    // one Helvetica word space (0.278 em = 3.9 pt at 14 pt) after the
    // previous word's last glyph, so the words merge into one line span the
    // way a producer's word-by-word output does.
    // Each word is its own text object, as a word processor writes them; in
    // one object the words would be one run and the geometric detector
    // would read the whole line at once.
    let content = "BT /F1 14 Tf 1 0 0 1 100 700 Tm (LKJ) Tj ET\n\
                   BT /F1 14 Tf 1 0 0 1 128 700 Tm (IHG) Tj ET\n\
                   BT /F1 14 Tf 1 0 0 1 157 700 Tm (FED) Tj ET\n\
                   BT /F1 14 Tf 1 0 0 1 189 700 Tm (CBA) Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>".to_vec(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()).into_bytes(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The line in reading order: the rightmost word first, each word's letters
/// in code order.
const LOGICAL: &str = "\u{0627}\u{0628}\u{062A} \u{062B}\u{062C}\u{062D} \u{062E}\u{062F}\u{0630} \u{0631}\u{0632}\u{0633}";

/// The surface's Arabic, one space between words, with its markup and every
/// other ASCII character removed.
fn words(surface: &str) -> String {
    surface
        .chars()
        .map(|c| if c.is_ascii() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn test_extract_text_reads_the_words_right_to_left() {
    let doc = PdfDocument::from_bytes(document()).expect("parses");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        words(&text).contains(LOGICAL),
        "the words came out in the order they sit on the page, not the order they are read; got {text:?}"
    );
}

#[test]
fn test_to_markdown_reads_the_words_right_to_left() {
    let doc = PdfDocument::from_bytes(document()).expect("parses");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        words(&md).contains(LOGICAL),
        "the Markdown surface has the words in page order, not reading order; got {md:?}"
    );
}

#[test]
fn test_to_html_reads_the_words_right_to_left() {
    let doc = PdfDocument::from_bytes(document()).expect("parses");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        words(&html).contains(LOGICAL),
        "the HTML surface has the words in page order, not reading order; got {html:?}"
    );
}
