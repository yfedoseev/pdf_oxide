//! A paragraph set between two rows of plots keeps its words on every
//! surface.
//!
//! The spatial detector reads the tick labels of plots set side by side as
//! a grid. When a paragraph sits between one row of plots and the next, the
//! grid's candidate region spans the paragraph, and the paragraph's words
//! that fall in the grid's column bands become cells: on olmOCR-bench's
//! `2503.07617_pg27` the table was emitted with `perturbation`, `disturbed`,
//! `two` and `which` among its tick labels and the paragraph lost them —
//! `Thus, we add a small ξDarcy`. v0.3.78 found no table there.
//!
//! A table's rows are its own (ISO 32000-1:2008 §14.8.4.3.4): a cell whose
//! row carries the page's letters both left of the table and right of it
//! sits on a line that runs through the table, and the table is dropped.
//!
//! **A guard, not the red-baseline evidence.** This page has the shape —
//! two framed plots with tick labels, a paragraph of six lines beneath them,
//! two more plots beneath the paragraph, the tick-label columns inside the
//! paragraph's measure — but its paragraph reaches the detector as one run
//! per line (the extractor merges the words this page draws one `Tj` each),
//! and a line run is too wide for a tick-label column to claim; the
//! reporter's page reaches it one run per word (pdfTeX `TJ` arrays with a
//! kern for every word space) and that is what the grid swallows. The gate
//! itself is proven red to green by the unit test beside it in
//! `document.rs`; what is guarded here is the outcome the issue names.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Helvetica advance widths at 1000 units/em (the AFM) for the glyphs used
/// here.
fn advance(c: char) -> f32 {
    match c {
        'a' | 'b' | 'd' | 'e' | 'g' | 'h' | 'n' | 'o' | 'p' | 'q' | 'u' => 556.0,
        'c' | 'k' | 's' | 'v' | 'x' | 'y' | 'z' => 500.0,
        'f' | 't' => 278.0,
        'r' => 333.0,
        'i' | 'j' | 'l' => 222.0,
        'm' => 833.0,
        'w' => 722.0,
        'A' | 'E' | 'P' | 'S' | 'V' | 'Y' => 667.0,
        'F' | 'T' => 611.0,
        'C' | 'D' | 'H' | 'N' | 'R' | 'U' => 722.0,
        'G' | 'O' | 'Q' => 778.0,
        'M' => 833.0,
        'W' => 944.0,
        'I' => 278.0,
        'L' => 556.0,
        '0'..='9' => 556.0,
        '(' | ')' => 333.0,
        '.' | ',' | ' ' => 278.0,
        _ => 556.0,
    }
}

const SIZE: f32 = 10.0;

fn width(s: &str) -> f32 {
    s.chars().map(|c| advance(c) / 1000.0 * SIZE).sum()
}

fn run(x: f32, y: f32, size: f32, text: &str) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// One framed plot: a stroked rectangle, five y-axis tick labels down its
/// left edge and five x-axis tick labels under it, at 7 pt.
fn plot(x: f32, y: f32, w: f32, h: f32) -> String {
    let mut c = format!("0.5 w {x:.2} {y:.2} {w:.2} {h:.2} re S\n");
    for (i, t) in ["1", "0.8", "0.6", "0.4", "0.2"].iter().enumerate() {
        c.push_str(&run(x - 16.0, y + h - 6.0 - (h - 10.0) * i as f32 / 4.0, 7.0, t));
    }
    for (i, t) in ["0", "0.5", "1", "1.5", "2"].iter().enumerate() {
        c.push_str(&run(x + 4.0 + (w - 16.0) * i as f32 / 4.0, y - 9.0, 7.0, t));
    }
    c
}

/// The `i`th pseudo-word: `i` spelt in letters, padded to a length that
/// cycles through 2..9. Every word is distinct, so a line matches the
/// surface in one place only.
fn word(i: usize) -> String {
    let mut n = i;
    let mut w = String::new();
    loop {
        w.push((b'a' + (n % 26) as u8) as char);
        n /= 26;
        if n == 0 {
            break;
        }
    }
    let len = 2 + (i * 5) % 8;
    while w.chars().count() < len {
        w.push('x');
    }
    w
}

/// The paragraph: six lines of fourteen distinct pseudo-words, each about
/// 470 pt long from x = 72, so every one runs across the plots' tick-label
/// columns.
fn prose_lines() -> Vec<String> {
    (0..6)
        .map(|l| {
            (0..14)
                .map(|i| word(100 * l + i))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn prose(y: f32, text: &str) -> String {
    let space = advance(' ') / 1000.0 * SIZE;
    let mut out = String::new();
    let mut x = 72.0;
    for word in text.split(' ') {
        out.push_str(&run(x, y, SIZE, word));
        x += width(word) + space;
    }
    out
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    let (w, h) = (150.0, 110.0);
    // Two plots across the top, their frames at x = 150 and 330.
    for x in [150.0, 330.0] {
        c.push_str(&plot(x, 600.0, w, h));
    }
    // The paragraph between the rows of plots.
    for (i, l) in prose_lines().iter().enumerate() {
        c.push_str(&prose(540.0 - 12.0 * i as f32, l));
    }
    // Two more plots beneath it.
    for x in [150.0, 330.0] {
        c.push_str(&plot(x, 330.0, w, h));
    }
    build_page(&c)
}

/// The surface's words, one space apart, with markup and punctuation
/// removed.
fn words(surface: &str) -> String {
    surface
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn test_the_paragraph_keeps_its_words_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for (name, surface) in [("text", &text), ("markdown", &md), ("html", &html)] {
        let flat = words(surface);
        for line in prose_lines() {
            let line = words(&line);
            assert!(
                flat.contains(&line),
                "{name}: the line {line:?} lost words to a table of tick labels; got\n{surface}"
            );
        }
    }
}

/// Minimal single-content-stream page writer.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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
