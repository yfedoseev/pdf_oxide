//! A two-column OCR layer that sets each word's baseline with `Ts` reads its
//! rows whole on every surface.
//!
//! An OCR engine that fits a baseline to every word writes the text layer
//! one `Tj` per word, `Td` to the word's x and `Ts` for the distance its
//! fitted baseline sits off the line's — a point or two on body text, more
//! where the scan is skewed or the type is large. Since a07e2d9d the rise
//! is part of the glyph's reported position, as ISO 32000-1:2008 §9.3.7 says
//! it is, and so two words of one row can report baselines a few points
//! apart. `reorder_column_major_with_bands`, which `.md` and `.html` reach
//! through `reorder_two_column_prose`, keyed its rows on that risen
//! position: the words of a row fell into different 3 pt bands and the
//! column emit — band, then x — put the end of a line before its start. An
//! Internet Archive newspaper page (`IA_0047_20200204.pdf`, 5,966 `Ts`
//! operators) read `had possessed this This` and `asdoctrinepreached` where
//! v0.3.78 read the rows whole.
//!
//! A row is keyed on its default baseline — the reported position with the
//! rise taken out — the rule an earlier report gave the `.text` sort.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Helvetica advance widths at 1000 units/em (the AFM) for the glyphs used
/// here, so consecutive words sit a real word space apart.
fn advance(c: char) -> f32 {
    match c {
        'a' | 'b' | 'd' | 'e' | 'g' | 'h' | 'n' | 'o' | 'p' | 'q' | 'u' => 556.0,
        'c' | 'k' | 's' | 'v' | 'x' | 'y' | 'z' => 500.0,
        'f' | 't' => 278.0,
        'r' => 333.0,
        'i' | 'j' | 'l' => 222.0,
        'm' => 833.0,
        'w' => 722.0,
        'A' | 'E' | 'P' | 'V' => 667.0,
        'F' | 'T' => 611.0,
        'C' | 'D' | 'H' | 'N' | 'R' | 'U' => 722.0,
        'M' => 833.0,
        'W' => 944.0,
        'J' => 500.0,
        'I' => 278.0,
        'L' => 556.0,
        '.' | ',' | ' ' => 278.0,
        _ => 556.0,
    }
}

const SIZE: f32 = 10.0;
const LEADING: f32 = 12.0;

/// The fitted-baseline offsets the engine writes for the words of a line,
/// in order: a wave of 1.2 pt steps, the shape a skewed scan gives it. Each
/// step is more than the extractor's 1 pt same-line merge window, so the
/// words reach the reorderer as separate runs, as they do on the reporter's
/// page.
const RISES: [f32; 5] = [0.0, 1.2, 2.4, 3.6, 4.8];

/// The two columns' lines. Every line has five words so that each rise in
/// `RISES` is used once per line.
const LEFT: [&str; 12] = [
    "The council met on Monday",
    "to hear the water report",
    "and the members voted to",
    "extend the main along the",
    "river road before winter.",
    "Work will begin in March",
    "when the ground has thawed",
    "and the crews are free of",
    "the bridge repairs. A bond",
    "issue will cover the cost",
    "of the pipe and the labor",
    "over the next three years.",
];
const RIGHT: [&str; 12] = [
    "Farmers in the north end",
    "report a good stand of corn",
    "despite the dry weeks in",
    "June. The county fair opens",
    "on the ninth with a larger",
    "poultry show than last year",
    "and a new hall for the",
    "school exhibits. Trains will",
    "stop at the grounds on the",
    "hour and the fare is set at",
    "ten cents each way for the",
    "week of the fair this year.",
];

/// One line as the engine writes it: a text object, `Td` to the line, then
/// for each word `Ts` to its fitted baseline, `Td` to its x, and the word.
fn line(x0: f32, y: f32, text: &str) -> String {
    let space = advance(' ') / 1000.0 * SIZE;
    let mut out = format!("BT /F1 {SIZE} Tf {x0:.2} {y:.2} Td\n");
    let mut x = x0;
    let mut last_x = x0;
    for (i, word) in text.split(' ').enumerate() {
        let rise = RISES[i % RISES.len()];
        out.push_str(&format!("{rise:.2} Ts {:.2} 0 Td ({word}) Tj\n", x - last_x));
        last_x = x;
        x += word
            .chars()
            .map(|c| advance(c) / 1000.0 * SIZE)
            .sum::<f32>()
            + space;
    }
    out.push_str("ET\n");
    out
}

/// Two columns of twelve lines, the left at x=60 and the right at x=330,
/// a 30 pt gutter between the left column's longest line and the right's
/// margin.
fn page() -> Vec<u8> {
    let mut c = String::new();
    for (i, l) in LEFT.iter().enumerate() {
        c.push_str(&line(60.0, 700.0 - LEADING * i as f32, l));
    }
    for (i, l) in RIGHT.iter().enumerate() {
        c.push_str(&line(330.0, 700.0 - LEADING * i as f32, l));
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
fn test_every_row_reads_whole_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for (name, surface) in [("text", &text), ("markdown", &md), ("html", &html)] {
        let flat = words(surface);
        for row in LEFT.iter().chain(RIGHT.iter()) {
            let row = words(row);
            assert!(
                flat.contains(&row),
                "{name}: the row {row:?} was shuffled by its words' text rise; got\n{surface}"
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
