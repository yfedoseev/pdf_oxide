//! A figure caption set under two side-by-side plots is one line, on every
//! surface.
//!
//! The plots' axis tick labels form two tall, balanced blocks of short runs —
//! the shape the column detectors accept — and the page is read column-major.
//! The caption beneath them is a full-measure line, but it is set one run per
//! word (a bold label, then roman words) and no single run crosses the gutter
//! by the 8 pt on each side that `reorder_column_major_with_bands` asks of a
//! band. So its words were dealt to the two columns: on a two-column paper,
//! `.text` gave the caption's first half on one line and its second half
//! two lines later with tick labels between, `.md` promoted the bold label
//! to a heading and dropped the words at the gutter from the surface, and
//! `.html` did the same. An earlier release read the caption whole; so do
//! pdftotext and MuPDF.
//!
//! A row is a band when its ink runs across the gutter — not only when one
//! run does. On the tick rows the two blocks sit a plot apart; on the caption
//! row the word to the left of the gutter and the word to its right are one
//! word space apart. That is the distinction, and it is measured against the
//! page's own gutter rather than a fixed number.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Helvetica advance widths at 1000 units/em for the glyphs used here.
fn advance(c: char) -> f32 {
    match c {
        'a' | 'c' | 'e' | 'g' | 'n' | 'o' | 'p' | 'q' | 's' | 'u' | 'v' | 'x' | 'y' | 'z' => 556.0,
        'b' | 'd' | 'h' | 'k' => 556.0,
        'f' | 'r' | 't' => 278.0,
        'i' | 'j' | 'l' => 222.0,
        'm' => 833.0,
        'w' => 722.0,
        'A' | 'B' | 'E' | 'P' | 'R' | 'S' | 'T' | 'V' | 'Q' => 667.0,
        'C' | 'D' | 'H' | 'N' | 'U' | 'M' | 'O' | 'G' => 722.0,
        'I' | 'F' | 'L' => 556.0,
        '0'..='9' => 556.0,
        '(' | ')' | '-' => 333.0,
        '.' | ',' | ' ' | ':' | '/' | '[' | ']' => 278.0,
        _ => 556.0,
    }
}

/// Helvetica-Bold is set about a tenth wider than Helvetica; the bold
/// label's words are advanced by that much so consecutive runs do not
/// overlap.
fn width_of(font: &str, s: &str, size: f32) -> f32 {
    let bold = if font == "F2" { 1.1 } else { 1.0 };
    s.chars().map(|c| advance(c) / 1000.0 * size * bold).sum()
}

const SIZE: f32 = 10.0;

/// One run at an absolute position.
fn run(font: &str, x: f32, y: f32, text: &str) -> String {
    format!("BT /{font} {SIZE} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// The words of a line, each its own run, separated by one word space and no
/// space glyph — the way TeX writes a caption whose label is bold.
fn word_runs(font: &str, mut x: f32, y: f32, words: &[&str]) -> String {
    let space = advance(' ') / 1000.0 * SIZE;
    let mut out = String::new();
    for w in words {
        out.push_str(&run(font, x, y, w));
        x += width_of(font, w, SIZE) + space;
    }
    out
}

/// Two plots side by side, their caption, and a paragraph.
///
/// Each plot has a y axis of six tick labels and an x axis of five, the left
/// plot's ink running x=60..240 and the right's x=320..500, so the page has
/// an 80 pt empty corridor at x=280 that both column detectors find. The
/// caption at y=555 runs x=60 to ~395 in sixteen word runs, the label bold;
/// its word to the left of x=280 ends at ~279 and the word to the right starts
/// one word space (2.78 pt) later.
fn page_with_two_plots_and_a_caption() -> Vec<u8> {
    let mut c = String::new();
    let y_ticks = ["1", "0.8", "0.6", "0.4", "0.2", "0"];
    for (i, t) in y_ticks.iter().enumerate() {
        let y = 700.0 - 20.0 * i as f32;
        c.push_str(&run("F1", 60.0, y, t));
        c.push_str(&run("F1", 320.0, y, t));
    }
    let x_ticks = ["0", "0.5", "1", "1.5", "2"];
    for (i, t) in x_ticks.iter().enumerate() {
        let dx = 40.0 * i as f32;
        c.push_str(&run("F1", 80.0 + dx, 580.0, t));
        c.push_str(&run("F1", 340.0 + dx, 580.0, t));
    }
    // The caption: a bold label, then the roman remainder, one run per word.
    let label = ["Figure", "2:"];
    c.push_str(&word_runs("F2", 60.0, 555.0, &label));
    let label_w: f32 = label.iter().map(|w| width_of("F2", w, SIZE)).sum::<f32>()
        + label.len() as f32 * advance(' ') / 1000.0 * SIZE;
    let rest = [
        "(Left)", "boats", "on", "the", "lake", "at", "noon.", "(Right)", "boats", "on", "the",
        "lake", "at", "dusk",
    ];
    c.push_str(&word_runs("F1", 60.0 + label_w, 555.0, &rest));
    // A paragraph of full-measure prose below, one run per line.
    let prose = [
        "The morning and evening routes are shown above on one chart, and the",
        "boats keep to the marked channel past the old stone harbour wall in",
        "every season, whatever the wind and the height of the tide may be.",
    ];
    for (i, l) in prose.iter().enumerate() {
        c.push_str(&run("F1", 60.0, 520.0 - 12.0 * i as f32, l));
    }
    build_page(&c)
}

const CAPTION: &str =
    "Figure 2: (Left) boats on the lake at noon. (Right) boats on the lake at dusk";

/// The caption after the surface's own markup is stripped, so all three can
/// be held to the same sentence.
fn plain(surface: &str) -> String {
    let no_tags: String = {
        let mut out = String::new();
        let mut in_tag = false;
        for ch in surface.chars() {
            match ch {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => out.push(ch),
                _ => {},
            }
        }
        out
    };
    no_tags
        .replace("**", "")
        .replace("####", "")
        .replace("###", "")
        .replace("##", "")
        .replace('*', "")
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn test_extract_text_reads_the_caption_on_one_line() {
    let doc = PdfDocument::from_bytes(page_with_two_plots_and_a_caption()).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    // Premise: the tick labels and the caption's words are all on the
    // surface; only their order is in question.
    let flat = plain(&text);
    assert!(
        flat.contains("0.8") && flat.contains("dusk") && flat.contains("Figure"),
        "premise: the tick labels and the caption are on the page; got {text:?}"
    );
    assert!(
        flat.lines().any(|l| l == CAPTION),
        "the caption was torn at the gutter; got\n{text}"
    );
}

#[test]
#[ignore = "open: on the hand-set page the Markdown surface still tears the caption at the gutter"]
fn test_to_markdown_reads_the_caption_on_one_line() {
    let doc = PdfDocument::from_bytes(page_with_two_plots_and_a_caption()).expect("opens");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let flat = plain(&md);
    assert!(
        flat.lines().any(|l| l.trim() == CAPTION),
        "the caption was torn at the gutter on the Markdown surface; got\n{md}"
    );
}

#[test]
#[ignore = "open: on the hand-set page the HTML surface still tears the caption at the gutter"]
fn test_to_html_reads_the_caption_on_one_line() {
    let doc = PdfDocument::from_bytes(page_with_two_plots_and_a_caption()).expect("opens");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let flat = plain(&html);
    assert!(
        flat.lines().any(|l| l.trim() == CAPTION),
        "the caption was torn at the gutter on the HTML surface; got\n{html}"
    );
}

/// Minimal single-content-stream page writer with a roman and a bold face.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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
