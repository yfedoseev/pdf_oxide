//! A code listing numbered on every other line reads each of its lines
//! whole and in order.
//!
//! The numbers stand in a strip a gutter left of the code. The code is drawn
//! a few tokens to a run, letter-spaced, so no run beside a number is as long
//! as the gutter, though each line is; and every few lines a comment and a
//! label stand at the margin while the statements around them are indented.
//! Whether the strip is read as a rail or among the code, no line may be cut
//! by another.

use pdf_oxide::PdfDocument;

const SIZE: f32 = 8.0;
/// Courier's advance, in em.
const ADVANCE: f32 = 0.6;
const LEADING: f32 = 9.5;
const NUMBER_X: f32 = 58.6;
const MARGIN_X: f32 = 92.8;
const INDENT_X: f32 = 113.0;
/// How many lines the listing runs to: a page of them.
const LINE_COUNT: usize = 60;

/// Line `n` of the listing: where it starts, and its runs left to right.
/// Statements are indented and carry a letter-spaced comment drawn a word
/// or two to a run; every twelfth pair of lines is a comment at the margin
/// over a label.
fn line(n: usize) -> (f32, Vec<String>) {
    let spaced = |w: &str| {
        w.chars()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let words = [
        "slot", "value", "count", "table", "entry", "offset", "buffer", "state",
    ];
    let word = |k: usize| words[(n * 3 + k) % words.len()];
    match n % 12 {
        6 => (
            MARGIN_X,
            vec![
                format!("// Checks {} ", spaced("to")),
                format!("{} ", spaced("see")),
                format!("{} ", spaced("if")),
                format!("{} {} is ", spaced("the"), word(0)),
                format!("{} ", spaced("free")),
                format!("{} ", spaced("for")),
                "use".to_string(),
            ],
        ),
        7 => (MARGIN_X, vec![format!("next_{}{n} :", word(1))]),
        _ => (
            INDENT_X,
            vec![
                format!("mov e{}x , {}", ["a", "b", "c", "d"][n % 4], word(2)),
                format!("// {} our ", spaced("Keeps")),
                format!("{} ", spaced(word(3))),
                format!("{} ", spaced("in")),
                spaced(word(4)),
            ],
        ),
    }
}

fn page() -> Vec<u8> {
    let mut content = format!("BT /F1 {SIZE} Tf\n");
    for n in 0..LINE_COUNT {
        let y = 720.0 - LEADING * n as f32;
        if n % 2 == 1 {
            content.push_str(&format!("1 0 0 1 {NUMBER_X:.2} {y:.2} Tm ({}) Tj\n", 27 + n));
        }
        // Runs a little more than a space apart, as a letter-spaced
        // comment's are.
        let (mut x, runs) = line(n);
        for text in runs {
            content.push_str(&format!("1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj\n"));
            x += (text.len() as f32 + 1.6) * ADVANCE * SIZE;
        }
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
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

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Each line of code, white space collapsed, found in `out` after the one
/// before it.
fn lines_read_whole(out: &str) -> Result<(), String> {
    let flat = collapse(out);
    let mut from = 0;
    for n in 0..LINE_COUNT {
        let text = collapse(&line(n).1.join(" "));
        match flat[from..].find(&text) {
            Some(at) => from += at + text.len(),
            None => return Err(format!("line {n} {text:?} not read whole after byte {from}")),
        }
    }
    Ok(())
}

#[test]
fn test_a_code_listing_reads_each_line_whole_beside_its_line_numbers() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let out = doc.extract_text(0).unwrap();
    if let Err(e) = lines_read_whole(&out) {
        panic!("text: {e}\n{out}");
    }
}
