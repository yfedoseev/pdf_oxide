//! Text set small is read whole: the same words on two lines are two lines'
//! words, however close the lines are in points.
//!
//! A page of rows of the same short word, one word per text object, set at
//! sizes from 1 pt to 36 pt with a leading of 1.2 to 2 em. Expected: every
//! letter is read at every size, through the text, the Markdown and the spans.
//! Two copies of one word count as one drawing only on one baseline; a
//! distance fixed in points (2 pt) is more than a line of 1 pt text, so the
//! words of neighbouring lines were taken for copies and every other line
//! was lost.
//!
//! ISO 32000-1:2008 §9.3.2 scales every text-space distance by the font size;
//! nothing in the page tells a 1 pt line from a 10 pt one but that scale.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const WORDS: usize = 800;

fn page(size: f32, leading: f32) -> Vec<u8> {
    let lead = size * leading;
    let rows = WORDS.div_ceil(40);
    let height = 72 + (rows as f32 * lead) as usize;
    let advance = size * 1.4;
    let mut c = String::new();
    for k in 0..WORDS {
        let x = 20.0 + advance * (k % 40) as f32;
        let y = height as f32 - 36.0 - lead * (k / 40) as f32;
        c.push_str(&format!("BT /F1 {size} Tf {x:.3} {y:.3} Td (ab) Tj ET\n"));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {height}] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn letters(s: &str) -> usize {
    s.chars().filter(|c| c.is_ascii_lowercase()).count()
}

#[test]
fn test_every_letter_is_read_at_every_size() {
    let mut wrong = Vec::new();
    for size in [1.0f32, 1.5, 2.0, 4.0, 8.0, 12.0, 24.0, 36.0] {
        for leading in [1.2f32, 1.5, 2.0] {
            let doc = PdfDocument::from_bytes(page(size, leading)).expect("open");
            let text = letters(&doc.extract_text(0).expect("text"));
            let md = letters(
                &doc.to_markdown(0, &ConversionOptions::default())
                    .expect("md"),
            );
            let spans: usize = doc
                .extract_spans(0)
                .expect("spans")
                .iter()
                .map(|s| letters(&s.text))
                .sum();
            if (text, md, spans) != (2 * WORDS, 2 * WORDS, 2 * WORDS) {
                wrong.push(format!("{size} pt, {leading} em: text {text}, md {md}, spans {spans}"));
            }
        }
    }
    assert!(wrong.is_empty(), "of {} letters:\n{}", 2 * WORDS, wrong.join("\n"));
}
