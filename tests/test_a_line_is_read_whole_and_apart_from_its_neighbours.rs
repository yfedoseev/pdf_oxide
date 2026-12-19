//! A line is read whole, in order, and apart from the lines around it:
//! - a caption under two framed panels whose title is bold and whose rest
//!   is regular reads as one sentence, with nothing from the panels inside;
//! - a label set alone far below a paragraph is its own word;
//! - a centred block of lines on a tight leading keeps each line;
//! - a code line and the comment on its baseline (letters spread by `TJ`
//!   adjustments) are read together, line by line;
//! - a paragraph whose first line is indented reads its first line first.

#[allow(dead_code)]
#[path = "common/run_page.rs"]
mod run_page;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use run_page::{read, reads};

/// Two framed panels with short formulas in them, and under them the
/// caption: a regular label, a bold title, and the regular rest starting
/// where the title ends.
const CAPTION_UNDER_FRAMED_PANELS: &str = "\
R1\t12\t100\t300\t540\tm = 0.5
R1\t12\t100\t300\t520\tn = 0.25
R1\t12\t100\t420\t540\tp = 0.75
R1\t12\t100\t420\t520\tq = 1
re\t280\t510\t100\t50
re\t400\t510\t100\t50
R1\t10\t100\t72\t490\tFigure 3:
B1\t10\t100\t112\t490\tTwo small ponds
R1\t10\t100\t184\t490\t. The left pond is shallow, the other is deep.
";

const CAPTION: &str = "Figure 3: Two small ponds. The left pond is shallow, the other is deep";

#[test]
fn test_a_caption_under_framed_panels_is_read_whole() {
    for surface in ["text", "md"] {
        let out = read(CAPTION_UNDER_FRAMED_PANELS, surface);
        assert!(reads(&out, CAPTION), "{surface}: the caption reads whole:\n{out}");
    }
    let unframed: String = CAPTION_UNDER_FRAMED_PANELS
        .lines()
        .filter(|l| !l.starts_with("re\t"))
        .map(|l| format!("{l}\n"))
        .collect();
    let out = read(&unframed, "text");
    assert!(reads(&out, CAPTION), "no frames: the caption reads whole:\n{out}");
}

/// A ruled grid at a form's foot, a line of small print under it ending in
/// `possible.`, and a small label alone at the page's lower right a hundred
/// points below.
const LABEL_BELOW_A_PARAGRAPH: &str = "\
B0\t10\t100\t36\t230\tGarden plot request
re\t90\t150\t480\t0
re\t90\t100\t0\t50
re\t380\t100\t0\t50
R1\t8\t100\t100\t140\tI will keep the plot tidy and return the tools as soon as possible.
B0\t10\t100\t36\t80\tSigned
R1\t7\t100\t520\t38\tThen
";

#[test]
fn test_a_label_below_a_paragraph_is_not_glued_to_it() {
    for surface in ["text", "md"] {
        let out = read(LABEL_BELOW_A_PARAGRAPH, surface);
        assert!(!out.contains("possible.Then"), "{surface}: the label is its own word:\n{out}");
        assert!(
            reads(&out, "tools as soon as possible"),
            "{surface}: the line reads whole:\n{out}"
        );
        assert!(reads(&out, "Then"), "{surface}: the label is read:\n{out}");
    }
}

/// Helvetica advances (thousandths of an em) for the letters used below.
fn helvetica(s: &str, size: f32) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'l' | '.' => 222.0,
            ' ' | 't' | 'f' => 278.0,
            'r' => 333.0,
            'k' | 's' | 'v' | 'x' | 'y' | 'z' | 'c' => 500.0,
            'm' | 'w' | 'M' | 'W' => 833.0,
            'A' | 'B' | 'E' | 'K' | 'P' | 'R' | 'S' | 'V' | 'X' | 'Y' => 667.0,
            'C' | 'D' | 'G' | 'H' | 'N' | 'O' | 'Q' | 'U' => 722.0,
            'F' | 'T' | 'Z' => 611.0,
            'L' => 556.0,
            '@' => 1015.0,
            _ => 556.0,
        })
        .sum::<f32>()
        * size
        / 1000.0
}

const CENTRED_BLOCK: [(&str, f32); 4] = [
    ("Alma Ferris Lund", 12.0),
    ("Harbour College", 10.0),
    ("Western Shore", 10.0),
    ("alma@college.example", 10.0),
];

/// Two centred blocks side by side: a 12 pt name over three 10 pt lines,
/// each line 11.95 pt under the last.
fn centred_blocks() -> String {
    let mut rows = String::new();
    for centre in [150.0_f32, 320.0] {
        let mut y = 650.0_f32;
        for (line, size) in CENTRED_BLOCK {
            let x = centre - helvetica(line, size) / 2.0;
            rows.push_str(&format!("R0\t{size}\t100\t{x:.2}\t{y:.2}\t{line}\n"));
            y -= 11.95;
        }
    }
    rows
}

#[test]
fn test_each_line_of_a_centred_block_is_a_line_of_text() {
    let out = read(&centred_blocks(), "text");
    let lines: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    for (line, _) in CENTRED_BLOCK {
        assert_eq!(
            lines.iter().filter(|l| **l == line).count(),
            2,
            "{line:?} is a line of each block:\n{out}"
        );
    }
}

/// A page of the given content in Courier (`/F1`), Times-Italic (`/F2`)
/// and Helvetica (`/F3`).
fn stream_page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

/// `text` as a `TJ` array with every letter spread by `spread` thousandths.
fn spread(text: &str, spread: i32) -> String {
    let parts: Vec<String> = text
        .chars()
        .map(|c| match c {
            '(' | ')' | '\\' => format!("(\\{c})"),
            _ => format!("({c})"),
        })
        .collect();
    format!("[{}] TJ", parts.join(&format!(" {} ", -spread)))
}

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = ConversionOptions::default();
    vec![
        ("text", doc.extract_text(0).expect("text")),
        ("md", doc.to_markdown(0, &opts).expect("md")),
    ]
}

/// A listing in a small 8 pt type: a line number, the code, and on the same
/// baseline an italic comment with its letters spread.
fn listing() -> String {
    let mut c = String::new();
    for (k, (code, comment)) in [
        ("let boats = count(pier);", "boats at the pier"),
        ("let rain = gauge(roof);", "rain since dawn"),
        ("show(boats, rain);", "print both values"),
    ]
    .iter()
    .enumerate()
    {
        let y = 600 - 10 * k;
        c.push_str(&format!("BT /F3 8 Tf 1 0 0 1 60 {y} Tm ({}) Tj ET\n", k + 1));
        c.push_str(&format!("BT /F3 8 Tf 1 0 0 1 80 {y} Tm ({code}) Tj ET\n"));
        c.push_str(&format!("BT /F2 8 Tf 1 0 0 1 200 {y} Tm {} ET\n", spread(comment, 60)));
    }
    c
}

fn assert_code_lines_read_with_comments(surface: &str, out: &str) {
    assert!(
        reads(out, "count pier boats at the pier 2 let rain"),
        "{surface}: the first line reads with its comment:\n{out}"
    );
    assert!(
        reads(out, "gauge roof rain since dawn 3 show"),
        "{surface}: the second line reads with its comment:\n{out}"
    );
}

#[test]
fn test_a_code_line_and_its_comment_are_read_together_in_text() {
    let (surface, out) = &surfaces(stream_page(&listing()))[0];
    assert_code_lines_read_with_comments(surface, out);
}

#[test]
#[ignore = "open: markdown reads all the code lines first and their spread comments after them"]
fn test_a_code_line_and_its_comment_are_read_together_in_markdown() {
    let (surface, out) = &surfaces(stream_page(&listing()))[1];
    assert_code_lines_read_with_comments(surface, out);
}

/// A paragraph whose first line is indented and second at the margin;
/// under it a sidebar of smaller spread letters; a code line at the foot.
fn indented_paragraph() -> String {
    let mut c = String::new();
    c.push_str(
        "BT /F3 10 Tf 1 0 0 1 90 600 Tm (The tide came in slowly over the flat sand) Tj ET\n",
    );
    c.push_str(
        "BT /F3 10 Tf 1 0 0 1 72 588 Tm (and the boats lifted off the mud one by one.) Tj ET\n",
    );
    c.push_str(&format!(
        "BT /F3 8 Tf 1 0 0 1 72 560 Tm {} ET\n",
        spread("Tide tables are posted at the harbour office.", 40)
    ));
    c.push_str("BT /F1 8 Tf 1 0 0 1 72 530 Tm (tide.next(now)) Tj ET\n");
    c
}

#[test]
fn test_an_indented_first_line_is_read_before_the_second() {
    for (surface, out) in surfaces(stream_page(&indented_paragraph())) {
        assert!(
            reads(&out, "over the flat sand and the boats lifted"),
            "{surface}: the paragraph's lines read in order:\n{out}"
        );
    }
}
