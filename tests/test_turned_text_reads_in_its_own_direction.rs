//! Text set at an angle is read along its own baseline:
//! - a word turned clockwise whose first letter is shown alone and the rest
//!   from where that letter's advance ends is one word;
//! - a parenthesised letter turned to run upward, shown a glyph at a time,
//!   reads bottom to top, and the chart's tick labels beside it keep their
//!   own lines;
//! - a page whose `/Rotate` turns its sideways lines upright reads those
//!   lines once, not again as a table of the same words.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A one-page file drawn by `content` in Helvetica (`/F1`) and
/// Helvetica-Bold (`/F2`); `page_extra` is added to the page dictionary.
fn page(content: &str, page_extra: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_extra} /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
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

fn text(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// `Garden` turned about 48 degrees clockwise at a small 3 pt size: `G` shown alone, `arden`
/// from the end of its advance (0.778 em along the baseline) with a small
/// negative character spacing.
#[test]
fn test_a_turned_word_with_its_first_letter_shown_alone_reads_whole() {
    let (a, b) = (2.0_f32, -2.25_f32);
    let (x, y) = (300.0_f32, 500.0_f32);
    let (x2, y2) = (x + 0.778 * a, y + 0.778 * b);
    let content = format!(
        "BT /F2 1 Tf {a} {b} {c} {a} {x} {y} Tm (G) Tj ET\n\
         BT /F2 1 Tf -0.01 Tc {a} {b} {c} {a} {x2:.2} {y2:.2} Tm (arden) Tj ET",
        c = -b
    );
    let t = text(page(&content, ""));
    assert!(t.contains("Garden"), "the word reads whole: {t:?}");
    assert!(!t.contains("G arden"), "no space after the first letter: {t:?}");
}

/// A chart: tick labels down its left side, and to their left an axis label
/// `(H)` turned to run upward, its three glyphs shown one by one.
fn chart_with_an_upward_label() -> Vec<u8> {
    let mut c = String::new();
    for (i, tick) in ["20%", "40%", "60%", "80%", "100%"].iter().enumerate() {
        let y = 200 + 30 * i;
        c.push_str(&format!("BT /F1 8 Tf 1 0 0 1 100 {y} Tm ({tick}) Tj ET\n"));
    }
    // `(` is 0.333 em and `H` 0.722 em at 8 pt.
    c.push_str("BT /F1 1 Tf 0 8 -8 0 80 260 Tm (\\() Tj ET\n");
    c.push_str("BT /F1 1 Tf 0 8 -8 0 80 262.66 Tm (H) Tj ET\n");
    c.push_str("BT /F1 1 Tf 0 8 -8 0 80 268.44 Tm (\\)) Tj ET\n");
    c.push_str("BT /F1 9 Tf 1 0 0 1 140 160 Tm (Rain over the year) Tj ET\n");
    page(&c, "")
}

#[test]
fn test_a_parenthesised_letter_set_upward_reads_bottom_to_top() {
    let t = text(chart_with_an_upward_label());
    assert!(!t.contains(") H("), "the label is not reversed: {t:?}");
    assert!(t.contains("(H)") || t.contains("( H)"), "the label reads in order: {t:?}");
}

#[test]
fn test_chart_ticks_beside_an_upward_label_keep_their_lines() {
    let t = text(chart_with_an_upward_label());
    assert!(
        t.lines().any(|l| l.trim() == "100%"),
        "the top tick is a line of its own: {t:?}"
    );
}

const LETTERHEAD: [&str; 5] = [
    "Valley Rowing Club",
    "Boathouse Lane 4",
    "Telephone: 100 200 300",
    "Weekly meeting (Thursday)",
    "Members and guests welcome",
];

/// A `/Rotate 270` page whose lines are drawn turned a quarter, one run per
/// word, so that the page's rotation shows them upright.
fn sideways_letterhead() -> Vec<u8> {
    let mut c = vec!["BT /F1 9 Tf".to_string()];
    for (i, line) in LETTERHEAD.iter().enumerate() {
        let x = 100 + 12 * i;
        let mut y = 700.0_f32;
        for word in line.split(' ') {
            let word = word.replace('(', "\\(").replace(')', "\\)");
            c.push(format!("0 -1 1 0 {x} {y} Tm ({word}) Tj"));
            y -= word.len() as f32 * 5.0 + 3.0;
        }
    }
    c.push("ET".to_string());
    page(&c.join("\n"), "/Rotate 270")
}

#[test]
fn test_a_turned_pages_lines_are_not_also_read_as_a_table() {
    let doc = PdfDocument::from_bytes(sideways_letterhead()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("md");
    assert!(!md.lines().any(|l| l.starts_with('|')), "no table of the page's words:\n{md}");
    for word in ["Rowing", "Boathouse", "Telephone:", "(Thursday)", "guests"] {
        assert_eq!(md.matches(word).count(), 1, "{word} is read once:\n{md}");
    }
    let html = doc.to_html(0, &opts).expect("html");
    assert_eq!(html.matches("Boathouse").count(), 1, "{html}");
}
