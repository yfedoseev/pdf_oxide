//! A small raised run set just past the end of a body line, beside the
//! line's trailing spaces and not over its last glyph, is a figure's label:
//! markdown and HTML read it between the halves of the line's broken word
//! (`inter- a national`); 0.3.78 kept it out. Kept out of the test targets
//! until it is fixed with the figure-label ordering (move it up into tests/
//! to run it). A bound on the script-at-a-run's-end rule by the run's last
//! glyph advance fixed this page but lost scripts on real pages, so the fix
//! belongs in the ordering, not in row assignment.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>"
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

/// One run in font `f` at `size` pt with its origin at (`x`, `y`).
fn run(f: &str, size: f32, x: f32, y: f32, text: &str) -> String {
    let text = text
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)");
    format!("BT /{f} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

fn surfaces(pdf: Vec<u8>) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// The visible words of `out`, markup and emphasis taken out, one space
/// between words.
fn words(out: &str) -> String {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in out.chars() {
        match c {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                plain.push(' ');
            },
            '*' | '_' if !in_tag => {},
            _ if !in_tag => plain.push(c),
            _ => {},
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The words of the line or paragraph of `out` that holds `needle`.
fn line_of<'a>(out: &'a str, needle: &str) -> &'a str {
    out.lines().find(|l| l.contains(needle)).unwrap_or_default()
}

/// A small raised run set just past the end of a line, beside its trailing
/// spaces and not over its last glyph, is a figure's label, not a script of
/// the line's last word: the broken word reads on into the next line.
#[test]
fn test_a_label_beside_a_lines_end_is_not_read_into_the_line() {
    let mut c = String::new();
    c += &run(
        "F1",
        9.96,
        72.0,
        640.0,
        "The first line of the paragraph is set across the column and",
    );
    c += &run(
        "F1",
        9.96,
        72.0,
        628.0,
        "this line of body text ends with a broken word, inter-  ",
    );
    c += &run("F3", 8.1, 300.5, 630.0, "a");
    c += &run(
        "F1",
        9.96,
        72.0,
        616.0,
        "national, and the paragraph goes on below as it should.",
    );
    for (surface, out) in surfaces(page(&c)).into_iter().skip(1) {
        let all = words(&out);
        assert!(
            !all.contains("inter- a national"),
            "{surface}: the label is not read between the halves of the word: {out}"
        );
    }
}
