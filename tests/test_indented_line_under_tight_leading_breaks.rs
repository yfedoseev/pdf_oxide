//! A line that starts indented, one tight line-advance below a line drawn as
//! a single run, must not be glued to that line in `extract_text`.
//!
//! Shape: line 1 is one `Tj` run (`close to the identity.`); line 2 starts a
//! paragraph indent (one em) to the right of line 1's origin, one baseline
//! step of 13.9 pt below at 12 pt — single-spaced leading of 1.16 em, under
//! the 1.2 em same-line tolerance. The second run starts far left of where
//! the first one ends (a carriage return), but not back at its origin, so
//! the soft-wrap test (which asks for a return to within half an em of the
//! origin) does not claim it. A baseline drop of a full em is a new line
//! (ISO 32000-1 §9.4.4: positioning is geometric; a line break encodes no
//! character), whatever the horizontal relation of the two runs.
//!
//! Hand-built minimal Helvetica PDF (standard 14 font, no third-party files).

use pdf_oxide::PdfDocument;

fn one_page_pdf(content: &str) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let mut off = [0usize; 6];
    buf.extend_from_slice(b"%PDF-1.7\n");
    let mut obj = |buf: &mut Vec<u8>, id: usize, body: String| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    obj(&mut buf, 1, "<< /Type /Catalog /Pages 2 0 R >>".into());
    obj(&mut buf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into());
    obj(
        &mut buf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .into(),
    );
    obj(
        &mut buf,
        4,
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
    );
    obj(&mut buf, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into());
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for id in 1..=5 {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    buf.extend_from_slice(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n");
    buf.extend_from_slice(format!("{xref}\n%%EOF\n").as_bytes());
    buf
}

fn non_empty_lines(content: &str) -> Vec<String> {
    let doc = PdfDocument::from_bytes(one_page_pdf(content)).expect("fixture parses");
    let text = doc.extract_text(0).expect("extract_text");
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(String::from)
        .collect()
}

#[test]
fn test_indented_line_under_tight_leading_starts_a_new_line() {
    let lines = non_empty_lines(
        "BT /F1 12 Tf 1 0 0 1 72 700 Tm (close to the identity.) Tj ET\n\
         BT /F1 12 Tf 1 0 0 1 84 686.1 Tm (Let f be an inverse map.) Tj ET\n",
    );
    assert_eq!(
        lines,
        ["close to the identity.", "Let f be an inverse map."],
        "the indented second line must be its own line"
    );
}

/// The line above is short — it ends between one and three ems right of where
/// the indented line starts, so the soft-wrap arm's three-em overlap does not
/// hold and only the one-em overlap marks the return.
#[test]
fn test_indented_line_under_a_short_line_starts_a_new_line() {
    let lines = non_empty_lines(
        "BT /F1 12 Tf 1 0 0 1 72 700 Tm (is zero.) Tj ET\n\
         BT /F1 12 Tf 1 0 0 1 84 686.1 Tm (The next one is 1.) Tj ET\n",
    );
    assert_eq!(
        lines,
        ["is zero.", "The next one is 1."],
        "the indented second line must be its own line"
    );
}

/// A subscript set under its superscript (`p` with `k` over `target`) drops a
/// full em of the script size but steps back only by the superscript's width,
/// less than an em: one line, not two.
#[test]
fn test_subscript_under_superscript_stays_on_its_line() {
    let lines = non_empty_lines(
        "BT /F1 10 Tf 1 0 0 1 72 700 Tm (from p) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 102.25 705.2 Tm (k) Tj ET\n\
         BT /F1 7 Tf 1 0 0 1 102.25 698 Tm (target) Tj ET\n\
         BT /F1 10 Tf 1 0 0 1 125 700 Tm (where q may come) Tj ET\n",
    );
    assert_eq!(lines.len(), 1, "a script stack is one line, got: {lines:?}");
}
