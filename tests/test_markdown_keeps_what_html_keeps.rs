//! The Markdown surface must not drop characters the HTML surface keeps.
//!
//! Two defects on the same emitter, reported together:
//!
//! **(1) Operators and punctuation dropped.** On two arXiv maths pages:
//!
//! ```text
//! .md    w1 (6) u12 fh) = 0 for h = 1 2 6
//! .html  w1 (6) (u12 ⊗ fh) = 0 for h = 1, 2, 6,
//! ```
//!
//! Lost on Markdown only: the opening parenthesis, the `⊗`, every comma, and
//! the closing period. All six reference extractors keep them. The content
//! reaches the converter and is discarded there, so it is an emitter loss
//! rather than an extraction one — and `⊗` going with the commas points at a
//! character-class filter rather than at Markdown escaping.
//!
//! **(2) Every word wrapped in its own emphasis span.** On four documents:
//!
//! ```text
//! **strategies are** **viable** **for** **connected** **automated** **vehi-** **cles**
//! ```
//!
//! No reference produces anything comparable; the Markdown is effectively
//! unreadable. The suspected shape is per-span emphasis emission with no run
//! merging — the same "one element per span" defect as an earlier report, on a different
//! element type.
//!
//! The differential assertion is the one that found both: **`.md` must retain
//! every character `.html` retains.** It is stated directly below, because a
//! per-character list can only cover the characters someone thought to list.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// A page built from `runs` of `(text, x, y, font_size, bold)`.
fn page(runs: &[(&str, f32, f32, f32, bool)]) -> Vec<u8> {
    let mut c = String::new();
    for (text, x, y, size, bold) in runs {
        let f = if *bold { "F2" } else { "F1" };
        c.push_str(&format!("BT /{f} {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n"));
    }
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        stream_obj("", c.as_bytes()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold \
           /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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

fn surfaces(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let opts = ConversionOptions::default();
    (
        doc.to_markdown(0, &opts).expect("markdown conversion"),
        doc.to_html(0, &opts).expect("html conversion"),
    )
}

/// A maths line carrying the character classes the report names, emitted the
/// way a TeX producer emits them: **each operator as its own short span**,
/// interleaved with word spans on one baseline.
///
/// Drawing the line as a single span does not reproduce the loss — the filter
/// that drops these looks at span length, so the characters have to arrive in
/// short spans, which is exactly what the reported documents do.
fn maths_line() -> Vec<u8> {
    let mut runs: Vec<(&str, f32, f32, f32, bool)> = Vec::new();
    let mut x = 72.0f32;
    for tok in [
        "w1", "(", "6", ")", "u12", "x", "fh", ")", "=", "0", "for", "h", "=", "1", ",", "2", ",",
        "6", ".",
    ] {
        runs.push((tok, x, 700.0, 11.0, false));
        x += tok.len() as f32 * 6.0 + 3.0;
    }
    page(&runs)
}

#[test]
fn test_html_surface_keeps_the_punctuation() {
    // The control. The defect is a Markdown-only loss, so if HTML has already
    // dropped these the comparison below would be measuring something else.
    let (_, html) = surfaces(maths_line());
    for needle in ["(", ",", "."] {
        assert!(
            html.contains(needle),
            "the HTML surface must keep {needle:?} for this to be a \
             Markdown-only loss: {html}"
        );
    }
}

#[test]
fn test_markdown_keeps_the_punctuation_html_keeps() {
    let (md, _) = surfaces(maths_line());
    for needle in ["(", ",", "."] {
        assert!(
            md.contains(needle),
            "the Markdown surface dropped {needle:?}, which HTML keeps and all \
             six reference extractors keep. Got: {md}"
        );
    }
}

/// The differential assertion, stated as a property rather than a list: every
/// character the HTML surface retains must survive into Markdown. A
/// per-character list only covers the characters someone thought to list, and
/// the `⊗` in the report is precisely a character nobody would have listed.
#[test]
fn test_markdown_retains_every_character_class_html_retains() {
    let (md, html) = surfaces(maths_line());

    // Compare character *sets*, ignoring Markdown's own syntax characters and
    // whitespace, and ignoring HTML's tag characters.
    let strip_tags = |s: &str| -> String {
        let mut out = String::new();
        let mut in_tag = false;
        for ch in s.chars() {
            match ch {
                '<' => in_tag = true,
                '>' => in_tag = false,
                c if !in_tag => out.push(c),
                _ => {},
            }
        }
        out
    };
    let md_chars: std::collections::HashSet<char> = md
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '*' && *c != '\\')
        .collect();
    let html_chars: std::collections::HashSet<char> = strip_tags(&html)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();

    let missing: Vec<char> = html_chars.difference(&md_chars).copied().collect();
    assert!(
        missing.is_empty(),
        "characters present in the HTML surface and absent from Markdown: \
         {missing:?}\n  md:   {md}\n  html: {html}"
    );
}

/// A paragraph emitted as many same-style bold spans must produce one emphasis
/// run, not one per word.
#[test]
fn test_adjacent_spans_of_one_style_emit_one_emphasis_run() {
    let words = [
        "strategies",
        "are",
        "viable",
        "for",
        "connected",
        "automated",
        "vehicles",
    ];
    let mut runs: Vec<(&str, f32, f32, f32, bool)> = Vec::new();
    let mut x = 72.0f32;
    for w in words {
        runs.push((w, x, 700.0, 11.0, true));
        x += w.len() as f32 * 6.0 + 4.0;
    }
    let (md, _) = surfaces(page(&runs));

    let opens = md.matches("**").count();
    assert!(
        opens <= 2,
        "seven bold words on one baseline are one emphasis run, so at most one \
         pair of ** delimiters. Got {} delimiter occurrences: {md}",
        opens
    );
    for w in words {
        assert!(md.contains(w), "the run must keep the word {w:?}: {md}");
    }
}

/// The counter-case: a genuine bold run inside plain prose must still be
/// emphasised, or "emit no emphasis ever" would satisfy the assertion above.
#[test]
fn test_genuine_bold_run_inside_prose_is_still_emphasised() {
    let (md, _) = surfaces(page(&[
        ("Plain words before", 72.0, 700.0, 11.0, false),
        ("the bold part", 190.0, 700.0, 11.0, true),
        ("and plain after.", 280.0, 700.0, 11.0, false),
    ]));
    assert!(
        md.contains("**"),
        "a genuine bold run among plain prose must still emit emphasis: {md}"
    );
    assert!(
        md.contains("Plain words before") && md.contains("and plain after."),
        "and the surrounding plain text must survive: {md}"
    );
}
