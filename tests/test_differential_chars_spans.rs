//! `extract_chars` and `extract_spans` must report the same glyphs.
//!
//! Two surfaces read the same page and are expected to agree about what is on
//! it: one returns glyphs, the other returns runs of glyphs. The relation
//! between them needs **no expected values**, so it cannot encode a wrong
//! answer — which is why an earlier report item 6 calls this class the highest-value one
//! and lists this pair among those that *"have diverged at least once"*.
//!
//! It is an earlier report's first oracle and appears in `HARNESS.md` §7. An earlier report records
//! the shape of the divergence it exists for: char mode returned 2322 glyphs,
//! all at rotation 0, where span mode saw 2590 glyphs and 122 of them at 90°.
//!
//! The comparison is on the **glyph sequence**, not on positions. The two
//! surfaces legitimately describe geometry differently — a span carries one
//! box for a run — and pinning coordinates here would assert an
//! implementation, not an agreement.

use pdf_oxide::PdfDocument;

fn advance_mille(c: char) -> u32 {
    match c {
        'i' | 'l' | '.' | ',' | ' ' => 278,
        'm' | 'W' => 833,
        'A'..='Z' => 667,
        _ => 556,
    }
}

fn text_width(s: &str, size: f32) -> f32 {
    s.chars().map(|c| advance_mille(c) as f32).sum::<f32>() / 1000.0 * size
}

fn widths_array() -> String {
    (32u8..=126)
        .map(|c| advance_mille(c as char).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: String) -> Vec<u8> {
    let content = content.into_bytes();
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
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            widths_array()
        )
        .into_bytes(),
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

/// The glyphs each surface reports, as a sorted multiset of non-space
/// characters.
///
/// Sorted rather than sequential: the two surfaces may order a page's runs
/// differently, and that is the business of the reading-order oracles, not
/// this one. What must not differ is *which* glyphs the page has.
fn glyph_multisets(pdf: &[u8]) -> (Vec<char>, Vec<char>) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("fixture parses");
    let mut from_chars: Vec<char> = doc
        .extract_chars(0)
        .expect("extract_chars")
        .iter()
        .map(|c| c.char)
        .filter(|c| !c.is_whitespace())
        .collect();
    let mut from_spans: Vec<char> = doc
        .extract_spans(0)
        .expect("extract_spans")
        .iter()
        .flat_map(|s| s.text.chars())
        .filter(|c| !c.is_whitespace())
        .collect();
    from_chars.sort_unstable();
    from_spans.sort_unstable();
    (from_chars, from_spans)
}

fn assert_agree(name: &str, pdf: &[u8]) {
    let (chars, spans) = glyph_multisets(pdf);
    assert!(
        !chars.is_empty(),
        "{name}: extract_chars reported nothing, so the comparison is vacuous"
    );
    if chars != spans {
        // Report the difference rather than two long strings.
        let only_chars: String = chars.iter().filter(|c| !spans.contains(c)).collect();
        let only_spans: String = spans.iter().filter(|c| !chars.contains(c)).collect();
        panic!(
            "{name}: the two surfaces disagree about the page's glyphs.\n  \
             extract_chars: {} glyphs\n  extract_spans: {} glyphs\n  \
             only in chars: {only_chars:?}\n  only in spans: {only_spans:?}",
            chars.len(),
            spans.len()
        );
    }
}

/// Ordinary upright prose.
#[test]
fn test_two_surfaces_agree_on_plain_text() {
    let mut c = String::from("BT /F1 12 Tf\n");
    for (i, line) in [
        "The quick brown fox jumps over the lazy dog.",
        "Pack my box with five dozen liquor jugs.",
        "How vexingly quick daft zebras jump!",
    ]
    .iter()
    .enumerate()
    {
        c.push_str(&format!("1 0 0 1 60.00 {:.2} Tm ({line}) Tj\n", 700.0 - i as f32 * 16.0));
    }
    c.push_str("ET\n");
    assert_agree("plain text", &build_pdf(c));
}

/// A rotated run, which is the shape an earlier report records the divergence on: char
/// mode saw every glyph at rotation 0 where span mode saw 122 at 90°.
#[test]
fn test_two_surfaces_agree_on_a_rotated_run() {
    let mut c = String::from("BT /F1 12 Tf\n");
    c.push_str("1 0 0 1 60.00 700.00 Tm (upright body text) Tj\n");
    // Pure rotations. A first version wrote `0 12 -12 0` and `0 -12 12 0`,
    // which carry a 12x scale that `Tf 12` then applies again: the glyphs came
    // out 144 pt tall advancing 72 pt, so "the other quadrant" ran off the
    // bottom of the page (measured: last glyph at y=-92). That made the two
    // surfaces disagree for a reason this oracle is not about — span dropping
    // is whole-span while char dropping is per-glyph, so a run
    // that leaves the page keeps all its span text and loses its off-page
    // glyphs. That asymmetry is real and deliberate; this test is about
    // rotation, so the fixture now stays on the page.
    c.push_str("0 1 -1 0 300.00 400.00 Tm (rotated axis label) Tj\n");
    c.push_str("0 -1 1 0 400.00 700.00 Tm (the other quadrant) Tj\n");
    c.push_str("ET\n");
    assert_agree("a rotated run", &build_pdf(c));
}

/// A line drawn one run per word, which is how the producers in this release
/// tend to emit text and the arrangement several defects turned on.
#[test]
fn test_two_surfaces_agree_on_a_word_per_run_line() {
    let mut c = String::from("BT /F1 12 Tf\n");
    let mut x = 60.0f32;
    for word in ["one", "run", "per", "word", "across", "the", "line"] {
        c.push_str(&format!("1 0 0 1 {x:.2} 700.00 Tm ({word}) Tj\n"));
        x += text_width(word, 12.0) + text_width(" ", 12.0);
    }
    c.push_str("ET\n");
    assert_agree("a word-per-run line", &build_pdf(c));
}

/// Text inside a form XObject, which each surface reaches by its own path.
#[test]
fn test_two_surfaces_agree_on_form_xobject_text() {
    let form_content = b"BT /F1 12 Tf 1 0 0 1 10.00 10.00 Tm (inside a form) Tj ET".to_vec();
    let form = format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 200 40] \
         /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n",
        form_content.len()
    );
    let content =
        b"BT /F1 12 Tf 1 0 0 1 60.00 700.00 Tm (on the page) Tj ET\nq 1 0 0 1 60 600 cm /Fm0 Do Q"
            .to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 6 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{}] >>",
            widths_array()
        )
        .into_bytes(),
        [form.into_bytes(), form_content, b"\nendstream".to_vec()].concat(),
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
    assert_agree("form XObject text", &pdf);
}

/// The premise: the comparison can fail. If `assert_agree` could not detect a
/// difference, every test above would pass on a pipeline that agreed about
/// nothing.
#[test]
fn test_comparison_detects_a_difference() {
    let a: Vec<char> = "abc".chars().collect();
    let b: Vec<char> = "abd".chars().collect();
    assert_ne!(a, b, "the multiset comparison must distinguish these");
    // And a real page must produce a non-empty set, or `assert_agree`'s own
    // emptiness guard is the only thing holding.
    let (chars, _) = glyph_multisets(&build_pdf(
        "BT /F1 12 Tf 1 0 0 1 60.00 700.00 Tm (something) Tj ET\n".to_string(),
    ));
    assert!(chars.len() >= 9, "expected the page's glyphs, got {}", chars.len());
}
