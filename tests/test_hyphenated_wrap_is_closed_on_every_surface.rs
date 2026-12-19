//! A word hyphenated across a line break must read as one word on every surface.
//!
//! Standard typesetting breaks a word at a line end and expects the reader to
//! reassemble it; the content stream keeps both halves and the hyphen. ISO
//! 32000-1:2008 §14.8.2.2.3 offers U+00AD for the same purpose, and §9.4.2
//! leaves the glyph positions as the only evidence of where a line ended.
//!
//! `extract_text` closes the wrap — `converters::whitespace::dehyphenate_line_breaks`
//! has done it since B8, with unit tests for every case — and reaches it
//! through `cleanup_plain_text`. The markdown and HTML converters never call
//! that, and join their lines themselves, so `extract_text` gives `Kennedy`
//! where `to_markdown` gives `Ken-nedy`.
//!
//! The three cases the shared rule already distinguishes are asserted
//! together, because a fix that closes the wrap by deleting every hyphen at a
//! line end would pass the first and fail the other two:
//!
//! * `Ken-` / `nedy` closes, because the tail is lowercase;
//! * `co-` / `Worker` does not, because a capital marks a proper-noun
//!   compound rather than a wrap;
//! * `state-of-the-art` inside a line is untouched.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn advance_mille(c: char) -> u32 {
    match c {
        'i' | 'j' | 'l' | '.' | ',' | '-' | '\'' => 278,
        'f' | 't' | 'r' => 333,
        'm' | 'M' | 'W' => 833,
        'w' => 722,
        'A'..='Z' => 667,
        ' ' => 278,
        _ => 556,
    }
}

fn widths_array() -> String {
    (32u8..=126)
        .map(|c| advance_mille(c as char).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_pdf(content: String) -> Vec<u8> {
    let content = content.into_bytes();
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{}] >>",
        widths_array()
    );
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
        font.into_bytes(),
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

fn run(text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

/// A paragraph whose lines wrap, one of them on a hyphen.
fn wrapped_paragraph() -> String {
    let lines = [
        "The report was commissioned in the spring and named after Ken-",
        "nedy, who had chaired the earlier inquiry into the matter, and",
        "it recommended a state-of-the-art review of every procedure",
        "that the department had adopted since the previous decade, co-",
        "Worker relations included, before any further action was taken.",
    ];
    let mut c = String::new();
    for (i, line) in lines.iter().enumerate() {
        c.push_str(&run(line, 11.0, 60.0, 700.0 - i as f32 * 14.0));
    }
    c
}

fn surfaces(pdf: &[u8]) -> (String, String, String) {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("open fixture");
    let opts = ConversionOptions::default();
    (
        doc.extract_text(0).expect("text"),
        doc.to_markdown(0, &opts).expect("markdown"),
        doc.to_html(0, &opts).expect("html"),
    )
}

/// The premise: `extract_text` already closes the wrap, so the other surfaces
/// have a correct sibling to agree with rather than a judgement to make.
#[test]
fn test_extract_text_closes_the_wrap() {
    let (text, _, _) = surfaces(&build_pdf(wrapped_paragraph()));
    assert!(text.contains("Kennedy"), "extract_text must rejoin the wrapped word:\n{text}");
    assert!(!text.contains("Ken-"), "extract_text must not keep the wrap hyphen:\n{text}");
}

/// The defect. `to_markdown` gives `Ken-nedy` where `extract_text` gives
/// `Kennedy`.
#[test]
fn test_every_surface_closes_a_hyphenated_wrap() {
    let (_, markdown, html) = surfaces(&build_pdf(wrapped_paragraph()));
    for (name, out) in [("markdown", &markdown), ("html", &html)] {
        assert!(
            out.contains("Kennedy"),
            "{name} kept the line-break hyphen instead of rejoining the word:\n{out}"
        );
    }
}

/// A capital after the break marks a proper-noun compound, not a wrap. The
/// shared rule already declines it and the other surfaces must too — a fix
/// that simply deleted hyphens at line ends would produce `coWorker`.
#[test]
fn test_capital_after_the_break_is_not_a_wrap() {
    let (text, markdown, html) = surfaces(&build_pdf(wrapped_paragraph()));
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        assert!(
            !out.contains("coWorker"),
            "{name} joined a proper-noun compound across the break:\n{out}"
        );
    }
}

/// A hyphen inside a line is content and must survive on every surface.
#[test]
fn test_hyphen_inside_a_line_is_untouched() {
    let (text, markdown, html) = surfaces(&build_pdf(wrapped_paragraph()));
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        assert!(
            out.contains("state-of-the-art"),
            "{name} lost a content hyphen inside a line:\n{out}"
        );
    }
}

/// A compound hyphenated at its own hyphen carries two marks — the
/// content hyphen and the wrap marker after it — and only the marker goes.
///
/// Two lines end `…at the quay. Sea-\u{00AD}` and `…along the canal.
/// Lamp-\u{00AD}`; they read as `Sea-facing` and `Lamp-lit`. Dropping the
/// content hyphen too would give `Seafacing`, and keeping the marker leaves a
/// character no consumer wants.
fn compound_wrapped_at_its_own_hyphen() -> String {
    // U+00AD must reach the content stream as the single byte 0xAD, which is
    // what WinAnsiEncoding maps to SOFTHYPHEN. Writing the character through a
    // Rust string would emit its two UTF-8 bytes and the page would draw two
    // unrelated glyphs, so the octal escape a PDF literal string provides is
    // used instead.
    const SHY: &str = "\\255";
    let lines = [
        format!("the harbour survey counted every boat at the quay. Sea-{SHY}"),
        "facing berths were checked first, and after the".to_string(),
        format!("count of the moorings along the canal. Lamp-{SHY}"),
        "lit walks were then marked out for each.".to_string(),
    ];
    let mut c = String::new();
    for (i, line) in lines.iter().enumerate() {
        c.push_str(&run(line, 11.0, 60.0, 700.0 - i as f32 * 14.0));
    }
    c
}

#[test]
fn test_content_hyphen_survives_the_wrap_marker_on_every_surface() {
    let (text, markdown, html) = surfaces(&build_pdf(compound_wrapped_at_its_own_hyphen()));
    let mut faults = Vec::new();
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        if !out.contains("Sea-facing") {
            faults.push(format!("{name}: did not close the wrap onto the content hyphen"));
        }
        if out.contains("Seafacing") {
            faults.push(format!("{name}: deleted the content hyphen, inventing a non-word"));
        }
        if out.contains('\u{00AD}') {
            faults.push(format!("{name}: left the wrap marker in the output"));
        }
        if !out.contains("Lamp-lit") {
            faults.push(format!("{name}: lost the second compound"));
        }
    }
    assert!(
        faults.is_empty(),
        "{}\n--- extract_text ---\n{text}\n--- to_markdown ---\n{markdown}",
        faults.join("\n")
    );
}

// ---------------------------------------------------------------------------
// The over-collection guard
//
// Measured the *under*-joining half of this from the corpus side —
// `Con-ducted`, `docu-menting` and `infor- mation` surviving into `.md` and
// `.html` at 5.5-7.2x the `.text` rate — which is the defect the rule above
// closes. Its test table also asks for the other half, and that half has no
// test anywhere: proof that closing the wrap did not start fabricating words.
//
// The concern is specific and recorded in `src/document.rs` as a regression
// that actually happened: on a re-ordered scan the fragment that follows a
// wrap marker is lowercase but unrelated, and a page gained `conthe`,
// `conand`, `rewas`, `locomoshe`, `sesper`, `Durper` and `introalone` — none
// of which it contains. Length cannot separate the cases either: the bad
// joins were two to seven characters and a legitimate wrap (`modali-` +
// `ties`) is six.
//
// What separates them is geometry, and the rule is stated in terms of it: a
// wrap closes only when the baseline drops by about one line *and* the
// continuation returns left of where the previous run ended. These fixtures
// are the shapes that satisfy the character test and fail the geometric one.
//
// **Green on both builds by design.** These do not gate the change that
// closed the wrap; they bound it. A future widening of the rule that starts
// collecting across a scramble fails here, which is the point.

/// Column one's last line and column two's first, in the order a scrambled
/// scan hands them over: the fragment ends on a wrap-looking hyphen and the
/// next run begins with an unrelated lowercase word 270 pt to the right and
/// 500 pt higher.
fn scrambled_two_column_scan(continuation: &str) -> String {
    let mut c = String::new();
    c.push_str(&run("the inquiry was con-", 11.0, 60.0, 200.0));
    c.push_str(&run(continuation, 11.0, 330.0, 700.0));
    c
}

#[test]
fn test_a_scrambled_scan_does_not_fabricate_a_joined_word() {
    let (text, markdown, html) =
        surfaces(&build_pdf(scrambled_two_column_scan("the matter rested there")));
    let mut faults = Vec::new();
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        if out.contains("conthe") {
            faults.push(format!(
                "{name}: joined a wrap marker to an unrelated fragment across a \
                 column break, inventing `conthe` — the exact class \
                 src/document.rs records"
            ));
        }
        if !out.contains("con-") {
            faults.push(format!(
                "{name}: the hyphen was deleted without joining anything, which \
                 loses a character the page draws"
            ));
        }
    }
    assert!(
        faults.is_empty(),
        "{}\n--- extract_text ---\n{text}\n--- to_markdown ---\n{markdown}\n--- to_html ---\n{html}",
        faults.join("\n")
    );
}

/// The same scramble with a capital continuation — the case the shared rule
/// rejects on the characters alone, before geometry is consulted.
#[test]
fn test_a_capital_after_a_scramble_is_not_joined_on_any_surface() {
    let (text, markdown, html) =
        surfaces(&build_pdf(scrambled_two_column_scan("The matter rested there")));
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        assert!(
            !out.contains("conThe") && !out.contains("conthe"),
            "{name} joined across a scramble onto a capital:\n{out}"
        );
    }
}

/// **The discriminator.** The same two fragments in the geometry of a real
/// wrap — one line's drop, the continuation returning to the left margin —
/// must still close on all three surfaces.
///
/// Without this the two tests above would also pass on a build that had
/// simply stopped closing wraps altogether.
#[test]
fn test_the_same_fragments_in_wrap_geometry_still_close() {
    let mut c = String::new();
    c.push_str(&run("the inquiry was con-", 11.0, 60.0, 700.0));
    c.push_str(&run("ducted in the spring", 11.0, 60.0, 700.0 - 11.0 * 1.25));
    let (text, markdown, html) = surfaces(&build_pdf(c));
    for (name, out) in [("text", &text), ("markdown", &markdown), ("html", &html)] {
        assert!(
            out.contains("conducted"),
            "{name}: the wrap did not close, so the guards above are measuring a \
             build that never joins anything:\n{out}"
        );
    }
}
