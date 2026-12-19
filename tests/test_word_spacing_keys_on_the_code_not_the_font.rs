//! `Tw` applies to the single-byte code 32, not to a font-wide guess.
//!
//! ISO 32000-1:2008 §9.3.3 (`docs/spec/pdf.md:16970`):
//!
//! > Word spacing shall be applied to every occurrence of the single-byte
//! > character code 32 in a string when using a simple font or a composite
//! > font that defines code 32 as a single-byte code. It shall not apply to
//! > occurrences of the byte value 32 in multiple-byte codes.
//!
//! **Eligibility is a property of the code.** The shaped paint path — the one
//! that produces visible glyph positions — decided it once per font
//! (`get_byte_mode(font_info) != ByteMode::TwoByte`) and then applied it by
//! testing the *decoded character* (`char_at_pos == ' '`). That is wrong twice
//! over: wrong per font on any codespace mixing one- and two-byte ranges, and
//! wrong per character wherever a code decodes to something that is not itself
//! — a `/Differences` entry mapping some other code to a space, say, which then
//! collected `Tw` it is not entitled to.
//!
//! The redaction engine's `is_word_space` already implements the clause as
//! written — `byte_width == 1 && code == 32` — so this is the rasteriser
//! catching up with its own sibling.
//!
//! **The case no font-level rule can pass** is the last test here: one font,
//! two of its own codes, and they must answer differently. A per-font flag
//! gives both the same answer whichever value it takes, so that assertion
//! cannot be satisfied by tuning the flag — only by reading the code.

#![cfg(feature = "rendering")]

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

/// A page drawing `content`, with a simple font whose `/Differences` can be
/// overridden.
fn page(content: &str, differences: Option<&str>) -> Vec<u8> {
    let encoding = match differences {
        Some(d) => format!("/Encoding << /Type /Encoding /Differences [{d}] >>"),
        None => String::new(),
    };
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica {encoding} \
         /FirstChar 32 /LastChar 126 /Widths [{}] >>",
        (32u8..=126).map(|_| "500").collect::<Vec<_>>().join(" ")
    );
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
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
    let mut offs = Vec::new();
    for (i, b) in objects.iter().enumerate() {
        offs.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(b);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let x = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &offs {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The rightmost painted column, which is where the run ends. `Tw` pushes
/// everything after the space to the right, so this moves when word spacing is
/// applied and does not when it is not.
fn right_edge(pdf: Vec<u8>) -> Option<u32> {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let mut opts = RenderOptions::default();
    opts.dpi = 72;
    let img = render_page(&doc, 0, &opts).expect("render");
    let px = image::load_from_memory(&img.data)
        .expect("decode")
        .to_luma8();
    let (w, h) = (px.width(), px.height());
    let mut right = None;
    for x in 0..w {
        for y in 0..h {
            if px.get_pixel(x, y).0[0] < 200 {
                right = Some(x);
                break;
            }
        }
    }
    right
}

fn run(tw: &str, text: &str, differences: Option<&str>) -> Option<u32> {
    right_edge(page(&format!("BT /F1 24 Tf {tw} Tw 20 100 Td ({text}) Tj ET\n"), differences))
}

#[test]
fn test_word_spacing_moves_the_glyphs_after_a_real_space() {
    // The premise: `Tw` does something measurable here. Without it every
    // assertion below would hold for the wrong reason.
    let without = run("0", "A B", None).expect("ink");
    let with = run("40", "A B", None).expect("ink");
    assert!(
        with > without,
        "Tw 40 must push the run's right edge past where Tw 0 leaves it: \
         {without} vs {with}"
    );
}

#[test]
fn test_word_spacing_does_not_apply_where_there_is_no_code_32() {
    // The counter-case. Same two glyphs, no space between them, so `Tw` has
    // nothing to apply to and the edge must not move.
    let without = run("0", "AB", None).expect("ink");
    let with = run("40", "AB", None).expect("ink");
    assert_eq!(without, with, "a string with no code 32 must not move under Tw");
}

#[test]
fn test_code_that_decodes_to_a_space_does_not_collect_word_spacing() {
    // **The case a per-font rule cannot get right, and the reason the rule has
    // to read the code.** `/Differences [65 /space]` makes code 65 — 'A' —
    // decode to U+0020. The old test was `char_at_pos == ' '`, so this code
    // collected `Tw` although §9.3.3 gives it only to *code* 32.
    //
    // Rendered as `(AA)`: two codes, neither of them 32, both decoding to a
    // space. Under the old rule `Tw` fired twice.
    let diffs = Some("65 /space");
    let without = run("0", "AXA", diffs).expect("ink");
    let with = run("40", "AXA", diffs).expect("ink");
    assert_eq!(
        without, with,
        "code 65 decodes to a space here but is not code 32, so §9.3.3 gives \
         it no word spacing: {without} vs {with}"
    );
}

#[test]
fn test_one_font_answers_differently_for_two_of_its_own_codes() {
    // The statement no font-level flag can satisfy: the same font, the same
    // render, two codes — one eligible and one not. A per-font boolean gives
    // both the same answer whichever way it is set.
    let diffs = Some("65 /space");

    let real_space_moves = {
        let a = run("0", "X X", diffs).expect("ink");
        let b = run("40", "X X", diffs).expect("ink");
        b > a
    };
    let decoded_space_moves = {
        let a = run("0", "XAX", diffs).expect("ink");
        let b = run("40", "XAX", diffs).expect("ink");
        b > a
    };

    assert!(real_space_moves, "code 32 is eligible for Tw and must move the run");
    assert!(
        !decoded_space_moves,
        "code 65 is not, even though it decodes to the same character — and \
         no single per-font flag can produce both answers"
    );
}
