//! A `/BaseFont` substring must not override the font's own `/Differences`.
//!
//! A font whose name merely *contains* "symbol" had the Adobe Symbol table
//! applied to its codes, discarding its explicit `/Differences`. The text came
//! out wrong rather than missing, which is worse: nothing signals it.
//!
//! The length-matched control is what makes this unarguable — the same file,
//! same `/Differences`, ten bytes of the name changed:
//!
//! ```text
//! /BaseFont /Geosymbol   ->  "αβαβαβα"    Adobe Symbol's Greek
//! /BaseFont /Geoxxxxol   ->  "□△□△□△□"    its own /Differences
//! ```
//!
//! **The clause the code was misreading.** The comment above the branch said
//! "For symbolic fonts, the Encoding entry is ignored". That paraphrases
//! `pdf.md:18391` — "the font descriptor's Symbolic flag is set (in which case
//! the Encoding entry is ignored)" — but that sentence lives in **§9.6.6.4,
//! Encodings for TrueType Fonts**, governs glyph selection through the font's
//! own `cmap`, and is followed by two bullets about the (3,0) and (1,0)
//! subtables. It does not license substituting a *different font's* character
//! set, and it does not reach Type 3 at all: §9.6.6.3, one sub-clause earlier,
//! makes `/Encoding` required and complete there.
//!
//! §9.6.6.1 also says a symbolic font's built-in encoding is "unique to each
//! font" — so knowing a font is symbolic never tells you *which* table to use.
//! `LMMathSymbols10` is not Adobe Symbol.
//!
//! The crate already rejected this heuristic on the compliance path:
//! `downgrade_rejects_substring_match` pins that `MySymbolFont` must not match
//! `Symbol`. Two paths were answering one question two ways.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A Type 3 font named `base_font`, with `/Differences [97 /square /triangle]`,
/// drawing `abab`.
fn type3_with_differences(base_font: &str) -> Vec<u8> {
    let content = b"BT /F1 24 Tf 20 700 Td (abab) Tj ET\n".to_vec();
    let glyph = b"1000 0 0 0 1000 1000 d1\n".to_vec();
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            &content,
            b"endstream".as_ref(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type3 /Name /F1 /BaseFont /{base_font} \
             /FontBBox [0 0 1000 1000] /FontMatrix [0.001 0 0 0.001 0 0] \
             /CharProcs 6 0 R /Encoding << /Type /Encoding \
             /Differences [97 /square /triangle] >> /FirstChar 97 /LastChar 98 \
             /Widths [1000 1000] >>"
        )
        .into_bytes(),
        b"<< /square 7 0 R /triangle 8 0 R >>".to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", glyph.len()).as_bytes(),
            &glyph,
            b"endstream".as_ref(),
        ]
        .concat(),
        [
            format!("<< /Length {} >>\nstream\n", glyph.len()).as_bytes(),
            &glyph,
            b"endstream".as_ref(),
        ]
        .concat(),
    ])
}

/// A simple Type 1 font named `base_font`, drawing `abg`.
fn type1(base_font: &str) -> Vec<u8> {
    let content = b"BT /F1 24 Tf 20 700 Td (abg) Tj ET\n".to_vec();
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            &content,
            b"endstream".as_ref(),
        ]
        .concat(),
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} >>").into_bytes(),
    ])
}

/// A simple Type 1 font named `base_font` **with** an explicit `/Differences`
/// for code 97, drawing `ab`.
fn type1_with_differences(base_font: &str) -> Vec<u8> {
    let content = b"BT /F1 24 Tf 20 700 Td (ab) Tj ET\n".to_vec();
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            &content,
            b"endstream".as_ref(),
        ]
        .concat(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} \
             /Encoding << /Type /Encoding /Differences [97 /square] >> >>"
        )
        .into_bytes(),
    ])
}

fn text(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_text(0).unwrap_or_default().trim().to_string()
}

#[test]
fn test_name_containing_symbol_does_not_override_differences() {
    let got = text(type3_with_differences("Geosymbol"));
    assert!(
        got.contains('□') && got.contains('△'),
        "/Differences [97 /square /triangle] is explicit evidence about this \
         font's codes; the Adobe Symbol table is a guess about a different \
         font's character set.\nGot: {got:?}"
    );
    assert!(!got.contains('α'), "Adobe Symbol's Greek must not appear.\nGot: {got:?}");
}

#[test]
fn test_length_matched_control_is_unchanged() {
    // The same file with ten bytes of the name changed. It was already correct
    // before the fix, and must stay correct after it — that is what makes the
    // pair evidence about the name test rather than about /Differences.
    let got = text(type3_with_differences("Geoxxxxol"));
    assert!(got.contains('□') && got.contains('△'), "Got: {got:?}");
    assert_eq!(
        got,
        text(type3_with_differences("Geosymbol")),
        "the two names must now agree; that they did not was the defect"
    );
}

#[test]
fn test_real_symbol_font_still_uses_the_symbol_table() {
    // The control that stops the fix being "never use the predefined tables".
    // `/Symbol` with no /Encoding is exactly what Annex D.4 is for.
    let got = text(type1("Symbol"));
    assert_eq!(got, "αβγ", "an actual /Symbol font must still map through Adobe Symbol");
}

#[test]
fn test_subset_prefixed_symbol_font_still_matches() {
    // `ABCDEF+Symbol` is the same font. The compliance path already matches
    // this way (`name == base || name.split('+').next_back() == Some(base)`),
    // and the two paths must not diverge again.
    let got = text(type1("ABCDEF+Symbol"));
    assert_eq!(got, "αβγ", "a subset-prefixed Symbol is still Symbol");
}

#[test]
fn test_unrelated_font_whose_name_contains_symbol_is_left_alone() {
    // The case `downgrade_rejects_substring_match` already pins on the
    // compliance path, now true on the font path too.
    let got = text(type1("MySymbolFont"));
    assert_eq!(got, "abg", "MySymbolFont is an arbitrary font, not Adobe Symbol");
}

#[test]
fn test_explicit_differences_beats_the_symbol_table_on_a_real_symbol_font() {
    // The case the name test cannot reach: the font *is* Adobe Symbol by name,
    // so an exact match is not enough — the file has still said explicitly what
    // code 97 means, and §9.6.6.1 makes that explicit evidence.
    //
    // Without the `/Encoding`-wins guard this returns "αβ": the predefined
    // table answers before `/Differences` is consulted at all.
    let got = text(type1_with_differences("Symbol"));
    assert!(
        got.starts_with('\u{25A1}'),
        "/Differences [97 /square] must decide code 97 even on a font named \
         exactly Symbol.\nGot: {got:?}"
    );
    assert!(
        got.ends_with('\u{03B2}'),
        "code 98, which /Differences does NOT define, must still come from the \
         Symbol table — the guard is per-code, not per-font.\nGot: {got:?}"
    );
}

#[test]
fn test_type3_font_named_symbol_uses_its_own_encoding() {
    // §9.6.6.3 makes /Encoding required and complete for Type 3, so a name
    // guess has nothing to add there — even when the name is exactly Symbol.
    let got = text(type3_with_differences("Symbol"));
    assert!(
        got.contains('\u{25A1}') && got.contains('\u{25B3}'),
        "a Type 3 font's /Differences is required and complete; its name must \
         not select another font's table.\nGot: {got:?}"
    );
}
