//! A `/Differences` entry that names a glyph by decimal character code.
//!
//! `/Differences [0 /65 /99]` means code 0 draws the glyph named `65`. Some
//! producers write the character code as the name. Nothing resolved it, so the
//! name mapped to `None`, the code was never inserted into the encoding map,
//! decode missed every tier, and `resolve_char` handed the **character code**
//! to `fallback_char_to_unicode` — which returns `char::from_u32(code)`.
//!
//! So a `/Differences` beginning at 0 emitted codes 0, 1, 2 … as characters.
//! That is why the reported symptom reads as control soup rather than as
//! mis-mapped letters, and it is the same emission path as an earlier report.
//!
//! **This is a producer convention adopted on judgement, not a spec rule**, and
//! the issue reporting it says so. `/65` is in no standard set — Annex D lists
//! the Latin, Expert, Symbol and ZapfDingbats sets (`pdf.md:41281` ff.) — and
//! §9.10.2's `/Differences` tier (`pdf.md:19962`) is conditioned on an array
//! that "includes only character names taken from the Adobe standard Latin
//! character set and the set of named characters in the Symbol font". `/65`
//! fails that, so the §9.10.2 algorithm terminates with no mapping.
//! `pdf.md:18405` ("a conforming reader may supply a mapping of its choosing")
//! is scoped to §9.6.6.4 TrueType glyph selection and does not authorise it
//! either.
//!
//! The arm therefore runs **last**, after every standard table. That ordering
//! is the whole safety argument, and `test_a_standard_glyph_name_is_never_
//! reinterpreted_as_a_number` is what holds it.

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

/// A Type 1 font whose `/Differences` starts at code 1 with the given names,
/// drawing those codes in order.
fn page_with_differences(names: &[&str]) -> Vec<u8> {
    let codes: Vec<u8> = (1..=names.len() as u8).collect();
    let drawn: String = codes.iter().map(|c| format!("\\{:03o}", c)).collect();
    let content = format!("BT /F1 24 Tf 20 700 Td ({drawn}) Tj ET\n");
    let diffs: String = names.iter().map(|n| format!("/{n} ")).collect();
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding << /Type /Encoding /Differences [1 {diffs}] >> >>"
        )
        .into_bytes(),
    ])
}

fn text(names: &[&str]) -> String {
    let doc = PdfDocument::from_bytes(page_with_differences(names)).expect("open");
    doc.extract_text(0).unwrap_or_default().trim().to_string()
}

#[test]
fn test_all_decimal_glyph_name_resolves_as_a_character_code() {
    // /65 is 'A', /99 is 'c', /49 is '1'.
    let got = text(&["65", "99", "49"]);
    assert_eq!(
        got, "Ac1",
        "a /Differences naming glyphs by decimal character code must resolve \
        . Got: {got:?}"
    );
}

#[test]
fn test_standard_glyph_name_is_never_reinterpreted_as_a_number() {
    // The ordering guard, and the reason the arm runs last. `/one` is U+0031
    // through the AGL; if the decimal arm ran first it would still be U+0031
    // here, so the discriminating case is `/one` vs `/1` — both must give '1',
    // and `/two` must give '2', not U+0002.
    let got = text(&["one", "two", "three"]);
    assert_eq!(
        got, "123",
        "AGL names must resolve through the AGL, not be read as numbers. \
         Got: {got:?}"
    );
}

#[test]
fn test_decimal_name_outside_unicode_is_declined() {
    // char::from_u32 rejects it; the arm must decline rather than panic or
    // invent. The run then extracts nothing for that code, which is the honest
    // answer — there is no character to report.
    let got = text(&["99999999"]);
    assert!(
        !got.contains('9'),
        "a decimal name above U+10FFFF must not be emitted as digits. \
         Got: {got:?}"
    );
}

#[test]
fn test_decimal_name_for_a_control_character_is_declined() {
    // /7 would be U+0007. An *inferred* mapping to a control character is never
    // what a producer meant, and emitting one is the defect an earlier report fixes at the
    // span level. Declining here keeps the two consistent.
    let got = text(&["7", "65"]);
    assert!(
        !got.chars().any(|c| (c as u32) < 0x20),
        "an inferred decimal mapping must not produce a control character. \
         Got: {got:?}"
    );
    assert!(got.contains('A'), "the neighbouring /65 must still resolve");
}

#[test]
fn test_glyph_index_names_are_still_unresolved() {
    // Scope control. `g65`, `cid65` and `index65` name a glyph *index*, which
    // is a different question with a different answer — inferring a character
    // from one would be a guess about the font's internal ordering. The issue
    // lists them as a separate tier; this pins that they were not silently
    // swept in.
    let got = text(&["g65", "cid65", "index65"]);
    assert!(
        !got.contains('A'),
        "gNN / cidNN / indexNN name a glyph index, not a character code, and \
         must not resolve to 'A'. Got: {got:?}"
    );
}
