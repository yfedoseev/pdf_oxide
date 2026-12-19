//! ISO 32000-1:2008 §9.6.6 — a font's `/Encoding` says what its codes mean, and
//! a UTF-8 guess must not overrule it.
//!
//! §9.6.6.1 (`docs/spec/pdf.md:17690`) makes `/Differences` explicit evidence:
//! it "shall describe the differences from the specified encoding", naming a
//! glyph for each code. A code covered by `/Differences` is not ambiguous.
//!
//! `append_advance_buffer` carried a heuristic for producers that emit UTF-8
//! byte sequences inside string literals for fonts declaring only a Latin
//! encoding with no `/ToUnicode`. It fired whenever the whole slice was
//! valid UTF-8 and decoded to at least one codepoint above U+00FF — **without
//! checking whether the font already said what those codes mean.**
//!
//! An EBCDIC-through-glyph-names `/Differences` is exactly the case that breaks.
//! IRS Form 1116's instructions encode `"If "` as `C9 86 40`, and:
//!
//! * `0xC9 -> /I`, `0x86 -> /f`, `0x40 -> /space` in the font's own array;
//! * `C9 86` is *also* a well-formed UTF-8 pair —
//!   `(0xC9 & 0x1F) << 6 | (0x86 & 0x3F)` = **U+0246**, LATIN CAPITAL LETTER E
//!   WITH STROKE — and `0x40` is `@`.
//!
//! So the heuristic replaced `If ` with `Ɇ@`, three characters collapsing to
//! two, and U+0246 is a codepoint no glyph name in that font maps to. All six
//! reference extractors — poppler, MuPDF, pdfminer, pypdf, pdfium, pdfplumber —
//! produce the correct text.
//!
//! The release plan attributed this to "a composition or ligature step" and said
//! not to start coding until that pass was identified. It is not a composition
//! pass; the arithmetic above identifies it exactly, and the fix is to let the
//! font's own encoding win.

use pdf_oxide::PdfDocument;

fn stream_obj(dict: &str, body: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", body.len()).into_bytes(),
        body.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// A page drawing `codes` in a Standard-14 font whose `/Differences` maps the
/// EBCDIC code page through glyph names, with **no** `/ToUnicode` — the shape
/// of the reported document.
fn ebcdic_page(codes: &[u8]) -> Vec<u8> {
    let mut content = b"BT /F1 12 Tf 40 700 Td <".to_vec();
    for c in codes {
        content.extend_from_slice(format!("{c:02X}").as_bytes());
    }
    content.extend_from_slice(b"> Tj ET\n");

    // The EBCDIC letters this test needs, written as /Differences.
    let differences = "\
        64 /space \
        122 /colon \
        129 /a /b /c /d /e /f /g /h /i \
        145 /j /k /l /m /n /o /p /q /r \
        162 /s /t /u /v /w /x /y /z \
        193 /A /B /C /D /E /F /G /H /I \
        209 /J /K /L /M /N /O /P /Q /R \
        226 /S /T /U /V /W /X /Y /Z";

    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
             /Encoding << /Type /Encoding /Differences [{differences}] >> >>"
        )
        .into_bytes(),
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

fn extract(codes: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(ebcdic_page(codes)).expect("fixture parses");
    doc.extract_text(0).unwrap_or_default()
}

/// `C9 86 40` is `I`, `f`, `space` through the font's `/Differences`.
const IF_SPACE: &[u8] = &[0xC9, 0x86, 0x40];

#[test]
fn test_bytes_really_are_valid_utf8() {
    // The control for the whole file: if this slice were not well-formed UTF-8
    // the heuristic could not have fired and the test would prove nothing.
    let as_utf8 = std::str::from_utf8(IF_SPACE).expect("the bytes are valid UTF-8");
    assert_eq!(
        as_utf8, "\u{0246}@",
        "C9 86 decodes to U+0246 and 40 to '@' — which is exactly the wrong \
         output the heuristic produced"
    );
    assert!(
        as_utf8.chars().any(|c| c as u32 > 0xFF),
        "and it contains a codepoint above U+00FF, which is what the heuristic \
         tested for"
    );
}

#[test]
fn test_ebcdic_differences_run_decodes_through_its_encoding() {
    let text = extract(IF_SPACE);
    assert!(
        text.contains("If"),
        "the font's /Differences maps C9 -> /I and 86 -> /f, and §9.6.6.1 makes \
         that explicit evidence about these codes. A UTF-8 reading of the same \
         bytes gives U+0246 '@', which no glyph name in this font maps to. \
         Extracted: {text:?}"
    );
    assert!(
        !text.contains('\u{0246}'),
        "U+0246 is the UTF-8 misreading and must not appear: {text:?}"
    );
}

#[test]
fn test_longer_ebcdic_run_decodes_correctly() {
    // "Caution:" — the plan's own worked example, and a run whose bytes are
    // *not* valid UTF-8, so it decoded correctly even before the fix. It is
    // here so a fix that broke ordinary EBCDIC decoding fails loudly.
    let text = extract(&[0xC3, 0x81, 0xA4, 0xA3, 0x89, 0x96, 0x95, 0x7A]);
    assert!(text.contains("Caution:"), "the eight EBCDIC codes spell 'Caution:': {text:?}");
}

#[test]
fn test_font_without_differences_still_gets_the_utf8_recovery() {
    // The counter-case, and the reason the heuristic exists. With no
    // /Encoding at all there is no explicit evidence about these codes, so
    // reading a valid UTF-8 sequence as UTF-8 recovers text that would
    // otherwise be Latin-1 mojibake.
    let content = b"BT /F1 12 Tf 40 700 Td <D09FD180D0B8D0B2D0B5D182> Tj ET\n".to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream_obj("", &content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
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

    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    let text = doc.extract_text(0).unwrap_or_default();
    assert!(
        text.contains("Привет"),
        "a font with no /Encoding gives no evidence about its codes, so a \
         well-formed UTF-8 run must still be recovered as UTF-8: {text:?}"
    );
}
