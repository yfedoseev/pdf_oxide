//! A standard 14 font without `/Widths` advances each WinAnsi code above 127
//! by the AFM width of the glyph Annex D.2 puts at that code.
//!
//! ISO 32000-1:2008 §9.6.2.2 makes the metrics of the standard 14 fonts part
//! of the reader, so a font dictionary may leave out `/Widths`; Annex D.2
//! names the glyph at each WinAnsiEncoding code. The fixture shows Helvetica
//! and Times-Roman with no `/Widths`, `/FirstChar` or descriptor, as many
//! producers write them, and expects the Adobe Core 14 AFM advances (here
//! in 1000ths of an em, hard-coded from the AFM files).

use pdf_oxide::PdfDocument;

/// The codes shown: e-acute, u-dieresis, i-dieresis, trademark, registered,
/// copyright, sterling, degree, plusminus and the no-break space.
const CODES: [u8; 10] = [0xE9, 0xFC, 0xEF, 0x99, 0xAE, 0xA9, 0xA3, 0xB0, 0xB1, 0xA0];

/// Helvetica's AFM advances for `CODES`.
const HELVETICA: [f32; 10] = [556., 556., 278., 1000., 737., 737., 556., 400., 584., 278.];

/// Times-Roman's AFM advances for `CODES`.
const TIMES_ROMAN: [f32; 10] = [444., 500., 278., 980., 760., 760., 500., 400., 564., 250.];

/// One page showing every code of `CODES`, each between two `x`, in
/// `base_font` at 10 pt with `/WinAnsiEncoding`.
fn page(base_font: &str) -> Vec<u8> {
    let mut shown = Vec::new();
    for &c in &CODES {
        shown.extend_from_slice(b"x");
        shown.push(c);
    }
    shown.extend_from_slice(b"x");
    let mut content = b"BT /F1 10 Tf 72 700 Td <".to_vec();
    content.extend(shown.iter().flat_map(|b| format!("{b:02X}").into_bytes()));
    content.extend_from_slice(b"> Tj ET");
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
            "<< /Type /Font /Subtype /Type1 /BaseFont /{base_font} /Encoding /WinAnsiEncoding >>"
        )
        .into_bytes(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// The x origin of each character of the page, in reading order.
fn origins(pdf: Vec<u8>) -> Vec<(char, f32)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_chars(0)
        .expect("chars")
        .iter()
        .map(|c| (c.char, c.origin_x))
        .collect()
}

/// Each code advances the text position by its AFM width: the `x` after it
/// starts `width x 10 / 1000` points after the code itself.
fn assert_advances(base_font: &str, widths: &[f32; 10], x_width: f32) {
    let chars = origins(page(base_font));
    let xs: Vec<f32> = chars.iter().map(|&(_, x)| x).collect();
    // The text space runs x, code, x, code, ... from x = 72.
    let mut expected = 72.0;
    let mut want = Vec::new();
    for w in widths {
        want.push(expected);
        expected += x_width * 10.0 / 1000.0;
        want.push(expected);
        expected += w * 10.0 / 1000.0;
    }
    want.push(expected);
    // A no-break space may be reported or not; compare the `x` positions,
    // which every reading has.
    let x_origins: Vec<f32> = chars
        .iter()
        .filter(|&&(c, _)| c == 'x')
        .map(|&(_, x)| x)
        .collect();
    let want_x: Vec<f32> = want.iter().step_by(2).copied().collect();
    assert_eq!(x_origins.len(), want_x.len(), "{base_font}: {chars:?}");
    for (i, (got, want)) in x_origins.iter().zip(&want_x).enumerate() {
        assert!(
            (got - want).abs() < 0.05,
            "{base_font}: x #{i} at {got}, AFM puts it at {want} ({xs:?})"
        );
    }
}

#[test]
fn test_helvetica_latin1_codes_advance_by_their_afm_widths() {
    // Helvetica `x` is 500.
    assert_advances("Helvetica", &HELVETICA, 500.0);
}

#[test]
fn test_times_roman_latin1_codes_advance_by_their_afm_widths() {
    // Times-Roman `x` is 500.
    assert_advances("Times-Roman", &TIMES_ROMAN, 500.0);
}
