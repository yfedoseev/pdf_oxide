//! A wrap marker drawn as its own run closes the wrap.
//!
//! Reports U+00AD surviving into `.text`, and names three shapes. Two of
//! them are settled the other way and `tests/test_soft_hyphen_battery.rs`
//! already pins them: a marker **inside one span** is a painted glyph (ISO
//! 32000-1:2008 Annex D Note 5, `docs/spec/pdf.md:41814` — WinAnsi 255 "shall
//! be typographically the same as hyphen"), and poppler, MuPDF, pdfium, pypdf
//! and pdfminer all keep it. Deleting it turned `Campus<shy>Main` into
//! `CampusMain`. So the issue's proposed gate — "no U+00AD may reach `.text`" —
//! deletes content, and its step "an unconditional `retain(|c| c != SHY)`" is
//! the change this crate already made and reverted with corpus measurement.
//!
//! The shape that is **not** covered by that battery is the issue's dominant
//! one: the producer draws the marker as its own text-showing operation. Both
//! placements it can choose are covered here, and before this file they did not
//! behave the same:
//!
//! | case | where the marker is drawn | before | now |
//! |---|---|---|---|
//! | trailing | end of the broken line | `"Politikwissenschaft"` | unchanged |
//! | leading | start of the continuation line | `"Po\n\u{ad}litikwissenschaft"` | `"Politikwissenschaft"` |
//!
//! The asymmetry is not in the geometry — both are the same wrap between the
//! same two runs — but in where the marker ends up after span assembly. Dumping
//! the spans shows why: a marker drawn at the start of the continuation line is
//! **merged into the continuation run**, so the fixture produces two spans,
//! `"Po"` and `"\u{ad}litikwissenschaft"`, and `apply_soft_hyphen_seam`'s
//! `text.strip_suffix('\u{ad}')` never matches. `apply_leading_marker_seam` is
//! that function mirrored: same classifier, same corpus-measured bands, marker
//! on the other side of the seam.
//!
//! Either way the geometry says a line ended between the two word halves, and
//! §14.8.2.2.3 (`docs/spec/pdf.md:37183`) says the producer has already
//! distinguished soft from hard "so that the consumer does not have to guess".
//! Nothing here guesses from the characters: the classifier judges the baseline
//! drop and the carriage return, which is why the same marker in
//! `Mac<shy>Donald` is kept — one baseline, no return, no wrap.

use pdf_oxide::PdfDocument;

/// `\255` is U+00AD under WinAnsiEncoding. Each entry is drawn as its own `Tj`,
/// so each becomes its own run and the seam between them is what is under test.
fn runs_page(runs: &[(&str, f32, f32)]) -> Vec<u8> {
    let mut content = String::from("BT /F1 10 Tf\n");
    for (text, x, y) in runs {
        content.push_str(&format!("1 0 0 1 {x} {y} Tm ({text}) Tj\n"));
    }
    content.push_str("ET\n");
    build(content.into_bytes())
}

fn build(content: Vec<u8>) -> Vec<u8> {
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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

fn text_of(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    doc.extract_text(0).expect("extract")
}

/// The marker is drawn at the end of the first line, as its own run.
#[test]
fn test_marker_run_at_a_line_end_closes_the_wrap() {
    let out = text_of(runs_page(&[
        ("Po", 300.0, 700.0),
        ("\\255", 311.2, 700.0),
        ("litikwissenschaft", 72.0, 686.0),
    ]));
    assert!(
        out.contains("Politikwissenschaft"),
        "a wrap whose marker is its own run must still close:\n{out:?}"
    );
    assert!(
        !out.contains('\u{ad}'),
        "a closed wrap must not leave its marker behind:\n{out:?}"
    );
}

/// The marker is drawn at the start of the second line, as its own run — the
/// placement that produces `"Po\n\u{ad}\nlitik"` in a naive assembly.
#[test]
fn test_marker_run_at_a_line_start_closes_the_wrap() {
    let out = text_of(runs_page(&[
        ("Po", 300.0, 700.0),
        ("\\255", 72.0, 686.0),
        ("litikwissenschaft", 75.2, 686.0),
    ]));
    assert!(
        out.contains("Politikwissenschaft"),
        "a wrap whose marker leads the continuation line must still close \
         (the dominant reported shape):\n{out:?}"
    );
    assert!(
        !out.contains('\u{ad}'),
        "a closed wrap must not leave its marker behind:\n{out:?}"
    );
}

/// The control, and the reason the two assertions above are not a licence to
/// delete markers.
///
/// Same three runs, same order, all on **one baseline** with no carriage
/// return. No line ended, so no wrap happened, and the marker is a hyphen the
/// page drew. If this went green alongside a blanket removal, the removal would
/// be deleting content — which is exactly what an earlier report's proposed gate asks for.
#[test]
fn test_a_marker_run_on_one_baseline_is_kept() {
    let out = text_of(runs_page(&[
        ("Mac", 300.0, 700.0),
        ("\\255", 316.7, 700.0),
        ("Donald", 319.9, 700.0),
    ]));
    assert!(
        out.contains('\u{ad}'),
        "a marker with no line break around it is a painted hyphen and must \
         survive (Annex D Note 5; poppler, MuPDF, pdfium, pypdf and pdfminer \
         all keep it):\n{out:?}"
    );
}
