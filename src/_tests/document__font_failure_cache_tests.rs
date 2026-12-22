use super::*;

fn build_pdf(bodies: &[String]) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in bodies.iter().enumerate() {
        offsets.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", bodies.len() + 1).as_bytes(),
    );
    for off in &offsets {
        buf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            bodies.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn stream(dict_extra: &str, content: &str) -> String {
    format!("<< {dict_extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
}

/// A page drawing `/Fm1` (a form with its own `/Font` dictionary naming an
/// object that is not a font) `times` times.
fn page_drawing_a_form_with_an_unreadable_font(times: usize) -> Vec<u8> {
    let draws = "/Fm1 Do ".repeat(times);
    build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
             /Resources << /XObject << /Fm1 5 0 R >> >> >>"
            .to_string(),
        stream("", &draws),
        stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 300 200] \
                 /Resources << /Font << /F2 6 0 R >> >>",
            "BT /F2 12 Tf 20 100 Td (Form text) Tj ET",
        ),
        "[ 1 2 3 ]".to_string(),
    ])
}

fn bad_font_parses() -> usize {
    crate::fonts::font_dict::NON_DICTIONARY_PARSES.with(|c| c.get())
}

/// A font that cannot be built is attempted once per document, however
/// often the form that names it is drawn; each use still reports it.
#[test]
fn test_a_font_that_failed_to_build_is_not_parsed_again_by_each_use() {
    let doc =
        PdfDocument::from_bytes(page_drawing_a_form_with_an_unreadable_font(5)).expect("parse");
    let before = bad_font_parses();
    let text = doc.extract_text(0).expect("extract");
    assert!(text.contains("Form text"), "{text:?}");
    assert_eq!(bad_font_parses() - before, 1, "five draws, one parse");
    let warned: Vec<_> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.category.as_str() == "font_load_failed")
        .collect();
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(warned[0].message.contains("F2"), "{}", warned[0].message);

    // A second extraction of the page reuses the recorded failure too.
    let _ = doc.extract_text(0).expect("again");
    assert_eq!(bad_font_parses() - before, 1);
}

/// Guard: a sound font is unaffected by the failure cache.
#[test]
fn test_a_sound_font_is_still_cached_and_used() {
    let bytes = build_pdf(&[
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        stream("", "BT /F1 12 Tf 20 100 Td (Sound text) Tj ET"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ]);
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(doc.extract_text(0).expect("extract").contains("Sound text"));
    assert!(!doc
        .structured_warnings()
        .iter()
        .any(|w| w.category.as_str() == "font_load_failed"));
}
