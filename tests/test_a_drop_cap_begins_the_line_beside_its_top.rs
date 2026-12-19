//! A drop cap two lines tall is drawn on the baseline of its paragraph's
//! second line, and the rest of the first word continues beside its top, on
//! the first line. The capital begins that first line; the second line, which
//! starts under the continuation, reads on its own. Invented text.

use pdf_oxide::PdfDocument;

/// A paragraph whose `T` (24 pt) sits on the second line's baseline 466, with
/// `he quick brown fox jumps over the lazy dog-` beside its top at 476 and
/// `ged hound, then rests by the river bank` on the line below at 464.
fn page() -> Vec<u8> {
    // Helvetica `T` advances 0.611 em: 24 pt puts its right edge at 104.66;
    // the continuation starts a small step to its right, as a drop cap does.
    let content = "BT /F1 24 Tf 1 0 0 1 90 466.3 Tm (T) Tj \
                   1 0 0 1 106.5 476.3 Tm /F1 10 Tf \
                   [(he)-270(quick)-270(brown)-270(fox)-270(jumps)-270(over)-270(the)-270(lazy)-270(dog-)] TJ \
                   0 -11.95 TD [(ged)-270(hound,)-270(then)-270(rests)-270(by)-270(the)-270(river)-270(bank)] TJ \
                   -16.5 -11.95 TD [(and)-270(the)-270(day)-270(goes)-270(on)-270(as)-270(it)-270(always)-270(has)] TJ ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 600] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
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

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(page()).expect("open")
}

/// The line of `text` holding `needle`.
fn line_of<'a>(text: &'a str, needle: &str) -> &'a str {
    text.lines()
        .find(|l| l.contains(needle))
        .unwrap_or_else(|| panic!("{needle} read: {text:?}"))
}

#[test]
fn test_a_drop_cap_begins_the_first_line_beside_it_in_text() {
    let t = doc().extract_text(0).expect("text");
    assert!(
        line_of(&t, "quick brown").contains("The quick brown fox"),
        "the capital begins the line beside its top: {t:?}"
    );
    assert!(
        line_of(&t, "hound").contains("ged hound, then rests"),
        "the second line reads on its own: {t:?}"
    );
    assert!(!t.contains("Theged") && !t.contains("Tged"), "{t:?}");
}

#[test]
fn test_a_drop_cap_begins_the_first_line_beside_it_in_markdown() {
    let md = doc()
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("The quick brown fox"), "{md:?}");
    assert!(md.contains("ged hound, then rests"), "{md:?}");
    assert!(!md.contains("Theged") && !md.contains("Tged"), "{md:?}");
}

/// A chapter number set large (60 pt) with the chapter's bold title beside its
/// top, drawn after the number, a bold term of the body's size further
/// down the page, and nothing on the number's own
/// baseline beside it: the title is no paragraph's first line, and the number
/// reads before it.
fn chapter_page() -> Vec<u8> {
    // Drawn as such pages draw it: the word `CHAPTER` above, then the
    // title, then the number.
    let content = "BT /F1 12 Tf 1 0 0 1 98.39 664.51 Tm (CHAPTER) Tj ET \
                   BT /F1 59.78 Tf 1 0 0 1 98.39 604.74 Tm (5) Tj ET \
                   BT /F2 24.79 Tf 1 0 0 1 167.33 630.9 Tm [(Ordinary)-250(Measures)] TJ ET \
                   BT /F2 9.96 Tf 1 0 0 1 414.96 489.16 Tm (ordinary measures) Tj \
                   /F1 9.96 Tf (.) Tj ET \
                   BT /F1 9.96 Tf 1 0 0 1 332.91 345.7 Tm (.) Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 520 760] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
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

#[test]
#[ignore = "open: a chapter number set large reads after the title beside its top"]
fn test_a_chapter_number_reads_before_the_title_beside_its_top() {
    let t = PdfDocument::from_bytes(chapter_page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let (number, title) = (t.find('5').expect("number"), t.find("Ordinary").expect("title"));
    assert!(number < title, "the number reads first: {t:?}");
    assert!(t.contains("Ordinary Measures"), "the title reads whole: {t:?}");
}
