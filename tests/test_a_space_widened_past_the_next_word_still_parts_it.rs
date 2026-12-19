//! A label set a word to a text object, each word ending in a space that
//! word spacing `Tw` widens so far its advance reaches over the next word,
//! which starts a word gap past the last inked glyph. The space stands: the
//! words are parted on every surface. So does an explicit space the same
//! font's next word is drawn over right against the ink: in one font the
//! space is that font's word boundary. And a roman word's space that an
//! italic word in another face starts inside: a change of face is a word
//! boundary. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    pdf(&labels())
}

fn labels() -> String {
    let words = [
        ("traced ", 373.91),
        ("back ", 387.80),
        ("to ", 398.66),
        ("the", 403.72),
        ("end ", 411.5),
        ("of", 424.0),
    ];
    let mut content: String = words
        .iter()
        .map(|(t, x)| format!("BT /F1 4.55 Tf {x} 263.03 Td 8 Tw ({t}) Tj ET\n"))
        .collect();
    content.push_str(
        "BT /F1 9 Tf 72 700 Td (the quiet river bends past the old mill where the light falls) Tj ET",
    );
    content
}

fn overdrawn() -> String {
    "BT /F2 7.6 Tf 323.02 39.97 Td 3 Tw (If ) Tj ET\n\
     BT /F2 7.6 Tf 327.81 39.97 Td 0 Tw (a lock number already stands) Tj ET\n\
     BT /F1 9 Tf 72 700 Td (the quiet river bends past the old mill) Tj ET"
        .to_string()
}

fn pdf(content: &str) -> Vec<u8> {
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 << /Type /Font /Subtype /Type1 \
         /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >> /F3 << /Type /Font /Subtype /Type1 \
         /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >> >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

fn face_change() -> String {
    "BT /F1 10.2 Tf 30 700 Td (sections twelve and fourteen) Tj ET\n\
     BT /F1 10.2 Tf 168.74 700 Td 1 Tw (of ) Tj 0 Tw ET\n\
     BT /F3 9.1 Tf 178.80 700 Td (RIVERACT. ) Tj ET\n\
     BT /F1 10.2 Tf 72 680 Td (the quiet river bends past the old mill) Tj ET"
        .to_string()
}

#[test]
fn test_a_space_before_a_word_in_another_face_still_parts_it() {
    let doc = PdfDocument::from_bytes(pdf(&face_change())).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(!html.contains("of<em>"), "the space before the italic word stands: {html}");
}

#[test]
fn test_a_space_overdrawn_by_the_same_fonts_next_word_still_parts_it() {
    let doc = PdfDocument::from_bytes(pdf(&overdrawn())).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("If a lock"), "the explicit space stands: {text}");
}

#[test]
fn test_a_space_widened_past_the_next_word_still_parts_it() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for (surface, s) in [("text", &text), ("markdown", &md), ("html", &html)] {
        assert!(s.contains("to the"), "the words are parted in {surface}: {s}");
        assert!(!s.contains("tothe"), "and not glued in {surface}: {s}");
    }
}
