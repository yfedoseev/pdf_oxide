//! A subscript of several glyphs on one lowered baseline (a digit, a
//! letter, a sign) reads as one subscript: either every glyph is written as
//! its subscript character or none is. Written in part (`T₂n-1`), the
//! script's first glyph read lowered and the rest read as text on the line,
//! which misstates what the subscript is. Invented text.

use pdf_oxide::PdfDocument;

/// A page whose line holds `T` and, after it, a subscript drawn as one run
/// per piece, each in its own font (a digit in the roman face, a letter in
/// the italic one, a sign in the symbol font), the pieces set end to end on
/// one baseline 1.5 pt below the line's.
fn page(pieces: &[(&str, &str)]) -> Vec<u8> {
    let mut runs = String::new();
    let mut x = 117.6f32;
    for (font, text) in pieces {
        runs.push_str(&format!("BT /{font} 6.97 Tf 1 0 0 1 {x:.2} 698.5 Tm ({text}) Tj ET\n"));
        x += 3.6 * text.chars().count() as f32;
    }
    let content = format!(
        "BT /F1 9.96 Tf 1 0 0 1 72 700 Tm (The term) Tj ET\n\
         BT /F2 9.96 Tf 1 0 0 1 112 700 Tm (T) Tj ET\n\
         {runs}\
         BT /F1 9.96 Tf 1 0 0 1 134 700 Tm (closes the first row of the grid.) Tj ET\n\
         BT /F1 9.5 Tf 1 0 0 1 72 686.0 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
         BT /F1 9.5 Tf 1 0 0 1 72 674.6 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n"
    );
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 8];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content.as_bytes());
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 7, "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>");
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

/// Whether `s` holds a subscript character (U+2080–U+209C).
fn has_script_char(s: &str) -> bool {
    s.chars().any(|c| ('\u{2080}'..='\u{209C}').contains(&c))
}

/// The glyphs of the script as read after `T`, up to the next space.
fn script_after_base(line: &str) -> String {
    let at = line
        .find("term T")
        .map(|i| i + "term T".len())
        .unwrap_or(line.len());
    line[at..]
        .chars()
        .take_while(|c| !c.is_whitespace())
        .collect()
}

fn assert_whole_or_plain(pieces: &[(&str, &str)]) {
    let doc = PdfDocument::from_bytes(page(pieces)).expect("open");
    let text = doc.extract_text(0).expect("text");
    let line = text.lines().find(|l| l.contains("The term")).unwrap_or("");
    let read = script_after_base(line);
    let lowered = read
        .chars()
        .filter(|c| ('\u{2080}'..='\u{209C}').contains(c))
        .count();
    let plain = read
        .chars()
        .filter(|c| c.is_alphanumeric() && !has_script_char(&c.to_string()))
        .count();
    assert!(
        lowered == 0 || plain == 0,
        "the subscript is written whole or not at all, not in part: {line:?} (script read {read:?})"
    );
}

/// A digit, a letter, a sign and a digit (`2n-1`), each in its own font.
#[test]
fn test_a_digit_letter_sign_subscript_is_written_whole_or_not_at_all() {
    assert_whole_or_plain(&[("F1", "2"), ("F2", "n"), ("F3", "-"), ("F1", "1")]);
}

/// Digits parted by a comma (`1,1`).
#[test]
fn test_a_comma_parted_subscript_is_written_whole_or_not_at_all() {
    assert_whole_or_plain(&[("F1", "1"), ("F2", ","), ("F1", "1")]);
}

/// A bracketed subscript (`(2)`): its brackets are written alike.
#[test]
fn test_a_bracketed_subscript_writes_both_brackets_alike() {
    let doc = PdfDocument::from_bytes(page(&[("F1", "(2"), ("F1", ")")])).expect("open");
    let text = doc.extract_text(0).expect("text");
    let line = text.lines().find(|l| l.contains("The term")).unwrap_or("");
    let open_low = line.contains('\u{208D}');
    let close_low = line.contains('\u{208E}');
    assert_eq!(open_low, close_low, "both brackets lowered or neither: {line:?}");
}

/// A single lowered digit is still written as its subscript character
/// (the case the rewrite exists for), so the rule above does not switch
/// the rewrite off.
#[test]
fn test_a_single_digit_subscript_is_still_written_lowered() {
    let doc = PdfDocument::from_bytes(page(&[("F1", "2")])).expect("open");
    let text = doc.extract_text(0).expect("text");
    let line = text.lines().find(|l| l.contains("The term")).unwrap_or("");
    assert!(line.contains("T\u{2082}"), "a lone subscript digit reads lowered: {line:?}");
}
