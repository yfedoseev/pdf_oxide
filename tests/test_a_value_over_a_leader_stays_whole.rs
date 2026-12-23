//! A form's value is drawn over the dot leader printed under it, later in the
//! content stream and on the same baseline. The two are different text: the
//! value's words are not joined to the dots they touch, and its line reads
//! the value whole, after what it covers (ISO 32000-1 §8.2: objects are
//! stacked in the order they are specified).

use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in offsets {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("a well-formed page")
}

fn show(text: &str, x: f32) -> String {
    format!("BT /F1 10 Tf {x} 700 Td ({text}) Tj ET\n")
}

/// `Site: `, a leader of dots each shown on its own, and `value` over it.
fn form(value: &str, x: f32) -> PdfDocument {
    let mut content = show("Site: ", 72.0);
    for k in 0..16 {
        content += &show(".", 116.0 + 6.0 * k as f32);
    }
    page(&(content + &show(value, x)))
}

fn words(doc: &PdfDocument) -> Vec<String> {
    let words = doc.extract_words(0).expect("words");
    words.into_iter().map(|w| w.text).collect()
}

fn lines(doc: &PdfDocument) -> Vec<String> {
    let lines = doc.extract_text_lines(0).expect("lines");
    lines.into_iter().map(|l| l.text).collect()
}

#[test]
fn test_the_words_of_a_value_are_not_joined_to_the_leader() {
    let words = words(&form("47 Low Rd", 125.0));
    for word in ["Site:", "47", "Low", "Rd"] {
        assert_eq!(words.iter().filter(|w| *w == word).count(), 1, "{word}: {words:?}");
    }
    let dots: usize = words.iter().map(|w| w.matches('.').count()).sum();
    assert_eq!(dots, 16, "{words:?}");
}

#[test]
fn test_a_line_reads_the_value_whole_after_the_leader() {
    let doc = form("47 Low Rd", 125.0);
    let lines = lines(&doc);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("Site: ."), "{lines:?}");
    assert!(lines[0].ends_with(". 47 Low Rd"), "{lines:?}");
    let text = doc.extract_text(0).expect("text");
    assert!(text.trim_end().ends_with(". 47 Low Rd"), "{text:?}");
}

#[test]
fn test_a_value_over_a_leader_drawn_in_one_piece_is_a_word_of_its_own() {
    let doc = page(&(show("Sum ....................", 72.0) + &show("42 pcs", 110.0)));
    assert!(words(&doc).contains(&"42".to_string()), "{:?}", words(&doc));
    assert!(lines(&doc)[0].ends_with(". 42 pcs"), "{:?}", lines(&doc));
}

#[test]
fn test_a_word_drawn_in_kerned_pieces_is_still_one_word() {
    // `.` is kerned back under the arm of `T` by 0.11 em.
    let doc = page(&(show("T", 72.0) + &show(".", 77.0) + &show("S", 79.8) + &show("mith", 86.5)));
    assert_eq!(words(&doc), ["T.Smith"]);
}

#[test]
fn test_the_line_goes_on_after_a_value() {
    let content = show("Name", 72.0) + &show("............", 102.0) + &show("Town", 142.0);
    let doc =
        page(&(content + &show("Ann Lee", 103.0) + "BT /F1 10 Tf 72 688 Td (Next line) Tj ET\n"));
    assert_eq!(lines(&doc), ["Name ............ Ann Lee Town", "Next line"]);
    let text = doc.extract_text(0).expect("text");
    assert_eq!(text.trim_end(), "Name ............ Ann Lee Town\nNext line");
    let options = pdf_oxide::converters::ConversionOptions::default();
    let markdown = doc.to_markdown(0, &options).expect("markdown");
    assert!(markdown.contains("Ann Lee"), "{markdown:?}");
    assert!(markdown.contains("............"), "{markdown:?}");
    let html = doc.to_html(0, &options).expect("html");
    assert!(html.contains("Ann Lee"), "{html:?}");
}

/// Spaces paint nothing: a line that goes on in another font can be shown from
/// the line's start with spaces up to its place, and covers nothing.
#[test]
fn test_a_run_set_to_its_place_by_spaces_is_written_over_nothing() {
    let rest = format!("{}on page 8, and more", " ".repeat(18));
    let doc = page(&(show("Line 636", 72.0) + &show(&rest, 72.0) + &show("405 B", 300.0)));
    let text = doc.extract_text(0).expect("text");
    let read: Vec<&str> = text.split_whitespace().collect();
    assert_eq!(read.join(" "), "Line 636 on page 8, and more 405 B");
}

/// A stamp across a contents page is read after the lines it crosses, each
/// kept whole up to its page number.
#[test]
fn test_a_stamp_across_contents_lines_leaves_each_line_whole() {
    let mut content = String::new();
    let mut put = |size: f32, x: f32, y: f32, text: &str| {
        content.push_str(&format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
    };
    let titles = [
        "Range of the methods",
        "Choice of the samples for the trials",
        "Testing",
    ];
    for (k, title) in titles.into_iter().enumerate() {
        let y = 458.0 - 24.0 * k as f32;
        put(11.0, 105.0, y, &format!("6.{}", k + 1));
        put(11.0, 139.0, y, title);
        // The first leader begins where its title ends, the others past a gap.
        let from = if k == 0 { 243.0 } else { 330.0 };
        put(9.0, from, y, &".".repeat(((542.0 - from) / 2.5) as usize));
        // The number's baseline is a rounding above its line's.
        put(11.0, 546.0, y + 0.01, &format!("{}", 12 + k));
    }
    put(21.6, 145.0, 455.7, "SPECIMEN");
    put(21.6, 145.0, 431.7, "SPECIMEN");
    put(21.6, 222.0, 409.7, "of a printed book");
    let doc = page(&content);
    let text = doc.extract_text(0).expect("text");
    for (k, title) in titles.into_iter().enumerate() {
        let entry = text.lines().find(|l| l.contains(title)).unwrap_or_default();
        let after = entry.split(title).nth(1).unwrap_or_default();
        let leader = after.trim_start().trim_start_matches('.').trim_start();
        assert!(leader.starts_with(&format!("{}", 12 + k)), "{text}");
    }
    assert!(text.contains("SPECIMEN") && text.contains("of a printed book"), "{text}");
}
