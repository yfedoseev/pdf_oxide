//! A bullet item whose lines are set at a loose leading (1.45 times the font
//! size, as word processors set it) keeps its continuation line inside the item,
//! and a paragraph that follows the list after a paragraph gap is not part of it.

use pdf_oxide::converters::ConversionOptions;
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

fn page() -> Vec<u8> {
    page_at(14.5)
}

/// The same list with each item's second line `leading` points below its first.
fn page_at(leading: f32) -> Vec<u8> {
    page_with(leading, 86.0)
}

/// The same list with the items' text starting at `text_x` (the bullet is at 74).
fn page_with(leading: f32, text_x: f32) -> Vec<u8> {
    let items = [
        (
            "Fast conversion rate with low supply current over the whole",
            "operating range of the device",
        ),
        (
            "Wide input voltage range suited to battery operated systems",
            "and to regulated supply rails",
        ),
        ("Small package with an exposed pad for the heat of the part", "on the board"),
    ];
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Features) Tj ET\n");
    let mut y = 720.0_f32;
    for (first, rest) in items {
        c.push_str(&format!("BT /F1 10 Tf 74 {y} Td (\\225) Tj ET\n"));
        c.push_str(&format!("BT /F1 10 Tf {text_x} {y} Td ({first}) Tj ET\n"));
        y -= leading;
        c.push_str(&format!("BT /F1 10 Tf {text_x} {y} Td ({rest}) Tj ET\n"));
        y -= 22.0;
    }
    // A paragraph after the list, a paragraph gap below the last item.
    c.push_str(&format!(
        "BT /F1 10 Tf 72 {} Td (Ordering information follows in the next section.) Tj ET\n",
        y - 4.0
    ));
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

#[test]
fn test_a_wrapped_bullet_item_at_loose_leading_keeps_its_second_line() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("over the whole operating range")
            || html.contains("over the whole\noperating range"),
        "html: the continuation stays in its item: {html}"
    );
    assert_eq!(html.matches("<li").count(), 3, "html: three items: {html}");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(
        md.contains("over the whole operating range"),
        "markdown: continuation in the item: {md}"
    );
    assert_eq!(
        md.lines().filter(|l| l.starts_with("- ")).count(),
        3,
        "markdown: three items: {md}"
    );
}

#[test]
fn test_a_paragraph_after_a_bullet_list_is_not_part_of_its_last_item() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let item = html.find("on the board").expect("last item");
    let after = html.find("Ordering information").expect("paragraph");
    assert!(
        html[item..after].contains("</li>") && html[item..after].contains("</ul>"),
        "html: the paragraph follows the list: {html}"
    );
}

/// One full-width item that ends its sentence on its line, then a paragraph
/// set 1.45 times the size below it, as the next line of a loose leading is.
fn page_with_a_paragraph_under_the_last_item() -> Vec<u8> {
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Features) Tj ET\n");
    c.push_str("BT /F1 10 Tf 74 720 Td (\\225) Tj ET\n");
    c.push_str("BT /F1 10 Tf 86 720 Td (Fast conversion rate with low supply current over the whole range.) Tj ET\n");
    c.push_str("BT /F1 10 Tf 72 705.5 Td (Ordering information follows in the next section of this sheet.) Tj ET\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

/// A line that ends a sentence does not take the next line into its item when
/// that line lies a loose leading below: a new sentence begins a new paragraph.
#[test]
fn test_a_sentence_ending_item_line_does_not_take_the_paragraph_below_it() {
    let doc = PdfDocument::from_bytes(page_with_a_paragraph_under_the_last_item()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        !html.contains("whole range. Ordering information"),
        "html: the paragraph joined the item: {html}"
    );
}

/// Leading of one and a half times the size and a little over (a 10 pt face on
/// 15.5 pt) is common in word-processor output; a wrapped line there is still
/// the item's.
#[test]
fn test_a_wrapped_bullet_item_at_one_and_a_half_leading_keeps_its_second_line() {
    let doc = PdfDocument::from_bytes(page_at(15.5)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("over the whole operating range")
            || html.contains("over the whole\noperating range"),
        "html: the continuation stays in its item: {html}"
    );
    assert_eq!(html.matches("<li").count(), 3, "html: three items: {html}");
}

/// A hanging indent wider than a line's height (the bullet at the margin, the
/// text 22 pt in, as word processors set it) puts every wrapped line further
/// right than the bullet's own width: it is still the item's.
#[test]
fn test_a_wrapped_bullet_item_with_a_wide_hanging_indent_keeps_its_second_line() {
    let doc = PdfDocument::from_bytes(page_with(14.5, 96.0)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("over the whole operating range")
            || html.contains("over the whole\noperating range"),
        "html: the continuation stays in its item: {html}"
    );
    assert_eq!(html.matches("<li").count(), 3, "html: three items: {html}");
}

/// Two-column datasheets set their lists at nearly twice the size (a 10 pt face
/// on 18.6 pt): a wrapped line that begins exactly under the item's text, the
/// bullet hanging at the margin, is still the item's.
#[test]
fn test_a_wrapped_bullet_item_aligned_to_its_hanging_text_at_wide_leading_keeps_its_second_line() {
    let doc = PdfDocument::from_bytes(page_with(18.6, 96.0)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains("over the whole operating range")
            || html.contains("over the whole\noperating range"),
        "html: the continuation stays in its item: {html}"
    );
    assert_eq!(html.matches("<li").count(), 3, "html: three items: {html}");
}
