//! A line under a list item is the item's only when nothing says it begins
//! something else: a line set wholly in one face followed by a line in another
//! (a run-in subsection heading, then its text) and a contents entry that ends
//! in a leader and its page number (the number a run of its own) each end the
//! item, even at a loose leading. A line that mixes faces inside (an italic
//! term in roman text) wraps onto a line in the other face as any line does.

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

fn build_with_two_faces(objs_content: &str) -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R /F2 6 0 R /F3 7 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{objs_content}endstream", objs_content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        // The same face under another name, as a subset or a second font object gives it.
        b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ])
}

/// An italic numbered heading, then roman text a loose leading below it.
#[test]
fn test_an_italic_item_line_does_not_take_the_roman_line_below_it() {
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Method) Tj ET\n");
    c.push_str(
        "BT /F2 10 Tf 72 700 Td (2\\) Estimating the average footprint of a repository) Tj ET\n",
    );
    c.push_str("BT /F1 10 Tf 72 684.5 Td (To calculate the average footprint of an active repository we sum the energy used by each run.) Tj ET\n");
    let doc = PdfDocument::from_bytes(build_with_two_faces(&c)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let item_ends = html.find("</li>").expect("an item");
    let text_at = html.find("To calculate").expect("the roman line");
    assert!(
        text_at > item_ends,
        "html: the roman line joined the italic heading's item: {html}"
    );
}

/// Contents entries, each ending in a leader and its page number, set a loose
/// leading apart: a bulleted entry does not take the plain entries below it.
#[test]
fn test_a_contents_entry_ending_in_a_leader_does_not_take_the_line_below_it() {
    let entries = [
        "3.1. What is a medicinal product? ................................................ 5",
        "3.2. Classification of the products ............................................. 6",
        "3.3. Labelling and packaging of products .......................................... 8",
    ];
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Contents) Tj ET\n");
    let mut y = 715.0_f32;
    for (k, e) in entries.iter().enumerate() {
        // Only the first entry carries a bullet; the others follow it as plain lines.
        if k == 0 {
            c.push_str(&format!("BT /F1 10 Tf 74 {y} Td (\\225) Tj ET\n"));
        }
        let (title, number) = e.rsplit_once(' ').unwrap();
        // The title with its leader, the page number set against it, then a blank run
        // in another face and size, as word processors leave the line.
        c.push_str(&format!(
            "BT /F1 10 Tf 86 {y} Td ({title} ) Tj ({number}) Tj /F2 12 Tf ( ) Tj ET\n"
        ));
        y -= 15.5;
    }
    let doc = PdfDocument::from_bytes(build_with_two_faces(&c)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        !html.contains("5 3.2.") && !html.contains("6 3.3."),
        "html: an entry took the next: {html}"
    );
}

/// An italic term at the end of a line of roman text is part of the item; the
/// roman words after it on the next line are the item's too.
#[test]
fn test_an_item_whose_line_ends_in_an_italic_term_keeps_its_next_line() {
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Changes) Tj ET\n");
    c.push_str("BT /F1 10 Tf 74 715 Td (\\225) Tj ET\n");
    c.push_str(
        "BT /F1 10 Tf 86 715 Td (Added the Applications section and the layout guidance for the ) Tj /F2 10 Tf (Feature Description) Tj ET\n",
    );
    c.push_str("BT /F1 10 Tf 86 701 Td (section, and the device modes of the part.) Tj ET\n");
    let doc = PdfDocument::from_bytes(build_with_two_faces(&c)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert_eq!(html.matches("<li").count(), 1, "html: one item: {html}");
    let item_ends = html.find("</li>").expect("an item");
    assert!(
        html.find("device modes").expect("the second line") < item_ends,
        "html: the second line left its item: {html}"
    );
}

/// The same face under two font names (a subset prefix, a second font object) is
/// one face: the second line of an item is still the item's.
#[test]
fn test_an_item_whose_second_line_is_the_same_face_under_another_name_keeps_it() {
    let mut c = String::from("BT /F1 10 Tf 72 740 Td (Policy) Tj ET\n");
    c.push_str("BT /F1 10 Tf 74 715 Td (\\225) Tj ET\n");
    c.push_str("BT /F1 10 Tf 86 715 Td (Receiving gifts, favors, or benefits from individuals or entities conducting business) Tj ET\n");
    c.push_str(
        "BT /F3 10 Tf 86 701 Td (with the Organization on any matter of its operations.) Tj ET\n",
    );
    let doc = PdfDocument::from_bytes(build_with_two_faces(&c)).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert_eq!(html.matches("<li").count(), 1, "html: one item: {html}");
    assert!(
        html.find("with the Organization").expect("the second line")
            < html.find("</li>").expect("an item"),
        "html: the second line left its item: {html}"
    );
}
