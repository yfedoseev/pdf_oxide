//! A form field's extracted text is what its appearance shows.
//!
//! A text field's `/V` is its data; the page shows its `/AP /N` appearance,
//! which a format action may have written differently — `1.00` for a `/V`
//! of `1`, `232,324.00` for `232324`. The appearance was read only when
//! `/V` was empty, so formatted values lost their formatting; a list box's
//! appearance, which shows its options, was never read at all. A viewer
//! regenerates appearances from `/V` when `/NeedAppearances` is true, and
//! then `/V` is what it shows.

use pdf_oxide::PdfDocument;

/// One appearance stream drawing `lines` top-down in Helvetica 10.
fn appearance(lines: &[&str]) -> String {
    let body: String = lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("BT /Helv 10 Tf 2 {} Td ({l}) Tj ET\n", 40 - 12 * i as i32))
        .collect();
    format!(
        "<< /Type /XObject /Subtype /Form /BBox [0 0 150 50] \
         /Resources << /Font << /Helv 9 0 R >> >> /Length {} >>\nstream\n{body}endstream",
        body.len()
    )
}

fn form(need_appearances: bool) -> Vec<u8> {
    let content = "BT /Helv 10 Tf 72 700 Td (Amount:) Tj ET\n";
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 6 0 R 7 0 R 13 0 R] \
             /NeedAppearances {need_appearances} >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Annots [5 0 R 6 0 R 7 0 R 13 0 R] /Resources << /Font << /Helv 9 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        // A number the format action wrote with two decimals.
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (amount) /V (1) \
         /Rect [140 690 290 740] /AP << /N 10 0 R >> >>"
            .to_string(),
        // An appearance that draws other text than the value, inside the
        // widget: the page shows that text.
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (count) /V (7) \
         /Rect [140 600 290 650] /AP << /N 11 0 R >> >>"
            .to_string(),
        // A list box: its appearance shows its options.
        "<< /Type /Annot /Subtype /Widget /FT /Ch /T (colour) /V (Green) \
         /Opt [(Red) (Green) (Blue)] /Rect [140 500 290 550] /AP << /N 12 0 R >> >>"
            .to_string(),
        "<< >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        appearance(&["1.00"]),
        appearance(&["Quarterly Report Header"]),
        appearance(&["Red", "Green", "Blue"]),
        // A comb field: the appearance sets each character in its own cell.
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (code) /V (abcdefgh) /Ff 16777216 \
         /MaxLen 8 /Rect [140 400 290 450] /AP << /N 14 0 R >> >>"
            .to_string(),
        appearance(&["a b c d e f g h"]),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn text(need_appearances: bool) -> String {
    let doc = PdfDocument::from_bytes(form(need_appearances)).expect("open");
    doc.extract_text(0).expect("text")
}

#[test]
fn test_a_formatted_value_is_read_as_shown() {
    let t = text(false);
    assert!(t.contains("1.00"), "the formatted value was lost:\n{t}");
}

#[test]
fn test_an_appearance_drawing_other_text_than_the_value_is_read_as_drawn() {
    let t = text(false);
    assert!(t.contains("Quarterly Report Header"), "the page shows the appearance:\n{t}");
}

#[test]
fn test_a_list_box_shows_its_options() {
    let t = text(false);
    assert!(t.contains("Red") && t.contains("Blue"), "{t}");
}

#[test]
fn test_need_appearances_keeps_the_value() {
    let t = text(true);
    assert!(!t.contains("1.00"), "a viewer regenerates from /V:\n{t}");
    assert!(t.contains("Green") && !t.contains("Blue"), "{t}");
}

#[test]
fn test_an_appearance_that_only_spaces_the_value_out_is_not_read() {
    // A comb field's cells, or a multi-line field's wrapping, change only
    // the whitespace; the value is the text.
    let t = text(false);
    assert!(t.contains("abcdefgh"), "{t}");
}
