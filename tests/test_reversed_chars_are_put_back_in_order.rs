//! Show strings inside a ReversedChars sequence are put back in order.
//!
//! ISO 32000-1 §14.8.2.3.3: the marked-content tag `ReversedChars` "informs
//! the conforming reader that show strings within a marked-content sequence
//! contain characters in the reverse of page content order … only the
//! individual characters within each string shall be reversed". The tag
//! was recorded only as a page-wide flag and the strings were left as
//! drawn, to a direction detector that does not apply to Latin text.

use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn text(content: &str) -> String {
    PdfDocument::from_bytes(pdf(content))
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_each_reversed_string_reads_in_order() {
    let t = text("/ReversedChars BMC BT /F1 12 Tf 50 200 Td (olleH) Tj 40 0 Td (dlrow) Tj ET EMC");
    assert!(t.contains("Hello") && t.contains("world"), "{t:?}");
    assert!(!t.contains("olleH") && !t.contains("dlrow"), "{t:?}");
}

/// **The control.** Text after the sequence's EMC is as drawn, and so is a
/// TJ string outside it.
#[test]
fn test_text_outside_the_sequence_is_untouched() {
    let t = text(
        "/ReversedChars BMC BT /F1 12 Tf 50 200 Td (olleH) Tj ET EMC \
         BT /F1 12 Tf 50 150 Td (plain) Tj ET BT /F1 12 Tf 50 100 Td [(also) -200 (plain)] TJ ET",
    );
    assert!(t.contains("Hello"), "{t:?}");
    assert!(t.contains("plain") && t.contains("also"), "{t:?}");
}

/// A TJ array's strings are reversed one by one, not as a whole.
#[test]
fn test_a_tj_array_reverses_each_string() {
    let t = text("/ReversedChars BMC BT /F1 12 Tf 50 200 Td [(cba) -2000 (fed)] TJ ET EMC");
    assert!(t.contains("abc") && t.contains("def"), "{t:?}");
}
