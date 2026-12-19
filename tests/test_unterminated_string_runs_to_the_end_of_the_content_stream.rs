//! A literal string that is never closed runs to the end of the content
//! stream, and the parser stops there — once.
//!
//! ISO 32000-1:2008 §7.3.4.2: a literal string is "enclosed in parentheses"
//! and its parentheses "shall be balanced". A stream that opens one and never
//! closes it is corrupt from that point; a reader cannot know where the
//! string was meant to end, and pdf.js and MuPDF both take the end of the
//! data as the end of the string and stop parsing. This parser instead
//! reported the string as unparseable, skipped one byte and tried again from
//! the next character — so every `(` in the corrupt tail scanned to the end
//! of the data in turn. A 425 KB file whose 754 KB form stream carries 1,700
//! unbalanced parentheses took 55 s to extract one page: the cost
//! was quadratic in the length of the tail, and a small file could hold a
//! service's CPU for a minute.
//!
//! The text before the corruption is kept; the tail is one string that no
//! operator shows, so none of it reaches the output; and the whole page is
//! parsed in one pass. The time bound below is generous — the quadratic
//! parse of this fixture takes well over a minute in a debug build.

mod common;

use pdf_oxide::PdfDocument;

fn pdf_with(content: Vec<u8>) -> Vec<u8> {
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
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

/// Sound text, then a corrupt tail: `open` unbalanced `(` each followed by
/// a hundred bytes of filler that looks like operators.
fn page_with_corrupt_tail(open: usize) -> Vec<u8> {
    let mut c = b"BT /F1 12 Tf 72 700 Td (Hello before the damage) Tj ET\n".to_vec();
    for i in 0..open {
        c.extend_from_slice(
            format!(
                "(junk{i} 1 0 0 1 10 10 cm 0 0 m 5 5 l S BT (later) Tj ET q Q W n f B b* h re "
            )
            .as_bytes(),
        );
    }
    pdf_with(c)
}

#[test]
fn test_text_before_the_damage_is_kept_and_the_tail_is_not_shown() {
    let doc = PdfDocument::from_bytes(page_with_corrupt_tail(50)).expect("parses");
    let text = doc.extract_text(0).expect("extracts");
    assert!(text.contains("Hello before the damage"), "{text:?}");
    assert!(!text.contains("later") && !text.contains("junk"), "{text:?}");
}

#[test]
fn test_thousands_of_unbalanced_parentheses_parse_in_one_pass() {
    // 3,000 unbalanced `(` over ~300 KB: the one-byte-skip recovery scans
    // 3,000 × ~150 KB ≈ 450 MB and takes minutes in a debug build.
    let doc = PdfDocument::from_bytes(page_with_corrupt_tail(3000)).expect("parses");
    let started = common::cost::thread_cpu();
    let text = doc.extract_text(0).expect("extracts");
    let elapsed = common::cost::thread_cpu().saturating_sub(started);
    assert!(text.contains("Hello before the damage"), "{text:?}");
    assert!(
        elapsed.as_secs() < 5,
        "the corrupt tail must be parsed once, not once per parenthesis; took {elapsed:?}"
    );
}
