//! A contents page keeps each entry's page number on the entry's line.
//!
//! The entries are set at the left, the page numbers flush at the right
//! margin; where an entry is long a leader of dots fills the gap, and where
//! it is short nothing does. A page number is no column of its own to be
//! read after the entries: it stands on its entry's baseline, which is what
//! makes the pair one row, and the text and Markdown surfaces keep the pair
//! on one line.

use pdf_oxide::document::PdfDocument;

/// (indent, label, title, leader, page number), top to bottom at 22 pt, the
/// sub-entries at 12 pt.
const ENTRIES: [(i32, &str, &str, bool, &str); 8] = [
    (0, "1", "Introduction and statement of the main results", false, "2"),
    (0, "2", "Invariant sets of weakly convex functions for the flow", false, "7"),
    (0, "3", "Second order bounds for potentials", false, "11"),
    (15, "3.1", "Weak semiconvexity implies weak semiconcavity", true, "11"),
    (15, "3.2", "Weak semiconcavity implies weak semiconvexity", true, "12"),
    (15, "3.3", "Proof of the second theorem in the text above", true, "15"),
    (0, "4", "Logarithmic inequality for bridges", false, "17"),
    (0, "5", "Appendix", false, "22"),
];

fn contents_pdf() -> Vec<u8> {
    let mut content = String::from("BT /F1 10 Tf\n");
    content.push_str("1 0 0 1 92 513 Tm (Contents) Tj\n");
    let mut y = 491.0f32;
    for (i, (indent, label, title, leader, page)) in ENTRIES.iter().enumerate() {
        let x = 92 + indent;
        let font = if *leader { "/F1" } else { "/F2" };
        content.push_str(&format!("{font} 10 Tf 1 0 0 1 {x} {y:.1} Tm ({label} ) Tj\n"));
        let tx = x + 15 + if *indent > 0 { 7 } else { 0 };
        let dots = if *leader {
            " . . . . . . . . . . . . . . . . . . . . . . . ."
        } else {
            ""
        };
        content.push_str(&format!("1 0 0 1 {tx} {y:.1} Tm ({title} {dots}) Tj\n"));
        content.push_str("/F1 10 Tf\n");
        let px = if page.len() == 1 { 514 } else { 509 };
        content.push_str(&format!("1 0 0 1 {px} {y:.1} Tm ({page}) Tj\n"));
        y -= if i == 2 || i == 5 {
            22.0
        } else if (2..5).contains(&i) {
            12.0
        } else {
            22.0
        };
    }
    content.push_str("ET");
    build_minimal_pdf_raw(content.as_bytes(), b"/Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]")
}

fn has_entry_with_page(text: &str, title: &str, page: &str) -> bool {
    text.lines()
        .any(|l| l.contains(title) && l.trim_end().ends_with(page))
}

#[test]
fn test_each_contents_entry_keeps_its_page_number_on_its_line() {
    let doc = PdfDocument::from_bytes(contents_pdf()).expect("parse fixture");
    let text = doc.extract_text(0).expect("extract text");
    for (_, _, title, _, page) in ENTRIES {
        assert!(has_entry_with_page(&text, title, page), "{title} .. {page} apart:\n{text}");
    }
}

#[test]
fn test_each_contents_entry_keeps_its_page_number_on_its_line_in_markdown() {
    let doc = PdfDocument::from_bytes(contents_pdf()).expect("parse fixture");
    let md = doc
        .to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown");
    let plain = md.replace("**", "");
    for (_, _, title, _, page) in ENTRIES.iter().filter(|e| !e.3).copied() {
        assert!(has_entry_with_page(&plain, title, page), "{title} .. {page} apart:\n{md}");
    }
}

fn build_minimal_pdf_raw(content: &[u8], page_extra: &[u8]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.4\n".to_vec();

    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    let off2 = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

    let off3 = pdf.len();
    pdf.extend_from_slice(b"3 0 obj\n<< ");
    pdf.extend_from_slice(page_extra);
    pdf.extend_from_slice(
        b" /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>\nendobj\n",
    );

    let off4 = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    let off5 = pdf.len();
    pdf.extend_from_slice(
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    let off6 = pdf.len();
    pdf.extend_from_slice(
        b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>\nendobj\n",
    );

    let xref_pos = pdf.len();
    let offsets = [0usize, off1, off2, off3, off4, off5, off6];
    pdf.extend_from_slice(format!("xref\n0 {}\n", offsets.len()).as_bytes());
    pdf.extend_from_slice(format!("{:010} 65535 f\r\n", 0).as_bytes());
    for &off in &offsets[1..] {
        pdf.extend_from_slice(format!("{:010} 00000 n\r\n", off).as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            offsets.len(),
            xref_pos
        )
        .as_bytes(),
    );
    pdf
}
