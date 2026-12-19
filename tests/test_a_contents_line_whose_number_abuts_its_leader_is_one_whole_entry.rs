//! A contents entry whose page number is set directly against its leader dots
//! (`Chapter One ....1`, no space) is a whole entry: the next line opens another.
//!
//! The leader check only knew a number set off by a space, so such a page ran
//! into one paragraph in HTML while Markdown cut it into lines.

use pdf_oxide::PdfDocument;

const ENTRIES: [&str; 3] = [
    "Chapter One ..............................................................3",
    "Chapter Two ..............................................................9",
    "Chapter Three ...........................................................14",
];

fn page() -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf\n");
    for (k, line) in ENTRIES.iter().enumerate() {
        content.push_str(&format!("1 0 0 1 72 {} Tm ({line}) Tj\n", 700 - 16 * k));
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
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

#[test]
fn test_a_contents_line_whose_number_abuts_its_leader_is_one_whole_entry() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = Default::default();
    let html = doc.to_html(0, &opts).unwrap();
    let md = doc.to_markdown(0, &opts).unwrap();
    for (title, number) in [
        ("Chapter One", "3"),
        ("Chapter Two", "9"),
        ("Chapter Three", "14"),
    ] {
        let paragraph = html
            .lines()
            .find(|l| l.contains(title))
            .unwrap_or_else(|| panic!("{title} is missing: {html}"));
        assert!(
            paragraph.matches("Chapter").count() == 1 && paragraph.contains(number),
            "{title} and its number {number} form one paragraph of their own: {html}"
        );
        let line = md.lines().find(|l| l.contains(title)).unwrap();
        assert!(line.matches("Chapter").count() == 1, "{md}");
    }
}
