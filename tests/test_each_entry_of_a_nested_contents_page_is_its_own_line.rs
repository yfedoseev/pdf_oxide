//! A contents page of three levels of numbered entries, each indented by its
//! level, its title run on into a dot leader and its page number set apart at
//! the right margin, reads one entry to a line in Markdown and HTML: the
//! section number, the title and the page number together, and no line
//! holding a second entry.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// A run of text: font (`F1` regular, `F2` bold), size, x, y, text.
type Run = (&'static str, f32, f32, f32, String);

fn pdf(runs: &[Run], ops: &str) -> Vec<u8> {
    let mut c = ops.to_string();
    for (font, size, x, y, text) in runs {
        c.push_str(&format!("BT /{font} {size} Tf {x} {y} Td ({text}) Tj ET\n"));
    }
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn surfaces(bytes: Vec<u8>) -> (String, String, String) {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let opts = ConversionOptions::default();
    (
        doc.extract_text(0).expect("text"),
        doc.to_markdown(0, &opts).expect("markdown"),
        doc.to_html(0, &opts).expect("html"),
    )
}

const ENTRIES: [(usize, &str, &str, &str); 13] = [
    (0, "1", "Introduction", "12"),
    (1, "1.1", "Conformance", "12"),
    (1, "1.2", "Station Dependencies", "12"),
    (0, "2", "Station Declaration", "14"),
    (0, "3", "Station Data", "15"),
    (1, "3.1", "Data Type", "15"),
    (2, "3.1.1", "Marks Field", "15"),
    (2, "3.1.2", "Unit Type Field", "15"),
    (1, "3.2", "Byte Ordering", "16"),
    (0, "4", "Station Records", "17"),
    (1, "4.1", "Record Definition", "18"),
    (2, "4.1.1", "Recording Behaviour", "19"),
    (2, "4.1.2", "Options Field", "20"),
];

fn page() -> Vec<u8> {
    let mut runs: Vec<Run> = vec![("F2", 14.0, 54.0, 740.0, "Contents".into())];
    for (k, (level, number, title, page)) in ENTRIES.iter().enumerate() {
        let y = 712.0 - 14.0 * k as f32;
        let x = 54.0 + 12.0 * *level as f32;
        let font = if *level == 0 { "F2" } else { "F1" };
        runs.push((font, 10.0, x, y, (*number).into()));
        let title_x = x + 18.0 + 10.0 * *level as f32;
        let dots = ((520.0 - title_x - 5.6 * title.len() as f32) / 2.78).max(10.0) as usize;
        runs.push((font, 10.0, title_x, y, format!("{title} {}", ".".repeat(dots))));
        runs.push((font, 10.0, 540.0, y, (*page).into()));
    }
    pdf(&runs, "")
}

#[test]
fn test_each_nested_contents_entry_is_its_own_markdown_line() {
    let (_, md, _) = surfaces(page());
    for (_, number, title, page) in ENTRIES {
        let lines: Vec<&str> = md.lines().filter(|l| l.contains(title)).collect();
        assert_eq!(lines.len(), 1, "{title} is on one line: {md}");
        let line = lines[0].replace("**", "");
        assert!(
            line.contains(&format!("{number} {title}")),
            "{title} keeps its number {number}: {md}"
        );
        assert!(line.trim_end().ends_with(page), "{title} ends with its page {page}: {md}");
        let others = ENTRIES
            .iter()
            .filter(|(_, _, t, _)| *t != title && line.contains(*t))
            .count();
        assert_eq!(others, 0, "no other entry on {title}'s line: {md}");
    }
}

#[test]
fn test_each_nested_contents_entry_is_its_own_html_paragraph() {
    let (_, _, html) = surfaces(page());
    for (_, _, title, page) in ENTRIES {
        let lines: Vec<&str> = html.lines().filter(|l| l.contains(title)).collect();
        assert_eq!(lines.len(), 1, "{title} is in one paragraph: {html}");
        let others = ENTRIES
            .iter()
            .filter(|(_, _, t, _)| *t != title && lines[0].contains(*t))
            .count();
        assert_eq!(others, 0, "no other entry with {title}: {html}");
        assert!(
            lines[0]
                .replace("</strong>", "")
                .replace("</p>", "")
                .trim_end()
                .ends_with(page),
            "{title}'s page {page}: {html}"
        );
    }
}
