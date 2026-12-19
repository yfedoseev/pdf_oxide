//! A contents page whose leaders are drawn one dot to a run (each dot its
//! own text object, ten points apart) and whose page numbers stand at the
//! right edge in a larger size. Each numbered entry points at its section;
//! it is not the section's title, so Markdown and HTML write it as a line of
//! the contents, never as a heading. A numbered title with nothing after it
//! on its line, on the body page, stays a heading. On a second contents
//! page each entry's title ends in a symbol and its lowered script, each its
//! own run set against the title, before leaders drawn as one run: the
//! entries there are no headings either. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const ENTRIES: [(&str, &str); 6] = [
    ("2.1 Harbour gates", "12"),
    ("2.2 Mooring lines", "15"),
    ("3.1 Tide tables", "20"),
    ("3.2 Lock keepers", "26"),
    ("4.1 Signal lamps", "31"),
    ("4.2 Night passage", "38"),
];

fn pdf(contents: &[String]) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let n = contents.len();
    let mut off = vec![0usize; 3 + 2 * n + 1];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")),
    );
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for (i, content) in contents.iter().enumerate() {
        let page = 4 + 2 * i;
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R /F2 << /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >> /F3 << /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >> >> >> /Contents {} 0 R >>",
                page + 1
            ),
        );
        off[page + 1] = buf.len();
        buf.extend_from_slice(
            format!("{} 0 obj\n<< /Length {} >>\nstream\n", page + 1, content.len()).as_bytes(),
        );
        buf.extend_from_slice(content.as_bytes());
        buf.extend_from_slice(b"\nendstream\nendobj\n");
    }
    let xref = buf.len();
    let size = 3 + 2 * n + 1;
    buf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

fn contents_page() -> String {
    let mut c = String::from("BT /F1 24 Tf 1 0 0 1 85 720 Tm (Contents) Tj ET\n");
    let mut y = 680.0f32;
    for (title, page) in ENTRIES {
        // The title in a fixed-width face, so its end is known: the leaders
        // start right after it, each line's dots at their own offsets.
        c.push_str(&format!("BT /F3 10.5 Tf 1 0 0 1 110 {y:.2} Tm ({title}) Tj ET\n"));
        let mut x = 110.0 + 0.6 * 10.5 * title.len() as f32;
        while x < 515.0 {
            c.push_str(&format!("BT /F1 10.5 Tf 1 0 0 1 {x:.2} {y:.2} Tm (.) Tj ET\n"));
            x += 10.0;
        }
        c.push_str(&format!("BT /F1 14 Tf 1 0 0 1 525 {y:.2} Tm ({page}) Tj ET\n"));
        y -= 17.0;
    }
    c
}

fn body_page() -> String {
    let mut c = String::from("BT /F1 10.5 Tf 1 0 0 1 85 720 Tm (2.1 Harbour gates) Tj ET\n");
    let mut y = 700.0f32;
    for _ in 0..8 {
        c.push_str(&format!(
            "BT /F1 10.5 Tf 1 0 0 1 85 {y:.2} Tm (the quiet river bends past the old mill where light falls on the stones and) Tj ET\n"
        ));
        y -= 13.0;
    }
    c
}

const SYMBOL_ENTRIES: [(&str, &str); 4] = [
    ("5.1 Sieves over", "44"),
    ("5.2 Lattices over", "51"),
    ("5.3 Curves over", "58"),
    ("5.4 Towers over", "63"),
];

fn symbol_contents_page() -> String {
    let mut c = String::from("BT /F1 24 Tf 1 0 0 1 85 720 Tm (Contents) Tj ET\n");
    let mut y = 680.0f32;
    for (title, page) in SYMBOL_ENTRIES {
        // The title, then the symbol in the italic face and its script
        // lowered by a text rise, each continuing from where the last ended.
        c.push_str(&format!(
            "BT /F1 10.9 Tf 1 0 0 1 88 {y:.2} Tm ({title}) Tj /F2 10.9 Tf (F) Tj /F2 8 Tf -1.6 Ts (p) Tj 0 Ts ET\n"
        ));
        c.push_str(&format!(
            "BT /F1 10.9 Tf 1 0 0 1 300 {y:.2} Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . {page}) Tj ET\n"
        ));
        y -= 17.5;
    }
    c
}

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(pdf(&[contents_page(), body_page(), symbol_contents_page()]))
        .expect("open")
}

#[test]
fn test_contents_entries_ending_in_a_symbol_run_are_no_headings() {
    let d = doc();
    let md = d.to_markdown(2, &ConversionOptions::default()).unwrap();
    let html = d.to_html(2, &ConversionOptions::default()).unwrap();
    for (title, _) in SYMBOL_ENTRIES {
        let line = md.lines().find(|l| l.contains(title)).unwrap_or("");
        assert!(
            !line.trim_start().starts_with('#'),
            "a contents entry is no heading: {line:?}\n{md}"
        );
        let at = html
            .find(title)
            .unwrap_or_else(|| panic!("{title} read: {html}"));
        let before = &html[..at];
        let last_h = (1..=6)
            .filter_map(|n| before.rfind(&format!("<h{n}")))
            .max();
        let last_other = ["</h", "<p", "<li", "<td"]
            .iter()
            .filter_map(|t| before.rfind(t))
            .max();
        assert!(
            last_h.is_none() || last_other > last_h,
            "a contents entry is no heading: {html}"
        );
    }
}

#[test]
fn test_contents_entries_with_one_leader_dot_per_run_are_no_markdown_headings() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    for (title, _) in ENTRIES {
        let line = md.lines().find(|l| l.contains(title)).unwrap_or("");
        assert!(
            !line.trim_start().starts_with('#'),
            "a contents entry is no heading: {line:?}\n{md}"
        );
    }
}

#[test]
fn test_contents_entries_with_one_leader_dot_per_run_each_open_a_markdown_line() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    for line in md.lines() {
        let entries = ENTRIES.iter().filter(|(t, _)| line.contains(t)).count();
        assert!(entries <= 1, "each contents entry opens its own line: {line:?}\n{md}");
    }
}

#[test]
fn test_contents_entries_with_one_leader_dot_per_run_are_no_html_headings() {
    let html = doc().to_html(0, &ConversionOptions::default()).unwrap();
    for (title, _) in ENTRIES {
        let at = html
            .find(title)
            .unwrap_or_else(|| panic!("{title} read: {html}"));
        let before = &html[..at];
        // The nearest heading tag opened before the entry, and the nearest
        // heading close or paragraph or item opened before it.
        let last_h = (1..=6)
            .filter_map(|n| before.rfind(&format!("<h{n}")))
            .max();
        let last_other = ["</h", "<p", "<li", "<td"]
            .iter()
            .filter_map(|t| before.rfind(t))
            .max();
        assert!(
            last_h.is_none() || last_other > last_h,
            "a contents entry is no heading: {html}"
        );
    }
}

#[test]
fn test_a_numbered_title_alone_on_its_line_stays_a_heading() {
    let md = doc().to_markdown(1, &ConversionOptions::default()).unwrap();
    let line = md
        .lines()
        .find(|l| l.contains("Harbour gates"))
        .unwrap_or("");
    assert!(
        line.trim_start().starts_with('#'),
        "the section's own title is a heading: {line:?}\n{md}"
    );
}
