//! A contents page whose part entries are set large and bold (the part's
//! number, its title, its page number at the right edge on the same
//! baseline) among chapter entries with leaders. A part's entry points at the
//! part; it is not the part's title, so Markdown and HTML write it as a line
//! of the contents, never as a heading. The same title set large alone at the
//! head of a page, with no page number on its line, stays a heading.
//! Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

type Chapter = (&'static str, &'static str, &'static str);

const PARTS: [(&str, &str, &str, [Chapter; 2]); 2] = [
    (
        "II",
        "Tide Gate Methods",
        "195",
        [
            ("9", "Mooring by approximation", "197"),
            ("10", "Signal lamps at night", "243"),
        ],
    ),
    (
        "III",
        "Looking at Weirs",
        "361",
        [
            ("11", "Sluice doors and basins", "363"),
            ("12", "Crests of the old mill", "391"),
        ],
    ),
];

fn run(c: &mut String, font: &str, size: f32, x: f32, y: f32, text: &str) {
    c.push_str(&format!("BT /{font} {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n"));
}

fn contents_page() -> String {
    let mut c = String::new();
    run(&mut c, "F1", 10.0, 61.2, 740.0, "Contents");
    let mut y = 700.0f32;
    for (number, title, page, chapters) in PARTS {
        run(&mut c, "F2", 11.96, 61.2, y, number);
        run(&mut c, "F2", 11.96, 85.04, y, title);
        run(&mut c, "F2", 11.96, 422.96, y, page);
        y -= 23.7;
        for (n, t, p) in chapters {
            run(&mut c, "F1", 9.96, 61.2, y, n);
            run(&mut c, "F1", 9.96, 76.14, y, t);
            run(
                &mut c,
                "F1",
                9.96,
                250.0,
                y,
                ". . . . . . . . . . . . . . . . . . . . . . . . . . . . . .",
            );
            run(&mut c, "F1", 9.96, 428.0, y, p);
            y -= 14.0;
        }
        y -= 6.0;
    }
    c
}

fn part_page() -> String {
    let mut c = String::new();
    run(&mut c, "F2", 11.96, 61.2, 720.0, "II");
    run(&mut c, "F2", 11.96, 85.04, 720.0, "Tide Gate Methods");
    let mut y = 690.0f32;
    for _ in 0..8 {
        run(
            &mut c,
            "F1",
            9.96,
            61.2,
            y,
            "the quiet river bends past the old mill where light falls on the stones and",
        );
        y -= 12.0;
    }
    c
}

fn pdf(contents: &[String]) -> Vec<u8> {
    let n = contents.len();
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 5 + 2 * n];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 5 + 2 * i)).collect();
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    for (i, content) in contents.iter().enumerate() {
        let page = 5 + 2 * i;
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {} 0 R >>",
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
    let size = off.len();
    buf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(pdf(&[contents_page(), part_page()])).expect("open")
}

/// Whether the HTML element holding `text` is a heading.
fn in_html_heading(html: &str, text: &str) -> bool {
    let at = html
        .find(text)
        .unwrap_or_else(|| panic!("{text} read: {html}"));
    let before = &html[..at];
    let last_h = (1..=6)
        .filter_map(|n| before.rfind(&format!("<h{n}")))
        .max();
    let last_other = ["</h", "<p", "<li", "<td"]
        .iter()
        .filter_map(|t| before.rfind(t))
        .max();
    last_h.is_some() && last_other < last_h
}

#[test]
fn test_part_entries_set_large_are_no_markdown_headings() {
    let md = doc().to_markdown(0, &ConversionOptions::default()).unwrap();
    for (_, title, _, _) in PARTS {
        let line = md.lines().find(|l| l.contains(title)).unwrap_or("");
        assert!(
            !line.trim_start().starts_with('#'),
            "a part's contents entry is no heading: {line:?}\n{md}"
        );
    }
}

#[test]
fn test_part_entries_set_large_are_no_html_headings() {
    let html = doc().to_html(0, &ConversionOptions::default()).unwrap();
    for (_, title, _, _) in PARTS {
        assert!(!in_html_heading(&html, title), "a part's contents entry is no heading: {html}");
    }
}

#[test]
fn test_a_part_title_alone_at_the_head_of_its_page_stays_a_heading() {
    let d = doc();
    let md = d.to_markdown(1, &ConversionOptions::default()).unwrap();
    let line = md
        .lines()
        .find(|l| l.contains("Tide Gate Methods"))
        .unwrap_or("");
    assert!(
        line.trim_start().starts_with('#'),
        "the part's own title is a heading: {line:?}\n{md}"
    );
    let html = d.to_html(1, &ConversionOptions::default()).unwrap();
    assert!(
        in_html_heading(&html, "Tide Gate Methods"),
        "the part's own title is a heading: {html}"
    );
}

#[test]
fn test_a_part_entry_refused_as_a_heading_opens_its_own_line() {
    let d = doc();
    let md = d.to_markdown(0, &ConversionOptions::default()).unwrap();
    for (_, part, _, _) in PARTS {
        let line = md.lines().find(|l| l.contains(part)).unwrap_or("");
        assert!(
            line.trim_start()
                .trim_start_matches('*')
                .trim_start()
                .starts_with("II")
                || line
                    .trim_start()
                    .trim_start_matches('*')
                    .trim_start()
                    .starts_with("III"),
            "a part's entry opens its own line: {line:?}\n{md}"
        );
    }
}

/// A contents page of leadered entries, one wrapped over two lines (its
/// second line carries the leaders and the page number), and a form whose
/// short bold sidebar lines stand on the baselines of another column's
/// leadered lines: (font, size, x, baseline, text).
const WRAPPED_AND_SIDEBAR: [(&str, f32, f32, f32, &str); 10] = [
    (
        "F1",
        9.0,
        72.0,
        700.0,
        "Figure 1. Yearly Tolls and Changes at the Gates by the Keepers of the",
    ),
    (
        "F1",
        9.0,
        72.0,
        689.0,
        "Upper Locks . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3",
    ),
    (
        "F1",
        9.0,
        72.0,
        678.0,
        "Figure 2. Water Levels at the Weir . . . . . . . . . . . . . . . . . . . . . . . 4",
    ),
    ("F2", 7.0, 36.0, 500.0, "Attach the"),
    ("F2", 7.0, 36.0, 492.0, "lock slip here."),
    ("F2", 7.0, 36.0, 484.0, "Also attach the"),
    (
        "F1",
        8.0,
        140.0,
        500.0,
        "1 Tolls paid at the upper gate . . . . . . . . . . . . . . . 1",
    ),
    (
        "F1",
        8.0,
        140.0,
        492.0,
        "2 Tolls paid at the lower gate . . . . . . . . . . . . . . . 2",
    ),
    (
        "F1",
        8.0,
        140.0,
        484.0,
        "3 Fees for the night passage . . . . . . . . . . . . . . . . 3",
    ),
    (
        "F1",
        8.0,
        140.0,
        476.0,
        "4 Total of the lines above . . . . . . . . . . . . . . . . . 4",
    ),
];

fn wrapped_and_sidebar_doc() -> PdfDocument {
    let mut c = String::new();
    for (f, s, x, y, t) in WRAPPED_AND_SIDEBAR {
        run(&mut c, f, s, x, y, t);
    }
    PdfDocument::from_bytes(pdf(&[c])).expect("open")
}

#[test]
fn test_a_wrapped_entry_and_a_sidebar_beside_leaders_keep_their_lines_together() {
    let d = wrapped_and_sidebar_doc();
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("markdown", d.to_markdown(0, &opts).unwrap()),
        ("html", d.to_html(0, &opts).unwrap()),
    ] {
        let block = |needle: &str| -> String {
            let at = out
                .find(needle)
                .unwrap_or_else(|| panic!("{name}: {needle} read: {out}"));
            let start = out[..at]
                .rfind("\n\n")
                .map_or(0, |i| i + 2)
                .max(out[..at].rfind("<p").unwrap_or(0));
            let end = out[at..]
                .find("\n\n")
                .map_or(out.len(), |i| at + i)
                .min(out[at..].find("</p>").map_or(out.len(), |i| at + i));
            out[start..end].to_string()
        };
        assert!(
            block("Upper Locks").contains("Figure 1."),
            "{name}: a wrapped entry's second line stays with its first: {out}"
        );
    }
}
