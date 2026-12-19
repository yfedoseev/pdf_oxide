//! A cover's display title set large over four centred lines, the structure
//! tree tagging each line as a paragraph of its own (a style mapped to `P`),
//! then a section title and body text. The layout reads the four lines as
//! one heading, as their size, leading and alignment say; Markdown and HTML
//! write one heading for the title and keep the section title apart. A
//! letterhead's names set a size over the body in centred lines, each
//! tagged a paragraph, stay separate lines. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// (MCID, size, x, baseline, text): the title's four centred lines, a
/// section title, body lines.
const LINES: [(usize, f32, f32, f32, &str); 8] = [
    (0, 44.22, 251.0, 704.83, "RIVER"),
    (1, 44.22, 173.0, 651.65, "GATES AND"),
    (2, 44.22, 203.0, 598.44, "OLD MILL"),
    (3, 44.22, 197.0, 545.24, "LOCKS"),
    (4, 16.0, 72.0, 470.0, "Keepers of the Upper Weir"),
    (
        5,
        10.0,
        72.0,
        440.0,
        "the quiet river bends past the old mill where the light falls on",
    ),
    (
        6,
        10.0,
        72.0,
        428.0,
        "the stones and the keeper walks along the lock at dusk and dawn",
    ),
    (
        7,
        10.0,
        72.0,
        416.0,
        "while the boats wait at the lower gate for the water to rise",
    ),
];

fn page() -> Vec<u8> {
    build(&LINES)
}

fn build(lines: &[(usize, f32, f32, f32, &str)]) -> Vec<u8> {
    let mut content = String::new();
    for &(mcid, size, x, y, text) in lines {
        let font = if size > 12.0 { "F2" } else { "F1" };
        content.push_str(&format!(
            "/P <</MCID {mcid}>> BDC BT /{font} {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET EMC\n"
        ));
    }
    let kids: Vec<String> = (0..lines.len())
        .map(|i| format!("{} 0 R", 10 + i))
        .collect();
    let mut objs = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 8 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /StructParents 0 \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!("<< /Nums [0 [{}]] >>", kids.join(" ")),
        "<< /Type /StructTreeRoot /K 9 0 R /ParentTree 7 0 R /RoleMap << /Cover_Title /P >> >>"
            .to_string(),
        format!("<< /Type /StructElem /S /Document /P 8 0 R /K [{}] >>", kids.join(" ")),
    ];
    for (i, (mcid, size, ..)) in lines.iter().enumerate() {
        let role = if *size > 40.0 { "/Cover_Title" } else { "/P" };
        let _ = i;
        objs.push(format!("<< /Type /StructElem /S {role} /P 9 0 R /Pg 3 0 R /K {mcid} >>"));
    }
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

#[test]
fn test_a_display_title_tagged_a_paragraph_a_line_stays_one_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("md");
    let title: Vec<&str> = md
        .lines()
        .filter(|l| l.contains("RIVER") || l.contains("LOCKS"))
        .collect();
    assert!(
        title.len() == 1 && title[0].starts_with('#') && title[0].contains("GATES AND"),
        "the title is one heading: {title:?}\n{md}"
    );
    let html = doc.to_html(0, &opts).expect("html");
    let headings: Vec<&str> = html.match_indices("<h").map(|(i, _)| &html[i..]).collect();
    let title_heading = headings
        .iter()
        .find(|h| h.contains("RIVER"))
        .copied()
        .unwrap_or("");
    let end = title_heading.find("</h").unwrap_or(title_heading.len());
    assert!(
        title_heading[..end].contains("LOCKS") && !title_heading[..end].contains("Keepers"),
        "the title is one html heading, the section title apart: {html}"
    );
}

/// A letterhead: three names centred one under another, a size over the
/// body, each tagged a paragraph, then body text.
const LETTERHEAD: [(usize, f32, f32, f32, &str); 6] = [
    (0, 12.0, 220.0, 720.0, "Office of the River Board"),
    (1, 12.0, 200.0, 705.0, "Department of Locks and Weirs"),
    (2, 12.0, 240.0, 690.0, "Keepers' Division"),
    (
        3,
        10.0,
        72.0,
        650.0,
        "the quiet river bends past the old mill where the light falls on",
    ),
    (
        4,
        10.0,
        72.0,
        638.0,
        "the stones and the keeper walks along the lock at dusk and dawn",
    ),
    (
        5,
        10.0,
        72.0,
        626.0,
        "while the boats wait at the lower gate for the water to rise",
    ),
];

#[test]
fn test_a_letterheads_names_tagged_a_paragraph_a_line_stay_separate() {
    let doc = PdfDocument::from_bytes(build(&LETTERHEAD)).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("md");
    assert!(
        !md.lines()
            .any(|l| l.contains("River Board") && l.contains("Locks and Weirs")),
        "the letterhead's names stay separate lines: {md}"
    );
    let html = doc.to_html(0, &opts).expect("html");
    for (i, _) in html.match_indices("<h") {
        let end = html[i..].find("</h").map_or(html.len(), |e| i + e);
        assert!(
            !(html[i..end].contains("River Board") && html[i..end].contains("Locks and Weirs")),
            "the letterhead's names stay separate html elements: {html}"
        );
    }
}
