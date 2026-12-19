//! A journal article's title set large and bold over four lines (some two
//! hundred characters in all) above body text at the body's size. Joined
//! into one heading, it is held to a large heading's length, not a body
//! line's: Markdown and HTML write it as a heading, whole. A sentence set
//! large over two lines, and contents entries set large one under another
//! with their page numbers, are no title however they wrap. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const TITLE: [&str; 4] = [
    "Four Seasons of Lock Keeping versus River Traffic as",
    "Adjuvant Practice for Harbour Gates and Weirs on the Old",
    "Mill Canal, Northern Stretch of the Quiet River Valley:",
    "A Field Comparison of Keepers Working Between Two Towns",
];

fn page() -> Vec<u8> {
    let mut content = String::new();
    for (i, line) in TITLE.iter().enumerate() {
        let y = 713.0 - 18.83 * i as f32;
        content.push_str(&format!("BT /F2 17.93 Tf 36 {y:.2} Td ({line}) Tj ET\n"));
    }
    for i in 0..14 {
        let y = 600 - 12 * i;
        content.push_str(&format!(
            "BT /F1 10 Tf 36 {y} Td (the quiet river bends past the old mill where the light falls on the stones and the keeper) Tj ET\n"
        ));
    }
    pdf(&content)
}

fn pdf(content: &str) -> Vec<u8> {
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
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

fn not_titles() -> Vec<u8> {
    let lines = [
        (36.0, 713.0, "This gate reports the tide levels and other readings from a weir"),
        (36.0, 694.2, "sensor intended for the keepers of the upper locks on the river."),
        (36.0, 640.0, "10.1 Gates and Weirs 383"),
        (36.0, 621.2, "10.2 Walks along the Locks 384"),
        (36.0, 602.4, "10.3 Tide Tables 395"),
    ];
    let mut content = String::new();
    for (x, y, line) in lines {
        content.push_str(&format!("BT /F2 17.93 Tf {x} {y} Td ({line}) Tj ET\n"));
    }
    for i in 0..14 {
        let y = 560 - 12 * i;
        content.push_str(&format!(
            "BT /F1 10 Tf 36 {y} Td (the quiet river bends past the old mill where the light falls on the stones and the keeper) Tj ET\n"
        ));
    }
    pdf(&content)
}

#[test]
fn test_a_sentence_set_large_over_two_lines_is_no_wrapped_title() {
    let doc = PdfDocument::from_bytes(not_titles()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("md");
    assert!(
        !md.lines().any(|l| l.starts_with('#')
            && l.contains("This gate")
            && l.contains("sensor intended")),
        "the sentence's two lines are not joined into a title: {md}"
    );
    let html = doc.to_html(0, &opts).expect("html");
    for (i, _) in html.match_indices("<h") {
        let end = html[i..].find("</h").map_or(html.len(), |e| i + e);
        let heading = &html[i..end];
        assert!(
            !(heading.contains("This gate") && heading.contains("sensor intended")),
            "the sentence's two lines are not joined into an html title: {html}"
        );
    }
}

#[test]
fn test_a_display_title_wrapped_over_four_lines_stays_a_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    let md = doc.to_markdown(0, &opts).expect("md");
    let heading = md
        .lines()
        .find(|l| l.contains("Four Seasons"))
        .unwrap_or("");
    assert!(heading.starts_with('#'), "the title is a heading: {heading:?}\n{md}");
    assert!(heading.contains("Two Towns"), "and whole: {heading:?}");
    let html = doc.to_html(0, &opts).expect("html");
    let at = html.find("Four Seasons").expect("title in html");
    let opened = html[..at].rfind('<').map(|i| &html[i..at]).unwrap_or("");
    assert!(opened.starts_with("<h"), "the title is an html heading: {opened:?}\n{html}");
}
