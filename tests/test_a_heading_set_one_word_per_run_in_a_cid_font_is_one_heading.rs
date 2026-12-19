//! A section heading set one run per word from a CID font is one heading
//! element on `.html`.
//!
//! A typesetter driving a Type 0 font writes a heading as one `TJ` array
//! whose word spaces are kerns of a fifth of an em with no space glyph. The
//! extractor records each skipped offset as a run holding one space, drawn
//! a quarter em wide — wider than the kern, so the next word starts 0.6 pt
//! inside it — and stamped roman whatever the font's weight. Neither run
//! then merges with its neighbours: the word and the space disagree on
//! weight, and the space and the next word overlap by more than the half
//! point a collision of ink is allowed. The emitter graded each word on
//! its own and every word became a heading of its own —
//! `<h3>Gardens</h3> <h3>in</h3> <h3>the</h3> <h3>neighbourhood:</h3>`,
//! and on a real paper dozens of such elements on one page.
//!
//! The space carries the weight of the font it was skipped in, and behind
//! a trailing space a run may be overlapped by up to a quarter em, the
//! space having no ink to collide with.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Letters as CIDs: `a`..`z` are 1..26, `A`..`Z` are 27..52, `:` is 53.
fn cid(c: char) -> u16 {
    match c {
        'a'..='z' => 1 + (c as u16 - 'a' as u16),
        'A'..='Z' => 27 + (c as u16 - 'A' as u16),
        ':' => 53,
        _ => panic!("no CID for {c:?}"),
    }
}

/// Glyph widths at 1000/em: lowercase 556, uppercase 667, colon 278.
fn width_of(c: char) -> u32 {
    match c {
        'a'..='z' => 556,
        'A'..='Z' => 667,
        _ => 278,
    }
}

fn hex(word: &str) -> String {
    word.chars().map(|c| format!("{:04X}", cid(c))).collect()
}

const HEADING: [&str; 4] = ["Gardens", "in", "the", "neighbourhood:"];

fn page() -> Vec<u8> {
    let mut c = String::new();
    // The heading: one TJ array in the CID font, the word spaces as kerns of
    // 0.2 em — narrower than the quarter-em space the extractor draws for
    // a skipped offset — and no space glyph.
    c.push_str(&format!(
        "BT /F3 12.2 Tf 1 0 0 1 60 676 Tm [{}] TJ ET\n",
        HEADING
            .iter()
            .map(|w| format!("<{}>", hex(w)))
            .collect::<Vec<_>>()
            .join("-200")
    ));
    // Two columns of body beneath it, enough lines to read as multi-column;
    // the heading sits inside the first.
    for i in 0..14 {
        let y = 660.0 - i as f32 * 12.0;
        c.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 60 {y:.1} Tm (the body of the paper continues here) Tj ET\n"
        ));
        c.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 330 {y:.1} Tm (and the second column runs alongside) Tj ET\n"
        ));
    }
    build_page(&c)
}

fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n53 beginbfchar\n",
    );
    let mut widths = String::new();
    for c in ('a'..='z').chain('A'..='Z').chain([':']) {
        cmap.push_str(&format!("<{:04X}> <{:04X}>\n", cid(c), c as u32));
        widths.push_str(&format!("{} ", width_of(c)));
    }
    cmap.push_str("endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R /F3 6 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /HeadingSans-Bold /Encoding /Identity-H \
           /DescendantFonts [7 0 R] /ToUnicode 8 0 R >>"
            .to_vec(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /HeadingSans-Bold \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 9 0 R /DW 556 /W [1 [{widths}]] >>"
        )
        .into_bytes(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()).into_bytes(),
        b"<< /Type /FontDescriptor /FontName /HeadingSans-Bold /Flags 262176 /FontBBox [0 -200 1000 900] \
           /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 140 /FontWeight 700 >>"
            .to_vec(),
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

fn heading_count(html: &str) -> usize {
    (1..=6)
        .map(|n| html.matches(&format!("<h{n}")).count())
        .sum()
}

#[test]
fn test_the_heading_is_one_element_carrying_every_word() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(
        html.contains(&HEADING.join(" ")),
        "the heading's words must read as one phrase, got:\n{html}"
    );
    assert_eq!(
        heading_count(&html),
        1,
        "one heading is one element, got {} in:\n{html}",
        heading_count(&html)
    );
}
