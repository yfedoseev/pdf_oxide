//! Each output surface splits two runs of different sizes on one line by its
//! own measure of the gap, and every surface of one family agrees.
//!
//! Two runs set on one baseline with no space character between them are
//! one word or two depending on the gap the page leaves (ISO 32000-1
//! §9.4.4 positions each run; nothing in the content says "space"). Plain
//! text measures that gap against the smaller run's em; the converters
//! (Markdown, HTML, the plain-text converter) and the word list against the
//! larger run's, which keeps small capitals and mixed-size mathematics
//! together where they render one word.
//!
//! The page: twenty-four lines, each two lowercase words set as separate
//! runs with no space between them, an 8 pt word followed by a 10 pt one,
//! the gap after the first word growing from 0.02 em to 0.48 em of the
//! 10 pt type in steps of 0.02 em (every glyph 500 units wide, so a word's
//! advance is known exactly).
//! Expected: plain text splits a pair once the gap passes 0.15 of 8 pt
//! (1.2 pt), every other surface once it passes 0.15 of 10 pt (1.5 pt); the
//! other surfaces agree with each other on every pair; no surface joins a
//! wider gap where it split a narrower one.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const WORDS: [&str; 24] = [
    "amber", "basalt", "cobalt", "dune", "ember", "fjord", "gale", "harbor", "inlet", "jasper",
    "kelp", "lagoon", "marsh", "nook", "orchid", "pebble", "quartz", "reef", "shoal", "tundra",
    "vale", "wren", "yarrow", "zinnia",
];
const LEAD: f32 = 8.0;
const SIZE: f32 = 10.0;

/// Line `k`: its two words and the gap between them, in em of `SIZE`.
fn pair(k: usize) -> (&'static str, &'static str, f32) {
    (WORDS[k], WORDS[(k + 7) % WORDS.len()], 0.02 * (k + 1) as f32)
}

fn page() -> Vec<u8> {
    let mut content = String::new();
    for k in 0..WORDS.len() {
        let (a, b, gap) = pair(k);
        let y = 740.0 - 28.0 * k as f32;
        let x2 = 72.0 + a.len() as f32 * 0.5 * LEAD + gap * SIZE;
        content.push_str(&format!("BT /F1 {LEAD} Tf 72 {y} Td ({a}) Tj ET\n"));
        content.push_str(&format!("BT /F1 {SIZE} Tf {x2} {y} Td ({b}) Tj ET\n"));
    }
    let widths = vec!["500"; 95].join(" ");
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 6];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content.as_bytes());
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
        ),
    );
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

/// `Some(true)` where the pair is split by a space, `Some(false)` where it
/// is joined, `None` where neither form is in `out`.
fn split(out: &str, a: &str, b: &str) -> Option<bool> {
    if out.contains(&format!("{a} {b}")) {
        Some(true)
    } else if out.contains(&format!("{a}{b}")) {
        Some(false)
    } else {
        None
    }
}

#[test]
fn test_each_surface_puts_a_space_by_its_own_measure_of_the_gap() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let text = doc.extract_text(0).expect("text");
    let lines: String = doc
        .extract_text_lines(0)
        .expect("lines")
        .iter()
        .map(|l| l.text.clone())
        .collect::<Vec<_>>()
        .join("\n");
    let words = doc.extract_words(0).expect("words");
    let md = doc.to_markdown(0, &options).expect("markdown");
    let html = doc.to_html(0, &options).expect("html");
    let plain = doc.to_plain_text(0, &options).expect("plain");

    // The bars in points: 0.15 of the smaller and of the larger size.
    let (seam_bar, larger_bar) = (0.15 * LEAD, 0.15 * SIZE);
    let mut decisions = Vec::new();
    for k in 0..WORDS.len() {
        let (a, b, gap) = pair(k);
        let gap_pt = gap * SIZE;
        let word_split = if words.iter().any(|w| w.text == format!("{a}{b}")) {
            Some(false)
        } else if words.iter().any(|w| w.text == a) && words.iter().any(|w| w.text == b) {
            Some(true)
        } else {
            None
        };
        let family = [
            ("text lines", split(&lines, a, b)),
            ("words", word_split),
            ("markdown", split(&md, a, b)),
            ("html", split(&html, a, b)),
            ("plain", split(&plain, a, b)),
        ];
        let text_split = split(&text, a, b);
        assert!(text_split.is_some(), "text: `{a}`/`{b}` at {gap} em is in neither form");
        for (surface, d) in family {
            assert!(d.is_some(), "{surface}: `{a}`/`{b}` at {gap} em is in neither form");
            assert_eq!(
                d, family[2].1,
                "{surface} and markdown disagree on `{a}`/`{b}` at {gap} em: {family:?}"
            );
        }
        // Too close to a bar to call: skip.
        if (gap_pt - seam_bar).abs() > 0.1 {
            assert_eq!(text_split, Some(gap_pt > seam_bar), "text at {gap} em ({gap_pt} pt)");
        }
        if (gap_pt - larger_bar).abs() > 0.1 {
            assert_eq!(
                family[2].1,
                Some(gap_pt > larger_bar),
                "markdown at {gap} em ({gap_pt} pt)"
            );
        }
        decisions.push((gap, text_split.unwrap(), family[2].1.unwrap()));
    }
    for w in decisions.windows(2) {
        assert!(
            !(w[0].1 && !w[1].1),
            "text joins a wider gap after a narrower split: {decisions:?}"
        );
        assert!(
            !(w[0].2 && !w[1].2),
            "markdown joins a wider gap after a narrower split: {decisions:?}"
        );
    }
}
