//! A link region that merely grazes a neighbouring run anchors none of it.
//!
//! A `/Link`'s `/Rect` is the area of the page whose text it links
//! (§12.5.6.5). Runs were attached to a link when their box overlapped the
//! region by any amount, so a rect drawn a point or two taller than its
//! own line — the ordinary case, since a rect is the glyph box plus a
//! margin — reached into the line below and linked it: on a meeting
//! summary every `slides` link handed its URI to the whole of the next
//! bullet's title, and once runs were cut at the glyphs a region covers
//!to a slice of a word in it (`Researcher Att[itudes](…)`). A run
//! is linked by a region that holds the centre of its glyphs, so a region
//! that only grazes the run's edge — from the line above, or from the word
//! before on the same line — leaves it alone.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const URI: &str = "https://example.org/slides";

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// Helvetica advances (AFM, 1000/em) for the lines' characters.
fn advance(s: &str, size: f32) -> f32 {
    s.chars()
        .map(|c| match c {
            'i' | 'j' | 'l' | '.' | ',' => 222.0,
            ' ' | 't' | 'f' | 'I' => 278.0,
            'r' | '(' | ')' => 333.0,
            'c' | 's' | 'z' | 'y' | 'k' | 'v' | 'x' => 500.0,
            'T' | 'L' | 'Z' => 611.0,
            'P' | 'A' | 'S' => 667.0,
            'C' | 'D' | 'G' | 'O' | 'Q' | 'N' | 'R' => 722.0,
            'm' | 'w' | 'M' | 'W' => 833.0,
            _ => 556.0,
        })
        .map(|w| w / 1000.0 * size)
        .sum()
}

const SIZE: f32 = 11.0;
const X0: f32 = 60.0;
const Y1: f32 = 700.0;
/// The lines sit on 1.2 em leading, so a rect a point taller than its own
/// glyph box reaches the box of the line beneath.
const Y2: f32 = Y1 - 13.2;
const LINE1: &str = "Presenter (Institute) slides on peer review";
const LINKED: &str = "slides";
const LINE2: &str = "Researcher Attitudes and Next Steps";

/// `rect_bottom` is where the link's box ends below line 1's baseline; the
/// box always starts at the linked word and ends `overrun` points past it.
fn page(rect_bottom: f32, overrun: f32) -> Vec<u8> {
    let before = &LINE1[..LINE1.find(LINKED).unwrap()];
    let lx0 = X0 + advance(before, SIZE);
    let lx1 = lx0 + advance(LINKED, SIZE) + overrun;
    let content = format!(
        "BT /F1 {SIZE} Tf 1 0 0 1 {X0} {Y1} Tm ({LINE1}) Tj \
         1 0 0 1 {X0} {Y2} Tm ({LINE2}) Tj ET\n"
    );
    let objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /Annots [6 0 R] >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        format!(
            "<< /Type /Annot /Subtype /Link /Rect [{lx0:.2} {rect_bottom:.2} {lx1:.2} {:.2}] \
             /A << /S /URI /URI ({URI}) >> /Border [0 0 0] >>",
            Y1 + 9.0
        )
        .into_bytes(),
    ];
    build(&objs)
}

fn markdown(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    md.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_rect_reaching_into_the_line_below_links_nothing_there() {
    // The rect ends 4 pt below line 1's baseline: inside line 2's glyph box
    // (its ascender top is 2.4 pt higher), well above its glyph centres.
    let md = markdown(page(Y1 - 4.0, 0.0));
    assert!(
        md.contains(&format!("[{LINKED}]({URI}) on peer review")),
        "the link labels its own word; got:\n{md}"
    );
    assert!(
        md.contains(LINE2) && !md.contains(&format!("{LINE2}]")) && md.matches(URI).count() == 1,
        "the line below keeps its words unlinked; got:\n{md}"
    );
}

#[test]
fn test_a_rect_grazing_the_next_word_on_the_line_links_none_of_it() {
    // The rect runs 1 pt past `slides`: into the space and the edge of `on`,
    // short of any glyph's centre.
    let md = markdown(page(Y1 - 2.0, 1.0 + advance(" ", SIZE)));
    assert!(
        md.contains(&format!("[{LINKED}]({URI}) on peer review")),
        "the link labels its own word, not the edge of the next; got:\n{md}"
    );
}
