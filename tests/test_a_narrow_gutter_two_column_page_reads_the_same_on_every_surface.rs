//! An untagged two-column page with a narrow gutter is read column by column
//! on every output surface.
//!
//! Which runs form columns is decided by more than one detector: one used
//! for plain text, others for the converters' reading order. Where their
//! least gutters differ, a page whose gutter falls between them was read
//! column by column on one surface and row by row on another.
//!
//! Two pages, each two columns with a narrow gutter and a marker word or
//! marker ideograph beginning each line:
//! - ideographic prose, ten lines of twelve 10 pt ideographs per column
//!   (1000-unit widths), the columns 12 pt (1.2 em) apart: past the 0.8 em
//!   at which text set without word spaces is spaced apart, so a gutter by
//!   every rule. The converters' block cut read it as columns, the
//!   plain-text converter's gutter test as rows;
//! - Latin prose, twenty 40-character lines per column (every glyph 500
//!   units wide), 12 pt (1.2 em) apart: wider than three word spaces,
//!   narrower than a 15 pt valley.
//!
//! Expected: on both pages every line of the left column comes before any
//! line of the right column in plain text, Markdown, HTML, the plain-text
//! converter and the span list in column-aware reading order.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::ReadingOrder;
use pdf_oxide::PdfDocument;

const LINES: usize = 20;
const WORDS: [&str; 8] = [
    "amber", "basalt", "cobalt", "dune", "ember", "fjord", "gale", "heron",
];

fn marker(column: usize, k: usize) -> String {
    format!("{}{k:02}", if column == 0 { "Lq" } else { "Rq" })
}

/// A 40-character line beginning with the line's marker.
fn line(column: usize, k: usize) -> String {
    let mut s = marker(column, k);
    let mut i = k + column * 3;
    while s.len() < 40 {
        s.push(' ');
        s.push_str(WORDS[i % WORDS.len()]);
        i += 1;
    }
    s.truncate(40);
    s
}

fn latin_page() -> Vec<u8> {
    let mut content = String::new();
    for column in 0..2 {
        let x = if column == 0 {
            72.0
        } else {
            72.0 + 200.0 + 12.0
        };
        for k in 0..LINES {
            let y = 720.0 - 13.0 * k as f32;
            content.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({}) Tj ET\n", line(column, k)));
        }
    }
    let widths = vec!["500"; 95].join(" ");
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
    );
    build(&content, &font, None)
}

/// A one-page PDF whose content is `content`, `/F1` being `font`, with
/// `to_unicode` written as object 6 where given.
fn build(content: &str, font: &str, to_unicode: Option<&str>) -> Vec<u8> {
    let count = if to_unicode.is_some() { 7 } else { 6 };
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; count];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    let stream = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, data: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(
            format!("{id} 0 obj\n<< /Length {} >>\nstream\n", data.len()).as_bytes(),
        );
        buf.extend_from_slice(data.as_bytes());
        buf.extend_from_slice(b"\nendstream\nendobj\n");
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
    stream(&mut buf, &mut off, 4, content);
    obj(&mut buf, &mut off, 5, font);
    if let Some(cmap) = to_unicode {
        stream(&mut buf, &mut off, 6, cmap);
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {count}\n0000000000 65535 f \n").as_bytes());
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

const IDEO_LINES: usize = 10;

fn ideograph(column: usize, k: usize) -> String {
    char::from_u32(0x4E00 + 3 * (column * IDEO_LINES + k) as u32)
        .unwrap()
        .to_string()
}

fn ideograph_page() -> Vec<u8> {
    let code = |column: usize, k: usize| b'A' + (column * IDEO_LINES + k) as u8;
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n",
    );
    cmap.push_str(&format!("{} beginbfchar\n", 2 * IDEO_LINES + 1));
    for column in 0..2 {
        for k in 0..IDEO_LINES {
            let u = ideograph(column, k).chars().next().unwrap() as u32;
            cmap.push_str(&format!("<{:02X}> <{u:04X}>\n", code(column, k)));
        }
    }
    cmap.push_str(
        "<78> <6C34>\nendbfchar\nendcmap CMapName currentdict /CMap defineresource pop end end",
    );
    let mut content = String::from("BT /F1 10 Tf\n");
    for column in 0..2 {
        let x = if column == 0 {
            72.0
        } else {
            72.0 + 120.0 + 12.0
        };
        for k in 0..IDEO_LINES {
            let y = 700.0 - 14.0 * k as f32;
            let line: String = std::iter::once(code(column, k) as char)
                .chain(std::iter::repeat_n('x', 11))
                .collect();
            content.push_str(&format!("1 0 0 1 {x} {y} Tm ({line}) Tj\n"));
        }
    }
    content.push_str("ET\n");
    let widths = vec!["1000"; (b'x' - b'A' + 1) as usize].join(" ");
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 \
         /LastChar 120 /Widths [{widths}] /ToUnicode 6 0 R >>"
    );
    build(&content, &font, Some(&cmap))
}

/// Whether every left marker comes before every right marker, per surface.
fn column_orders(pdf: Vec<u8>, left: &[String], right: &[String]) -> Vec<(&'static str, bool)> {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let options = ConversionOptions::default();
    let text = doc.extract_text(0).expect("text");
    let md = doc.to_markdown(0, &options).expect("markdown");
    let html = doc.to_html(0, &options).expect("html");
    let plain = doc.to_plain_text(0, &options).expect("plain");
    let spans: String = doc
        .extract_spans_with_reading_order(0, ReadingOrder::ColumnAware)
        .expect("spans")
        .iter()
        .map(|s| s.text.clone())
        .collect::<Vec<_>>()
        .join("\n");
    let mut orders = Vec::new();
    for (surface, out) in [
        ("text", text),
        ("markdown", md),
        ("html", html),
        ("plain", plain),
        ("spans", spans),
    ] {
        let at = |m: &String| {
            out.find(m.as_str())
                .unwrap_or_else(|| panic!("{surface}: `{m}` is missing: {out}"))
        };
        let last_left = left.iter().map(at).max().unwrap();
        let first_right = right.iter().map(at).min().unwrap();
        orders.push((surface, last_left < first_right));
    }
    orders
}

#[test]
fn test_an_ideographic_two_column_page_with_a_narrow_gutter_reads_the_same_on_every_surface() {
    let left: Vec<String> = (0..IDEO_LINES).map(|k| ideograph(0, k)).collect();
    let right: Vec<String> = (0..IDEO_LINES).map(|k| ideograph(1, k)).collect();
    let orders = column_orders(ideograph_page(), &left, &right);
    assert!(orders.iter().all(|(_, c)| *c), "column by column on each surface: {orders:?}");
}

#[test]
fn test_a_latin_two_column_page_with_a_narrow_gutter_reads_the_same_on_every_surface() {
    let left: Vec<String> = (0..LINES).map(|k| marker(0, k)).collect();
    let right: Vec<String> = (0..LINES).map(|k| marker(1, k)).collect();
    let orders = column_orders(latin_page(), &left, &right);
    assert!(orders.iter().all(|(_, c)| *c), "column by column on each surface: {orders:?}");
}
