//! An untagged page of two columns of ideographic prose is read column by
//! column.
//!
//! Ideographic text sets no spaces, so a line of twelve ideographs is twelve
//! em of running text with twelve characters in it. Which region is prose
//! has to be judged by the line's measure on the page, not by how many
//! characters it holds: a count of characters judges a line of a script
//! that sets one character per em against the threshold of one that sets
//! three, and this page was taken for something other than prose and read
//! row by row across the gutter.
//!
//! The page: a left and a right column, ten lines each, twelve ideographs
//! of 10 pt per line (1000-unit widths, so each line is 120 pt long), the
//! columns 128 pt apart. Each line begins with its own marker ideograph.
//! Expected: every line of the left column comes before any line of the
//! right column, in text, Markdown, HTML and the plain-text converter.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const LINES: usize = 10;

/// The marker that begins line `k` of `column` (0 left, 1 right).
fn marker(column: usize, k: usize) -> char {
    char::from_u32(0x4E00 + 3 * (column * LINES + k) as u32).unwrap()
}

fn code(column: usize, k: usize) -> u8 {
    b'A' + (column * LINES + k) as u8
}

fn page() -> Vec<u8> {
    // Codes `A`..`T` map to the twenty markers, `x` to a filler ideograph.
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n",
    );
    cmap.push_str(&format!("{} beginbfchar\n", 2 * LINES + 1));
    for column in 0..2 {
        for k in 0..LINES {
            cmap.push_str(&format!(
                "<{:02X}> <{:04X}>\n",
                code(column, k),
                marker(column, k) as u32
            ));
        }
    }
    cmap.push_str(
        "<78> <6C34>\nendbfchar\nendcmap CMapName currentdict /CMap defineresource pop end end",
    );

    let mut content = String::from("BT /F1 10 Tf\n");
    for column in 0..2 {
        let x = if column == 0 { 72.0 } else { 320.0 };
        for k in 0..LINES {
            let y = 700.0 - 14.0 * k as f32;
            let line: String = std::iter::once(code(column, k) as char)
                .chain(std::iter::repeat_n('x', 11))
                .collect();
            content.push_str(&format!("1 0 0 1 {x} {y} Tm ({line}) Tj\n"));
        }
    }
    content.push_str("ET\n");

    let widths = vec!["1000"; (b'x' - b'A' + 1) as usize].join(" ");
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 7];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    let stream = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, data: &[u8]| {
        off[id] = buf.len();
        buf.extend_from_slice(
            format!("{id} 0 obj\n<< /Length {} >>\nstream\n", data.len()).as_bytes(),
        );
        buf.extend_from_slice(data);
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
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 \
             /LastChar 120 /Widths [{widths}] /ToUnicode 6 0 R >>"
        ),
    );
    stream(&mut buf, &mut off, 6, cmap.as_bytes());
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

#[test]
fn test_a_two_column_page_of_ideographs_is_read_column_by_column() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let text = doc.extract_text(0).expect("text");
    let md = doc.to_markdown(0, &options).expect("markdown");
    let html = doc.to_html(0, &options).expect("html");
    let plain = doc.to_plain_text(0, &options).expect("plain");
    for (surface, out) in [
        ("text", &text),
        ("markdown", &md),
        ("html", &html),
        ("plain", &plain),
    ] {
        let at = |c: char| {
            out.find(c)
                .unwrap_or_else(|| panic!("{surface}: marker {c} is missing: {out}"))
        };
        let last_left = (0..LINES).map(|k| at(marker(0, k))).max().unwrap();
        let first_right = (0..LINES).map(|k| at(marker(1, k))).min().unwrap();
        assert!(
            last_left < first_right,
            "{surface}: the right column starts before the left one ends: {out}"
        );
    }
}
