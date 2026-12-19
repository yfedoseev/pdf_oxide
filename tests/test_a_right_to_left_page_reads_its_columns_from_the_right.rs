//! A right-to-left page is read from its right edge: its right column
//! first, and a table's rightmost column as the table's first.
//!
//! The page's primary direction is the count of its strong right-to-left
//! letters against its left-to-right ones (UAX #9). A Hebrew page set in two
//! columns reads the right column first; an Arabic table's first logical
//! column is its rightmost. Reading order took columns and table columns
//! left to right whatever the page's direction.
//! The page has two columns of twelve one-word Hebrew lines and, below them,
//! a ruled table of three columns and three rows of Arabic words.
//! Expected: text gives the right column before the left; Markdown and HTML
//! give each table row from its rightmost cell.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// F1 maps the bytes `A`..`L` to twelve Hebrew letters and `a`..`l` to
/// twelve Arabic letters.
fn to_unicode() -> String {
    let hebrew = (0..12).map(|k| format!("<{:02X}> <{:04X}>\n", b'A' + k, 0x05D0 + k as u32));
    let arabic = (0..12).map(|k| format!("<{:02X}> <{:04X}>\n", b'a' + k, 0x0628 + k as u32));
    let entries: String = hebrew.chain(arabic).collect();
    format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n\
         24 beginbfchar\n{entries}endbfchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    )
}

/// The letters of the k-th word of a set: three letters `stride` apart.
fn letters(k: usize, stride: usize) -> [usize; 3] {
    [k % 12, (k + stride) % 12, (k + 2 * stride) % 12]
}

/// The byte string of a word, its letters from `base`.
fn word(base: u8, k: usize, stride: usize) -> String {
    letters(k, stride)
        .iter()
        .map(|&i| (base + i as u8) as char)
        .collect()
}

/// What `word` extracts to, its letters from `first`, in either order.
fn decoded(first: u32, k: usize, stride: usize) -> (String, String) {
    let s: String = letters(k, stride)
        .iter()
        .map(|&i| char::from_u32(first + i as u32).unwrap())
        .collect();
    let r: String = s.chars().rev().collect();
    (s, r)
}

fn find(out: &str, (s, r): &(String, String)) -> usize {
    out.find(s.as_str())
        .or_else(|| out.find(r.as_str()))
        .unwrap_or_else(|| panic!("{s} missing: {out}"))
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    // Two columns, right-aligned at 540 and at 282, twelve lines each: the
    // right column's words take neighbouring letters, the left column's
    // letters five apart, so no word stands in both.
    for row in 0..12 {
        let y = 720 - 16 * row as i32;
        for (right_edge, stride) in [(540.0, 1), (282.0, 5)] {
            let w = word(b'A', row, stride);
            let x = right_edge - 3.0 * 0.667 * 12.0;
            c.push_str(&format!("BT /F1 12 Tf {x:.2} {y} Td ({w}) Tj ET\n"));
        }
    }
    // A ruled table, three columns of 120 pt from x=180, three rows of 20 pt.
    for i in 0..=3 {
        let y = 460 - 20 * i;
        c.push_str(&format!("180 {y} m 540 {y} l S\n"));
        let x = 180 + 120 * i;
        c.push_str(&format!("{x} 400 m {x} 460 l S\n"));
    }
    for row in 0..3 {
        for col in 0..3 {
            let w = word(b'a', row * 3 + col, 1);
            let x = 190 + 120 * col;
            let y = 446 - 20 * row;
            c.push_str(&format!("BT /F1 10 Tf {x} {y} Td ({w}) Tj ET\n"));
        }
    }
    let cmap = to_unicode();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{c}endstream", c.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_the_right_column_is_read_first() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let right_last = find(&text, &decoded(0x05D0, 11, 1));
    let left_first = find(&text, &decoded(0x05D0, 0, 5));
    assert!(right_last < left_first, "the left column is read before the right ends: {text}");
}

#[test]
fn test_a_right_to_left_table_reads_from_its_rightmost_column() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        for row in 0..3 {
            let rightmost = find(&out, &decoded(0x0628, row * 3 + 2, 1));
            let leftmost = find(&out, &decoded(0x0628, row * 3, 1));
            assert!(rightmost < leftmost, "{surface}: row {row} read from the left: {out}");
        }
    }
}
