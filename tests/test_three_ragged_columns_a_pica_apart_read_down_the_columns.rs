//! Three ragged-right columns a pica apart read down the columns on every
//! surface.
//!
//! An IRS instructions page sets three columns of 9 pt type 168 pt wide with
//! 12 pt gutters. `topological_block_order` joins two spans on one row when
//! their gap is under a line height and the link does not cross *the* page
//! gutter — and a three-column page has no single gutter for it to keep to,
//! so the second column's longest line, ending 9 pt short of the third
//! column's margin, linked across, union-find made the two columns one
//! block, and the block was read row by row: `even if it is not taxable by
//! that complete lines 2, 3a, and 4 on Form country.` v0.3.78 read the page
//! column by column, and so does every engine on the panel.
//!
//! A gutter is a page-tall corridor no line crosses, and this page has two.
//! The reorderer now refuses a row link across any of the page's corridors.
//!
//! This page has the shape that failed — the geometry is the evidence, and
//! the words are generated: three columns at x = 42, 222 and 400
//! of 9 pt Helvetica at 11 pt leading, the first set to a 160 pt measure,
//! the second to 171 pt and the third to 174 pt, so the second column's
//! longest lines end eight points short of the third column — wider than a
//! word space, under a line height — while the first clears the second by a
//! full gutter.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Helvetica advance widths at 1000 units/em (the AFM) for the glyphs used
/// here.
fn advance(c: char) -> f32 {
    match c {
        'a' | 'b' | 'd' | 'e' | 'g' | 'h' | 'n' | 'o' | 'p' | 'q' | 'u' => 556.0,
        'c' | 'k' | 's' | 'v' | 'x' | 'y' | 'z' => 500.0,
        'f' | 't' => 278.0,
        'r' => 333.0,
        'i' | 'j' | 'l' => 222.0,
        'm' => 833.0,
        'w' => 722.0,
        'A' | 'E' | 'P' | 'V' | 'Y' => 667.0,
        'F' | 'T' => 611.0,
        'C' | 'D' | 'H' | 'N' | 'R' | 'U' => 722.0,
        'M' => 833.0,
        'W' => 944.0,
        'J' => 500.0,
        'I' => 278.0,
        'L' => 556.0,
        '.' | ',' | ' ' => 278.0,
        _ => 556.0,
    }
}

const SIZE: f32 = 9.0;
const LEADING: f32 = 11.0;
/// The measure of each column: the first is set narrow, as the reporter's
/// is (its lines end a full gutter short of the second column), and the
/// second's longest lines end within a line height of the third column,
/// which is the link that fused them.
const MEASURES: [f32; 3] = [160.0, 171.0, 174.0];
const COLUMNS: [f32; 3] = [42.0, 222.0, 400.0];

fn width(s: &str) -> f32 {
    s.chars().map(|c| advance(c) / 1000.0 * SIZE).sum()
}

/// The `i`th pseudo-word: `i` spelt in letters, padded to a length that
/// cycles through 2..9 so the lines fill raggedly. Every word is distinct,
/// so a run of two lines matches the surface in one place only.
fn word(i: usize) -> String {
    let mut n = i;
    let mut w = String::new();
    loop {
        w.push((b'a' + (n % 26) as u8) as char);
        n /= 26;
        if n == 0 {
            break;
        }
    }
    let len = 2 + (i * 5) % 8;
    while w.chars().count() < len {
        w.push('x');
    }
    w
}

/// The running text of a column: two hundred distinct pseudo-words, each
/// column's from its own range.
fn column_text(column: usize) -> String {
    (0..200)
        .map(|i| word(column * 1000 + i))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The lines of a column, filled greedily to its measure.
fn lines(text: &str, measure: f32) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let candidate = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if width(&candidate) > measure && !line.is_empty() {
            out.push(std::mem::take(&mut line));
            line = word.to_string();
        } else {
            line = candidate;
        }
    }
    if !line.is_empty() {
        out.push(line);
    }
    out
}

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (column, (x, measure)) in COLUMNS.iter().zip(MEASURES).enumerate() {
        for (i, l) in lines(&column_text(column), measure).iter().enumerate() {
            let y = 720.0 - LEADING * i as f32;
            c.push_str(&format!("BT /F1 {SIZE} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({l}) Tj ET\n"));
        }
    }
    build_page(&c)
}

/// The surface's words, one space apart, with markup and punctuation
/// removed.
fn words(surface: &str) -> String {
    surface
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn test_the_fixture_has_the_shape_that_failed() {
    // The second column's longest line must end within a line height of the
    // third column's margin, or the row link this guards against never
    // forms; the first column's lines must not, or all three columns fuse
    // into one block and the reorderer declines the page instead.
    let gap = |i: usize| {
        let longest = lines(&column_text(i), MEASURES[i])
            .iter()
            .map(|l| width(l))
            .fold(0.0f32, f32::max);
        COLUMNS[i + 1] - (COLUMNS[i] + longest)
    };
    assert!(gap(0) > SIZE * 1.5, "the first column reaches the second: {:.1} pt", gap(0));
    // Wider than a word space (three quarters of an em), so it is a gutter
    // to `page_corridors`; under a line height, so it links.
    assert!(
        (0.75 * SIZE..SIZE).contains(&gap(1)),
        "the second column's longest line ends {:.1} pt short of the third",
        gap(1)
    );
    for (column, measure) in MEASURES.into_iter().enumerate() {
        assert!(
            lines(&column_text(column), measure).len() >= 24,
            "a column is too short to be one"
        );
    }
}

#[test]
fn test_three_columns_read_down_the_columns_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for (name, surface) in [("text", &text), ("markdown", &md), ("html", &html)] {
        let flat = words(surface);
        for (col, measure) in MEASURES.into_iter().enumerate() {
            // Consecutive lines of one column follow each other, with no
            // line of another column between them.
            for pair in lines(&column_text(col), measure).windows(2) {
                let expected = words(&format!("{} {}", pair[0], pair[1]));
                assert!(
                    flat.contains(&expected),
                    "{name}: column {col} was read across into its neighbour at {:?}; got\n{surface}",
                    pair[0]
                );
            }
        }
    }
}

/// Minimal single-content-stream page writer.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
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
