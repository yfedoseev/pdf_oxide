//! A two-column paper page with a small table at the head of its right
//! column: a header row ruled off by a rule across the table, the dataset
//! names ruled apart from the figures by a vertical rule beside every row,
//! and the figures set apart by space alone. The folio under the gutter
//! closes it, so the page reads as regions of prose rather than as two
//! columns, but the rules stand among the table's rows, and prose carries
//! none: the table is a table, its columns and rows as set.
//!
//! The same page without the rules has no table: on a page read as
//! regions of prose, words alone make none. Without the folio one gutter
//! runs the page's height, and words make no table there either. Prose
//! regions with a rule that is no table's — across the page, down the
//! gutter, around a box — have no table.
//! Invented names and text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The table's rows: name, two marks, size, format.
const ROWS: &[[&str; 5]] = &[
    ["Alphaset", "Y", "Y", "509k", "PNG"],
    ["Betaset", "Y", "Y", "112k", "PDF"],
    ["Gammabank", "Y", "N", "145k", "JPEG"],
    ["Combined-Alpha(*)", "Y", "Y", "400k", "PNG"],
    ["Combined(**)", "Y", "Y", "500k", "PNG"],
    ["Synthset", "Y", "Y", "600k", "PNG"],
];

/// Where the header's and the rows' cells start.
const HEAD_X: [f32; 4] = [412.33, 442.9, 477.79, 508.3];
const CELL_X: [f32; 5] = [317.06, 417.9, 449.9, 476.4, 512.6];
/// The table's rows' baselines step down from the header's.
const HEAD_Y: f32 = 711.4;
const PITCH: f32 = 11.955;

const WORDS: &[&str] = &[
    "the",
    "harbour",
    "records",
    "were",
    "kept",
    "for",
    "every",
    "season",
    "and",
    "measured",
    "against",
    "a",
    "lantern",
    "survey",
    "whose",
    "tides",
    "ran",
    "along",
    "northerly",
    "channels",
    "where",
    "pilots",
    "logged",
    "their",
    "soundings",
    "before",
    "each",
    "crossing",
    "of",
    "quay",
];

/// Times-Roman advance widths of the lowercase letters, in thousandths of
/// an em (the font's metrics); a space is 250.
const LOWER: [u16; 26] = [
    444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389,
    278, 500, 500, 722, 500, 500, 444,
];

/// A line of prose set justified `width` points wide at 9.96 pt Times,
/// starting at word `k` of the list, as the paper's typesetter writes one:
/// a `TJ` array of its words a word space's kern apart, and the character
/// spacing that makes it fill the measure, spread over its letters.
fn prose_line(k: &mut usize, width: f32) -> (String, f32) {
    let advance = |w: &str| -> f32 {
        w.bytes()
            .map(|b| f32::from(LOWER[usize::from(b - b'a')]))
            .sum::<f32>()
            * 9.96
            / 1000.0
    };
    let space = 250.0 * 9.96 / 1000.0;
    let (mut words, mut natural): (Vec<&str>, f32) = (Vec::new(), 0.0);
    loop {
        let w = WORDS[*k % WORDS.len()];
        let next = natural + advance(w) + if words.is_empty() { 0.0 } else { space };
        if next > width {
            break;
        }
        words.push(w);
        natural = next;
        *k += 1;
    }
    let letters: usize = words.iter().map(|w| w.len()).sum();
    let tc = (width - natural) / letters as f32;
    let tj: Vec<String> = words.iter().map(|w| format!("({w})")).collect();
    (tj.join(" -250 "), tc)
}

/// What the page draws: its table, its rules and its folio.
#[derive(Clone, Copy)]
struct Shape {
    /// The table at the head of the right column; prose there where not.
    table: bool,
    /// The rule under the header, from and to x.
    header_rule: Option<(f32, f32)>,
    /// A stroke beside each row between the names and the figures.
    row_strokes: bool,
    /// The folio under the gutter.
    folio: bool,
    /// Other paths, as content operators.
    extra: &'static str,
    /// The left column's first baseline.
    left_top: f32,
}

/// The page as the paper sets it.
const AS_SET: Shape = Shape {
    table: true,
    header_rule: Some((311.08, 542.89)),
    row_strokes: true,
    folio: true,
    extra: "",
    left_top: 707.94,
};

fn page(shape: Shape) -> Vec<u8> {
    let mut c = String::from("0.4 w\n");
    let mut k = 0usize;
    if let Some((from, to)) = shape.header_rule {
        c.push_str(&format!("{from} 707.85 m {to} 707.85 l S\n"));
    }
    if shape.row_strokes {
        for r in 0..=ROWS.len() {
            let top = 720.0 - PITCH * r as f32;
            c.push_str(&format!("406.35 {:.2} m 406.35 {:.2} l S\n", top, top - PITCH + 0.2));
        }
    }
    c.push_str(shape.extra);
    c.push_str("BT /F1 9.96 Tf\n");
    // Left column: prose from the top of the page to its foot, its lines
    // off the right column's baselines by a third of a line, as set.
    for i in 0..54 {
        let y = shape.left_top - 11.955 * i as f32;
        let (line, tc) = prose_line(&mut k, 236.26);
        c.push_str(&format!("{tc:.3} Tc 1 0 0 1 50.11 {y:.2} Tm [{line}] TJ\n"));
    }
    // Right column: the table, or prose in its place.
    c.push_str("0 Tc\n");
    if shape.table {
        for (x, h) in HEAD_X.iter().zip(["Tags", "Bbox", "Size", "Format"]) {
            c.push_str(&format!("1 0 0 1 {x} {HEAD_Y} Tm ({h}) Tj\n"));
        }
        for (r, row) in ROWS.iter().enumerate() {
            let y = HEAD_Y - PITCH * (r + 1) as f32 - 0.4;
            for (x, cell) in CELL_X.iter().zip(row.iter()) {
                c.push_str(&format!("1 0 0 1 {x} {y:.2} Tm ({cell}) Tj\n"));
            }
        }
    } else {
        for r in 0..=ROWS.len() {
            let y = HEAD_Y - PITCH * r as f32;
            let (line, tc) = prose_line(&mut k, 236.25);
            c.push_str(&format!("{tc:.3} Tc 1 0 0 1 308.86 {y:.2} Tm [{line}] TJ\n"));
        }
        c.push_str("0 Tc\n");
    }
    // Under the table: its caption, prose, a heading, prose.
    let mut y = 616.9;
    let block = |c: &mut String, lines: usize, y: &mut f32, k: &mut usize| {
        for _ in 0..lines {
            let (line, tc) = prose_line(k, 236.25);
            c.push_str(&format!("{tc:.3} Tc 1 0 0 1 308.86 {y:.2} Tm [{line}] TJ\n"));
            *y -= 11.955;
        }
    };
    block(&mut c, 5, &mut y, &mut k);
    y -= 12.0;
    block(&mut c, 5, &mut y, &mut k);
    y -= 6.0;
    c.push_str(&format!(
        "/F2 11.96 Tf 1 0 0 1 308.86 {y:.2} Tm (4. The Survey Model) Tj /F1 9.96 Tf\n"
    ));
    y -= 18.0;
    block(&mut c, 9, &mut y, &mut k);
    y -= 6.0;
    block(&mut c, 20, &mut y, &mut k);
    // The folio, centred under the gutter.
    c.push_str("0 Tc\n");
    if shape.folio {
        c.push_str("1 0 0 1 295.02 51.0 Tm (4) Tj\n");
    }
    c.push_str("ET\n");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn markdown(shape: Shape) -> String {
    let doc = PdfDocument::from_bytes(page(shape)).expect("parse");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("markdown")
}

fn table_lines(md: &str) -> Vec<&str> {
    md.lines().filter(|l| l.starts_with('|')).collect()
}

/// Whether `md` holds the table: its header, and each row a line of the
/// table that starts with the row's name in a cell of its own and reads the
/// row's values in order. The second mark and the size, an em apart, may
/// share a cell (see the open test below).
fn holds_the_table(md: &str) -> bool {
    let table = table_lines(md);
    ["Tags", "Bbox", "Size", "Format"]
        .iter()
        .all(|h| table.iter().any(|l| l.contains(h)))
        && ROWS.iter().all(|row| {
            table.iter().any(|l| {
                let words: Vec<&str> = l
                    .split(|c: char| c == '|' || c.is_whitespace())
                    .filter(|w| !w.is_empty())
                    .collect();
                l.starts_with(&format!("| {} |", row[0])) && words == row.to_vec()
            })
        })
}

/// Whether each row of the table is a row of five cells, each value in a
/// cell of its own.
fn holds_a_cell_per_value(md: &str) -> bool {
    let table = table_lines(md);
    ROWS.iter().all(|row| {
        let line = format!("| {} |", row.join(" | "));
        table.contains(&line.as_str())
    })
}

#[test]
fn test_a_ruled_table_in_one_column_of_a_two_column_page_reads_as_a_table() {
    let md = markdown(AS_SET);
    assert!(holds_the_table(&md), "the table:\n{md}");
    assert!(
        !table_lines(&md)
            .iter()
            .any(|l| l.contains("harbour") || l.contains("soundings")),
        "no prose is in the table:\n{md}"
    );
}

/// The rule beside the names drawn a stroke per row stands among the rows
/// with the header rule cut short of the table's width.
#[test]
fn test_a_column_rule_of_row_strokes_holds_the_table_with_its_header_rule_cut_short() {
    let md = markdown(Shape {
        header_rule: Some((311.08, 420.0)),
        ..AS_SET
    });
    assert!(holds_the_table(&md), "the table:\n{md}");
}

/// Without its rules the table is words in a region of prose: no table.
#[test]
fn test_the_same_words_without_rules_on_a_region_page_make_no_table() {
    let md = markdown(Shape {
        header_rule: None,
        row_strokes: false,
        ..AS_SET
    });
    assert!(table_lines(&md).is_empty(), "no table:\n{md}");
}

/// Without the folio one gutter runs the page's height, and the words of
/// a two-column page make no table, ruled or not.
#[test]
fn test_a_page_cut_by_one_gutter_reads_no_table_from_words() {
    let md = markdown(Shape {
        folio: false,
        ..AS_SET
    });
    assert!(table_lines(&md).is_empty(), "no table:\n{md}");
}

/// The table's words with rules that are no table's: a rule across the
/// page on the header's line, a rule down the gutter beside the table, a
/// box around it. None stands among the rows, and the words make no table;
/// with the table's own rules (the page as set) the same words do.
#[test]
fn test_the_table_words_with_rules_that_are_no_tables_read_no_table() {
    for extra in [
        "50.11 707.85 m 545.11 707.85 l S\n",
        "297.6 630.0 m 297.6 722.0 l S\n",
        "304.0 630.0 245.0 92.0 re S\n",
    ] {
        let md = markdown(Shape {
            header_rule: None,
            row_strokes: false,
            extra,
            ..AS_SET
        });
        assert!(table_lines(&md).is_empty(), "no table with {extra:?}:\n{md}");
    }
    assert!(holds_the_table(&markdown(AS_SET)), "the page as set holds the table");
}

/// Open: the second mark and the size stand an em apart on every row and
/// are two columns, but the column clustering reads them as one ("Y 509k"),
/// as the previous release did. Telling them apart without parting the
/// close columns of other tables is not done yet.
#[test]
#[ignore = "open: close columns an em apart read as one column"]
fn test_the_mark_and_the_size_an_em_apart_are_cells_of_their_own() {
    let md = markdown(AS_SET);
    assert!(holds_a_cell_per_value(&md), "a cell per value:\n{md}");
}

/// Two fill-in underlines between the right column's prose lines, each
/// across the column's measure: rules among a region's lines that carry no
/// columns make no table.
#[test]
fn test_underlines_between_prose_lines_make_no_table() {
    let md = markdown(Shape {
        table: false,
        header_rule: None,
        row_strokes: false,
        extra: "308.86 705.4 m 545.11 705.4 l S\n308.86 693.45 m 545.11 693.45 l S\n",
        ..AS_SET
    });
    assert!(table_lines(&md).is_empty(), "{md}");
}
