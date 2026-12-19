//! Columns a narrow gutter apart are read down each column, not across.
//!
//! Two pages, one shape of failure: lines of neighbouring columns emitted
//! row by row, each column's sentence broken by the other's.
//!
//! * A magazine page sets a standfirst over its first two columns and three
//!   columns of body beneath, the first two a little more than a word space
//!   apart. The standfirst crosses the first gutter above the columns, and
//!   the page-wide corridor sweep counted those lines against it, so the
//!   gutter went unseen; the body lines that run to the measure then linked
//!   to the next column's lines and the two columns became one block, read
//!   across.
//! * An OCR'd newspaper page has four columns, the baselines of the first
//!   two a few points apart, a run of rows the OCR read as one line across
//!   the first gutter, and a gutter between the last two narrower than an
//!   em. The two-column detector saw only the middle gutter in its central
//!   window and cut the page in half; and the XY-cut refused the first gutter
//!   for the merged lines and the last one because each line of the third
//!   column "resumed" an em on at the fourth column's margin.

use pdf_oxide::document::PdfDocument;

fn pdf(content: &str, width: u32) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} 792] \
             /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

/// One show string at (x, y) in Courier of the given size.
fn show(content: &mut String, size: u32, x: f32, y: f32, text: &str) {
    content.push_str(&format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n"));
}

/// The line of column `tag` numbered `i`. Every line is the same number of
/// Courier characters, so every line of a column ends at the same x.
fn line(tag: &str, i: usize, tail: &str) -> String {
    format!("{tag}{i:02}{tail}")
}

fn assert_column_major(text: &str, columns: &[Vec<String>]) {
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle:?} is missing:\n{text}"))
    };
    for column in columns {
        for pair in column.windows(2) {
            assert!(
                at(&pair[0]) < at(&pair[1]),
                "{:?} is not read before {:?}:\n{text}",
                pair[0],
                pair[1]
            );
        }
    }
    for pair in columns.windows(2) {
        let last = pair[0].last().unwrap();
        let first = &pair[1][0];
        assert!(
            at(last) < at(first),
            "the columns were read across each other: {last:?} comes after {first:?}:\n{text}"
        );
    }
}

/// Three columns of 10 pt Courier, 30 characters (180 pt) each. The first
/// two stand 8 pt apart — under a line height, over a word space — and the
/// third 18 pt further on. Four lines of an 11 pt standfirst run across the
/// first gutter, over the first two columns only.
fn standfirst_over_three_columns() -> (Vec<u8>, Vec<Vec<String>>) {
    let mut content = String::new();
    for (i, text) in [
        "As far as scientists are concerned the game of",
        "spotting things is anything but child's play as",
        "it rests on imagining what another player sees",
        "and researchers ask which animals share it too",
    ]
    .iter()
    .enumerate()
    {
        show(&mut content, 11, 40.0, 700.0 - 14.0 * i as f32, text);
    }
    let tail = " so it reads down the page";
    let xs = [40.0, 228.0, 426.0];
    let mut columns = Vec::new();
    for (tag, x) in ["aa", "bb", "cc"].iter().zip(xs) {
        let mut column = Vec::new();
        for i in 0..10 {
            let text = line(tag, i, tail);
            assert_eq!(text.len(), 30);
            show(&mut content, 10, x, 600.0 - 12.0 * i as f32, &text);
            column.push(text);
        }
        columns.push(column);
    }
    (pdf(&content, 640), columns)
}

#[test]
fn test_a_gutter_closed_only_above_the_columns_keeps_them_apart() {
    let (bytes, columns) = standfirst_over_three_columns();
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(
        text.find("As far as").unwrap() < text.find(&columns[0][0]).unwrap(),
        "the standfirst is read first:\n{text}"
    );
    assert_column_major(&text, &columns);
}

/// Four columns of 8 pt Courier, 25 characters (120 pt) each, as an OCR
/// text layer sets a newspaper: the second column's baselines 4 pt below
/// the first's, six rows in the middle of the first two read as one line
/// from the first column's margin to the second's measure, and the fourth
/// column 6 pt from the third, on the third's baselines but for a point.
/// Over them a masthead of short pieces and a headline, and under them the
/// specks an OCR layer reads as glyphs.
fn four_column_ocr_page() -> (Vec<u8>, Vec<Vec<String>>) {
    let mut content = String::new();
    show(&mut content, 20, 120.0, 720.0, "BUSINESS");
    show(&mut content, 8, 131.0, 700.0, "* *");
    show(&mut content, 8, 250.0, 700.0, "THURSDAY, JULY 4");
    show(&mut content, 24, 50.0, 660.0, "Vast Data Networks Near");
    show(&mut content, 8, 70.0, 632.0, "By Staff Writer");
    show(&mut content, 6, 70.0, 622.0, "Wire Service");
    // Specks the OCR read as glyphs, clear of the columns.
    for (x, speck) in [(60.0, "m"), (200.0, "."), (330.0, ":"), (460.0, "-")] {
        show(&mut content, 8, x, 380.0, speck);
    }
    let tail = " runs down its column";
    let (x, y0) = ([50.0, 178.0, 306.0, 432.0], [600.0, 596.0, 600.0, 599.0]);
    let mut columns: Vec<Vec<String>> = vec![Vec::new(); 4];
    for i in 0..20 {
        let texts: Vec<String> = ["aa", "bb", "cc", "dd"]
            .iter()
            .map(|tag| line(tag, i, tail))
            .collect();
        for t in &texts {
            assert_eq!(t.len(), 25);
        }
        if (10..16).contains(&i) {
            // One OCR line across the first gutter, on the first column's
            // baseline.
            let merged = format!("{}  {}", texts[0], texts[1]);
            show(&mut content, 8, x[0], y0[0] - 10.0 * i as f32, &merged);
        } else {
            for c in 0..2 {
                show(&mut content, 8, x[c], y0[c] - 10.0 * i as f32, &texts[c]);
            }
        }
        for c in 2..4 {
            show(&mut content, 8, x[c], y0[c] - 10.0 * i as f32, &texts[c]);
        }
        for (c, t) in texts.into_iter().enumerate() {
            columns[c].push(t);
        }
    }
    (pdf(&content, 612), columns)
}

#[test]
fn test_a_four_column_ocr_page_is_read_down_each_column() {
    let (bytes, columns) = four_column_ocr_page();
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let text = doc.extract_text(0).unwrap();
    // The merged rows carry both columns' words and can only be read where
    // they stand; every other line of the first two columns is held to
    // column order.
    let unmerged = |c: usize| -> Vec<String> {
        columns[c]
            .iter()
            .enumerate()
            .filter(|(i, _)| !(10..16).contains(i))
            .map(|(_, t)| t.clone())
            .collect()
    };
    // The first column's rows above the merge come before the second
    // column's first line.
    let first_two = vec![unmerged(0)[..10].to_vec(), unmerged(1)];
    assert_column_major(&text, &first_two);
    assert_column_major(&text, &[columns[2].clone(), columns[3].clone()]);
    let at = |needle: &str| text.find(needle).unwrap();
    assert!(
        at(columns[1].last().unwrap()) < at(&columns[2][0]),
        "the second column is read before the third:\n{text}"
    );
}
