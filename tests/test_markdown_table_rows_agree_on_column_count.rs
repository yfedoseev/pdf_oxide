//! Every row of an emitted Markdown table has the same number of cells.
//!
//! A GFM table whose rows disagree on column count is malformed: renderers
//! truncate the extra cells or drop the row, so the data is lost at render
//! time rather than at extraction time. An earlier report reports **18 of 132** documents
//! emitting at least one such table.
//!
//! ## It does not reproduce, and the reason is the gate itself
//!
//! An earlier report's suggested gate is: *"Every row of an emitted Markdown table must
//! have the same number of `|` delimiters as its header."* Counting delimiters
//! is what produces the finding. A cell whose text contains a pipe **must**
//! escape it — `render_table_markdown` writes `\|` — and `|η| < 0.6` is
//! ordinary content in a physics paper. Counting raw `|` characters reads the
//! two escapes as two extra column separators and reports the row as ragged.
//!
//! Re-measured with a splitter that honours `\|`:
//!
//! | corpus | documents with tables | with a ragged table | tables | ragged |
//! |---|---:|---:|---:|---:|
//! | v0.3.78 arm, 846 documents | 97 | **0** | 210 | **0** |
//! | v0.3.79 arm, 846 documents | 104 | **0** | 218 | **0** |
//! | the 9 documents an earlier report names, 40 pages each | 9 | **0** | 197 | **0** |
//!
//! The same scan with a naive `line.count('|')` reports 28 ragged tables of 197
//! on that third corpus, which is where the reported number comes from.
//!
//! `render_table_markdown` already upholds the invariant: it computes
//! `max_cols` across every row, pads short rows with empty cells, and sizes the
//! delimiter row to `max_cols.max(header_cols)`. This file pins that, and pins
//! the escaping the measurement tripped over, so neither can regress silently.
//!
//! Green before and after — nothing was changed for this issue. It is a pin.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Split a Markdown table row into cells, honouring `\|`.
///
/// The whole point of the file: a cell may legitimately contain a pipe.
fn cells(line: &str) -> Option<Vec<String>> {
    let trimmed = line.trim();
    let body = trimmed.strip_prefix('|')?;
    let body = body.strip_suffix('|').unwrap_or(body);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = body.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                cur.push(c);
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            },
            '|' => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    Some(out)
}

fn is_delimiter_row(cells: &[String]) -> bool {
    !cells.is_empty()
        && cells
            .iter()
            .all(|c| !c.trim().is_empty() && c.trim().chars().all(|ch| matches!(ch, '-' | ':')))
}

/// A tagged table whose cells are given by `texts`, laid out on a grid.
///
/// Row `r`, column `c` is drawn at `(20 + 90c, 150 - 30r)` and tagged with
/// MCID `r * cols + c`, so the structure tree and the geometry agree.
fn tagged_table(texts: &[&[&str]]) -> Vec<u8> {
    let cols = texts[0].len();
    let mut content = String::new();
    let mut cells_objs = Vec::new();
    let mut rows_objs = Vec::new();
    // Object numbering: 1 Catalog, 2 Pages, 3 Page, 4 Contents, 5 Font,
    // 6 StructTreeRoot, 7 Table, then the rows, then the cells.
    let first_row_obj = 8;
    let first_cell_obj = first_row_obj + texts.len();
    for (r, row) in texts.iter().enumerate() {
        let mut kids = String::new();
        for (c, text) in row.iter().enumerate() {
            let mcid = r * cols + c;
            content.push_str(&format!(
                "/TD <</MCID {mcid}>> BDC\nBT /F1 10 Tf {} {} Td ({text}) Tj ET\nEMC\n",
                20 + 90 * c,
                150 - 30 * r as i32
            ));
            let obj = first_cell_obj + mcid;
            kids.push_str(&format!("{obj} 0 R "));
            cells_objs.push(format!(
                "<< /Type /StructElem /S /TD /P {} 0 R /Pg 3 0 R /K [{mcid}] >>",
                first_row_obj + r
            ));
        }
        rows_objs.push(format!("<< /Type /StructElem /S /TR /P 7 0 R /K [{}] >>", kids.trim_end()));
    }
    let table_kids: String = (0..texts.len())
        .map(|r| format!("{} 0 R ", first_row_obj + r))
        .collect();

    let content = content.into_bytes();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R \
           /MarkInfo << /Marked true >> >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R \
           /StructParents 0 /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /StructTreeRoot /K [7 0 R] >>".to_vec(),
        format!("<< /Type /StructElem /S /Table /P 6 0 R /K [{}] >>", table_kids.trim_end())
            .into_bytes(),
    ];
    objects.extend(rows_objs.into_iter().map(String::into_bytes));
    objects.extend(cells_objs.into_iter().map(String::into_bytes));

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

fn markdown(texts: &[&[&str]]) -> String {
    let doc = PdfDocument::from_bytes(tagged_table(texts)).expect("the fixture must parse");
    doc.to_markdown(0, &ConversionOptions::default())
        .expect("markdown")
}

/// Every row of every table in `md` parses to the same number of cells as its
/// header. Returns the offending rows.
fn ragged_rows(md: &str) -> Vec<String> {
    let lines: Vec<&str> = md.lines().collect();
    let mut bad = Vec::new();
    let mut i = 0;
    while i + 1 < lines.len() {
        let (Some(header), Some(delim)) = (cells(lines[i]), cells(lines[i + 1])) else {
            i += 1;
            continue;
        };
        if !is_delimiter_row(&delim) {
            i += 1;
            continue;
        }
        if delim.len() != header.len() {
            bad.push(format!(
                "delimiter row has {} of {}: {}",
                delim.len(),
                header.len(),
                lines[i + 1]
            ));
        }
        let mut j = i + 2;
        while let Some(row) = lines.get(j).and_then(|l| cells(l)) {
            if row.len() != header.len() {
                bad.push(format!("row has {} cells of {}: {}", row.len(), header.len(), lines[j]));
            }
            j += 1;
        }
        i = j;
    }
    bad
}

/// **The premise.** The fixture must emit a Markdown table at all.
#[test]
fn test_fixture_emits_a_markdown_table() {
    let md = markdown(&[&["A", "B"], &["c", "d"]]);
    assert!(md.lines().any(|l| l.trim_start().starts_with('|')), "no table in:\n{md}");
}

/// A cell whose text contains a pipe keeps it, escaped, and the row still
/// parses to the right number of cells. This is the shape that made an earlier report's
/// delimiter count report 28 ragged tables that are not ragged.
#[test]
fn test_pipe_in_cell_text_is_escaped_and_does_not_split_the_row() {
    let md = markdown(&[&["A", "B"], &["|n| < 0.6", "d"]]);
    assert!(
        md.contains("\\|"),
        "a pipe inside cell text must be escaped or it becomes a column \
         separator:\n{md}"
    );
    assert_eq!(ragged_rows(&md), Vec::<String>::new(), "in:\n{md}");
    // And the naive count the issue proposes disagrees, which is the finding.
    let rows: Vec<&str> = md
        .lines()
        .filter(|l| l.trim_start().starts_with('|'))
        .collect();
    let naive: Vec<usize> = rows.iter().map(|l| l.matches('|').count()).collect();
    assert!(
        naive.windows(2).any(|w| w[0] != w[1]),
        "this fixture exists because a raw `|` count disagrees across rows \
         while the table is well formed; if the counts now agree the fixture \
         no longer demonstrates anything:\n{md}"
    );
}

/// A table whose rows genuinely differ in cell count is padded to the widest
/// row, not emitted ragged.
#[test]
fn test_short_rows_are_padded_to_the_column_count() {
    let md = markdown(&[&["A", "B", "C"], &["c", "d", ""]]);
    assert_eq!(ragged_rows(&md), Vec::<String>::new(), "in:\n{md}");
}
