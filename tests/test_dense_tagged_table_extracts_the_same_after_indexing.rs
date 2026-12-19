//! A dense tagged table extracts identically however cell assembly finds its
//! blocks.
//!
//! `extract_cell` answered "which blocks belong to this MCID?" by
//! scanning every text block on the page, once per MCID the cell owns. Work per
//! cell was (MCIDs it owns) × (blocks on the page), and summed over a table
//! covering the page the MCID count approaches the block count — so assembly was
//! **quadratic in page content, and the pages holding the most table content
//! paid the most**. A `MCID → blocks` index, built once per page, makes it
//! linear.
//!
//! The issue is emphatic that this is not a correctness change: *"This is not a
//! regression. The scan predates the recent table work. Filing it separately so
//! the fix stays independent of the correctness changes in flight."* So the
//! test that matters is the one that says nothing moved.
//!
//! **What could have moved, and is asserted here.** The scan walked the page
//! forwards and `break`ed at the first block whose `/MCID` matched, so a cell
//! took the *first* such block and ignored any others. The index preserves page
//! order per MCID and the lookup takes the first entry, so "first" is the same
//! block — but only because the order is preserved, which is exactly the kind of
//! thing a `HashMap` rewrite loses by accident. The two-blocks-per-MCID case
//! below is the one that would catch it.

use pdf_oxide::PdfDocument;

/// A tagged table of `rows` × `cols`, one marked-content run per cell, plus
/// `extra` untagged runs to make the page dense — the shape that made both
/// factors of the old product large at once.
fn tagged_table_pdf(rows: usize, cols: usize, extra: usize, duplicate_mcids: bool) -> Vec<u8> {
    let mut content = String::new();
    let mut mcid = 0usize;
    for r in 0..rows {
        for c in 0..cols {
            let y = 700 - (r as i32) * 20;
            let x = 60 + (c as i32) * 90;
            content.push_str(&format!(
                "/P <</MCID {mcid}>> BDC BT /F1 10 Tf {x} {y} Td (r{r}c{c}) Tj ET EMC\n"
            ));
            if duplicate_mcids {
                // A second run carrying the same /MCID, to the right of the
                // first. The scan took the first and stopped; the index must
                // too, or this cell reads "SECOND" instead.
                content.push_str(&format!(
                    "/P <</MCID {mcid}>> BDC BT /F1 10 Tf {} {y} Td (SECOND) Tj ET EMC\n",
                    x + 40
                ));
            }
            mcid += 1;
        }
    }
    for i in 0..extra {
        let y = 300 - (i as i32) * 6;
        content.push_str(&format!("BT /F1 8 Tf 60 {y} Td (filler{i}) Tj ET\n"));
    }
    let content = content.into_bytes();

    // The structure tree: Table → TR* → TD*, each TD owning one MCID.
    let mut cells_objs = String::new();
    let mut next_obj = 7usize;
    let mut row_refs = Vec::new();
    let mut mcid = 0usize;
    for _r in 0..rows {
        let mut cell_refs = Vec::new();
        for _c in 0..cols {
            cells_objs.push_str(&format!(
                "{next_obj} 0 obj\n<< /Type /StructElem /S /TD /K {mcid} /Pg 3 0 R >>\nendobj\n"
            ));
            cell_refs.push(format!("{next_obj} 0 R"));
            next_obj += 1;
            mcid += 1;
        }
        cells_objs.push_str(&format!(
            "{next_obj} 0 obj\n<< /Type /StructElem /S /TR /K [{}] >>\nendobj\n",
            cell_refs.join(" ")
        ));
        row_refs.push(format!("{next_obj} 0 R"));
        next_obj += 1;
    }
    cells_objs.push_str(&format!(
        "{next_obj} 0 obj\n<< /Type /StructElem /S /Table /K [{}] >>\nendobj\n",
        row_refs.join(" ")
    ));
    let table_ref = next_obj;
    next_obj += 1;

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offs: Vec<usize> = vec![0; next_obj + 1];
    let put = |pdf: &mut Vec<u8>, offs: &mut Vec<usize>, id: usize, body: &[u8]| {
        offs[id] = pdf.len();
        pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    put(
        &mut pdf,
        &mut offs,
        1,
        b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R >>",
    );
    put(&mut pdf, &mut offs, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(
        &mut pdf,
        &mut offs,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    offs[4] = pdf.len();
    pdf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    pdf.extend_from_slice(&content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    put(
        &mut pdf,
        &mut offs,
        5,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    );
    put(
        &mut pdf,
        &mut offs,
        6,
        format!("<< /Type /StructTreeRoot /K [{table_ref} 0 R] >>").as_bytes(),
    );

    // The generated struct elements, whose offsets we recorded as we wrote them.
    for chunk in cells_objs.split_inclusive("endobj\n") {
        if chunk.trim().is_empty() {
            continue;
        }
        let id: usize = chunk
            .split_whitespace()
            .next()
            .and_then(|s| s.parse().ok())
            .expect("object id");
        offs[id] = pdf.len();
        pdf.extend_from_slice(chunk.as_bytes());
    }

    let xref = pdf.len();
    let n = next_obj;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for id in 1..n {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", offs[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn markdown_of(rows: usize, cols: usize, extra: usize, dup: bool) -> String {
    let doc =
        PdfDocument::from_bytes(tagged_table_pdf(rows, cols, extra, dup)).expect("fixture parses");
    doc.to_markdown(0, &pdf_oxide::converters::ConversionOptions::default())
        .expect("markdown")
}

#[test]
fn test_fixture_really_produces_a_table() {
    // The premise. Everything below compares outputs; if the fixture produced
    // no table the comparisons would hold vacuously.
    let md = markdown_of(3, 3, 0, false);
    assert!(md.contains("r0c0"), "the first cell's text must appear: {md}");
    assert!(md.contains("r2c2"), "and the last cell's: {md}");
}

#[test]
fn test_page_density_does_not_change_the_table() {
    // The property an earlier report is about, stated as output rather than as timing: the
    // untagged filler runs are what made the old scan's second factor large,
    // and they must have no effect on what the table says.
    let sparse = markdown_of(3, 3, 0, false);
    let dense = markdown_of(3, 3, 400, false);
    for cell in ["r0c0", "r1c1", "r2c2"] {
        assert!(dense.contains(cell), "{cell} missing under 400 filler runs");
    }
    // The table rows themselves are identical; the filler adds prose around
    // them, so compare the table lines only.
    let table_lines = |s: &str| -> Vec<String> {
        s.lines()
            .filter(|l| l.contains("r0c") || l.contains("r1c") || l.contains("r2c"))
            .map(|l| l.to_string())
            .collect()
    };
    assert_eq!(
        table_lines(&sparse),
        table_lines(&dense),
        "the table must not depend on how much unrelated content shares the page"
    );
}

#[test]
fn test_cell_takes_the_first_block_of_its_mcid_not_the_last() {
    // The case a `HashMap` rewrite loses by accident. Two runs carry each
    // /MCID; the scan walked the page forwards and stopped at the first, so
    // every cell reads `rNcM` and not `SECOND`. The index preserves that order
    // per MCID — if it did not, or if the lookup took the last entry, this
    // reads "SECOND" throughout.
    let md = markdown_of(2, 2, 0, true);
    let table: Vec<&str> = md.lines().filter(|l| l.starts_with('|')).collect();
    assert!(!table.is_empty(), "the fixture must still produce a table: {md}");
    for line in &table {
        assert!(
            !line.contains("SECOND"),
            "a later run sharing the same /MCID must not replace the first in a \
             cell: {line:?}\n(full output: {md})"
        );
    }
    assert!(
        table.iter().any(|l| l.contains("r0c0")),
        "and the first run is what the cell reads: {md}"
    );

    // The duplicate runs are real content and appear in the body prose — this
    // test is about which of them a *cell* takes, not about suppressing them.
    assert!(
        md.contains("SECOND"),
        "the second run is still page content and must not vanish: {md}"
    );
}
