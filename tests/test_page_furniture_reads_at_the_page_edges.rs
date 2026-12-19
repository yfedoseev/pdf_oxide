//! A page's running head is read before its body and its running foot
//! after it, however the body's columns are read; and two blocks set side
//! by side at the head of a page are each read whole, the left one first,
//! on every surface.
//!
//! Page furniture (ISO 32000-1:2008 §14.8.2.2.2: pagination artifacts) has
//! its place at the page's edge, not wherever its runs fall among the body's
//! columns. A block of three small lines beside a large title, their tops
//! level with the title's, are a block of their own: read row by row across
//! both, the first small line, whose baseline is above the title's, came out
//! before the title.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf(pages: &[String], media: (u32, u32)) -> Vec<u8> {
    let n = pages.len();
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {n} >>",
            (0..n)
                .map(|i| format!("{} 0 R", 5 + 2 * i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    for (i, content) in pages.iter().enumerate() {
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] /Contents {} 0 R \
             /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>",
            media.0,
            media.1,
            6 + 2 * i
        ));
        objects.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1));
    }
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let size = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// Two columns of twenty lines, a running head across the top and a running
/// foot under the left column; `declared` marks both as pagination.
fn two_column_page(i: usize, declared: bool) -> String {
    let (h0, f0, end) = if declared {
        (
            "/Artifact << /Type /Pagination /Subtype /Header >> BDC ",
            "/Artifact << /Type /Pagination /Subtype /Footer >> BDC ",
            " EMC",
        )
    } else {
        ("", "", "")
    };
    let mut c = format!("{h0}BT /F1 9 Tf 72 750 Td (Quarterly Ledger Review) Tj ET{end} ");
    for k in 0..20 {
        let y = 700 - k * 14;
        c += &format!("BT /F1 10 Tf 72 {y} Td (Left column line {k} on page {i}) Tj ET ");
        c += &format!("BT /F1 10 Tf 330 {y} Td (Right column line {k} on page {i}) Tj ET ");
    }
    c += &format!("{f0}BT /F1 8 Tf 72 40 Td (Form issued for review only) Tj ET{end}");
    c
}

fn position(out: &str, needle: &str) -> usize {
    out.find(needle)
        .unwrap_or_else(|| panic!("{needle:?} missing from:\n{out}"))
}

#[test]
fn test_a_running_head_reads_first_and_a_running_foot_last_around_two_columns() {
    for declared in [true, false] {
        let pages: Vec<String> = (0..4).map(|i| two_column_page(i, declared)).collect();
        let doc = PdfDocument::from_bytes(pdf(&pages, (612, 792))).expect("open");
        for page in 1..4 {
            let surfaces = [
                ("text", doc.extract_text(page).expect("text")),
                (
                    "md",
                    doc.to_markdown(page, &ConversionOptions::default())
                        .expect("md"),
                ),
                (
                    "html",
                    doc.to_html(page, &ConversionOptions::default())
                        .expect("html"),
                ),
            ];
            for (surface, out) in &surfaces {
                let head = position(out, "Quarterly Ledger Review");
                let foot = position(out, "Form issued for review only");
                let first = position(out, "Left column line 0 ");
                let last = position(out, &format!("Right column line 19 on page {page}"));
                assert!(
                    head < first,
                    "{surface}, declared {declared}: the head is read first:\n{out}"
                );
                assert!(
                    foot > last,
                    "{surface}, declared {declared}: the foot is read last:\n{out}"
                );
            }
        }
    }
}

#[test]
fn test_a_title_and_a_block_of_small_lines_beside_it_are_read_block_by_block() {
    // A4, a bold face. The title is set at twice the small lines' size;
    // the first small line's baseline is above the title's, the second's
    // below it.
    let page = "BT /F2 20 Tf 50 822 Td (Title in a large face) Tj ET \
                BT /F2 10 Tf 450 826 Td (first small line) Tj ET \
                BT /F2 10 Tf 450 817 Td (second small line) Tj ET \
                BT /F2 10 Tf 450 808 Td (third small line) Tj ET"
        .to_string();
    let doc = PdfDocument::from_bytes(pdf(&[page], (595, 842))).expect("open");
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        (
            "plain",
            doc.to_plain_text(0, &ConversionOptions::default())
                .expect("plain"),
        ),
        (
            "md",
            doc.to_markdown(0, &ConversionOptions::default())
                .expect("md"),
        ),
        ("html", doc.to_html(0, &ConversionOptions::default()).expect("html")),
    ];
    for (surface, out) in &surfaces {
        let title = position(out, "large face");
        let first = position(out, "first small line");
        let second = position(out, "second small line");
        let third = position(out, "third small line");
        assert!(
            title < first && first < second && second < third,
            "{surface}: the title, then the small lines in order:\n{out}"
        );
    }
}

#[test]
fn test_a_table_of_rows_set_at_tight_leading_keeps_its_rows() {
    // Labels and values a wide gap apart, rows 1.2 em apart: every row's
    // two runs share a baseline, and the rows read in order.
    let mut page = String::new();
    for (k, y) in [700, 688, 676].iter().enumerate() {
        page += &format!("BT /F1 10 Tf 72 {y} Td (Label row {k}) Tj ET ");
        page += &format!("BT /F1 10 Tf 330 {y} Td (Value row {k}) Tj ET ");
    }
    page += "BT /F1 10 Tf 72 500 Td (A closing line of the page.) Tj ET";
    let doc = PdfDocument::from_bytes(pdf(&[page], (612, 792))).expect("open");
    let surfaces = [
        ("text", doc.extract_text(0).expect("text")),
        (
            "md",
            doc.to_markdown(0, &ConversionOptions::default())
                .expect("md"),
        ),
        ("html", doc.to_html(0, &ConversionOptions::default()).expect("html")),
    ];
    for (surface, out) in &surfaces {
        let row0 = position(out, "Value row 0");
        let row1 = position(out, "Label row 1");
        assert!(row0 < row1, "{surface}: the first row reads before the second:\n{out}");
    }
}

#[test]
fn test_a_form_box_of_stacked_labels_beside_another_label_reads_as_before() {
    // A form's box holds a label over its translation, both in 7 pt, and a
    // second box's label stands across a wide gap at the first line's
    // height: a layout of one size, read by its rows as it always was.
    let page = "BT /F1 7 Tf 50 700 Td (Account label) Tj ET \
                BT /F1 7 Tf 300 698 Td (Branch label) Tj ET \
                BT /F1 7 Tf 50 692 Td (Second language label) Tj ET \
                BT /F1 10 Tf 50 500 Td (A closing line of the page.) Tj ET"
        .to_string();
    let doc = PdfDocument::from_bytes(pdf(&[page], (612, 792))).expect("open");
    for (surface, out) in [
        (
            "md",
            doc.to_markdown(0, &ConversionOptions::default())
                .expect("md"),
        ),
        ("html", doc.to_html(0, &ConversionOptions::default()).expect("html")),
    ] {
        let account = position(&out, "Account label");
        let branch = position(&out, "Branch label");
        let second = position(&out, "Second language label");
        assert!(
            account < branch && branch < second,
            "{surface}: the first row, then the second:\n{out}"
        );
    }
}
