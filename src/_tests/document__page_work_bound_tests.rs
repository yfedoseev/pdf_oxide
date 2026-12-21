use super::*;

/// One page of `content`, with Helvetica as `/F1`.
fn one_page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// Two columns of `lines` lines each.
fn two_columns(lines: usize) -> String {
    let mut content = String::new();
    for line in 0..lines {
        for (column, x) in [72, 320].into_iter().enumerate() {
            let y = 720 - 13 * line;
            content.push_str(&format!(
                "BT /F1 10 Tf {x} {y} Td (Column {column} line {line} of the running text) Tj ET\n"
            ));
        }
    }
    content
}

/// Whether a table cuts a line of text is asked, for each of its cells,
/// of the page's runs on that cell's row band only: a long table on a
/// page of many lines visits a few runs per cell, not every run.
#[test]
fn test_a_long_table_asks_each_cell_only_of_the_runs_on_its_row() {
    use crate::structure::{Table, TableCell, TableRow};
    let run = |text: &str, x: f32, y: f32| TextSpan {
        text: text.to_string(),
        bbox: crate::geometry::Rect::new(x, y, 40.0, 8.0),
        font_size: 8.0,
        ..TextSpan::default()
    };
    let mut spans = Vec::new();
    let mut rows = Vec::new();
    for k in 0..120 {
        let y = 900.0 - 7.0 * k as f32;
        let cells: Vec<TableCell> = [200.0, 300.0]
            .iter()
            .map(|&x| {
                let s = run("cell", x, y);
                spans.push(s.clone());
                let mut c = TableCell::new("cell".to_string(), false);
                c.spans = vec![s];
                c
            })
            .collect();
        rows.push(TableRow {
            cells,
            is_header: false,
        });
        spans.push(run("margin", 20.0, y));
    }
    let table = Table {
        rows,
        has_header: false,
        col_count: 2,
        bbox: Some(crate::geometry::Rect::new(195.0, 60.0, 150.0, 850.0)),
        tagged: None,
    };
    let before = BAND_RUN_VISITS.with(|n| n.get());
    assert!(!PdfDocument::table_cuts_a_text_line(&table, &spans));
    let visits = BAND_RUN_VISITS.with(|n| n.get()) - before;
    // 240 cells, three runs on each row band.
    assert!(visits <= 240 * 6, "{visits} run visits for 240 cells");
}

/// A page with no text that fills a box in an ICC-based colour space:
/// reading its text looks at its paths to say why it has none, and the
/// paths' colour space is set up from the profile's dictionary, which
/// says how many components it takes. The profile's data is not read,
/// nor kept.
#[test]
fn test_a_box_filled_in_an_icc_space_reads_no_profile_data() {
    let content = "/CS0 cs 0.2 0.4 0.6 sc 10 10 100 100 re f";
    let profile = vec![b'0'; 200_000];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /ColorSpace << /CS0 [/ICCBased 5 0 R] >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut stream = format!("<< /N 3 /Length {} >>\nstream\n", profile.len()).into_bytes();
    stream.extend_from_slice(&profile);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let text = doc.extract_text(0).expect("text");
    assert!(text.trim().is_empty(), "{text:?}");
    let profile_ref = ObjectRef::new(5, 0);
    assert!(
        doc.object_cache
            .lock_or_recover()
            .get(&profile_ref)
            .is_none(),
        "the profile stream was loaded"
    );
}

/// A page that fills many boxes in one ICC-based space reads the
/// profile's dictionary once: each path's colour space is set up from it,
/// and a page of a few hundred paths read the file's object head again
/// for each.
#[test]
fn test_boxes_filled_in_one_icc_space_read_the_profile_dictionary_once() {
    let mut content = String::from("/CS0 cs 0.2 0.4 0.6 sc\n");
    for k in 0..200 {
        content.push_str(&format!("{} {} 4 4 re f\n", 10 + (k % 20) * 5, 10 + (k / 20) * 5));
    }
    let profile = vec![b'0'; 2_000];
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /ColorSpace << /CS0 [/ICCBased 5 0 R] >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut stream = format!("<< /N 3 /Length {} >>\nstream\n", profile.len()).into_bytes();
    stream.extend_from_slice(&profile);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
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
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let text = doc.extract_text(0).expect("text");
    assert!(text.trim().is_empty(), "{text:?}");
    let reads = doc
        .profile_head_reads
        .load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(reads, 1, "profile dictionary reads");
}

/// The whitespace search behind a two-column page's Markdown reads each
/// obstacle a candidate holds twice: once for the pivot, once to hand it
/// to the pieces it reaches into.
#[test]
fn test_markdown_of_two_columns_reads_each_obstacle_of_a_candidate_twice() {
    let doc = PdfDocument::from_bytes(one_page(&two_columns(40))).expect("opens");
    let (reads, held) = crate::layout::whitespace_cover::obstacle_reads_and_held();
    let md = doc
        .to_markdown(0, &crate::converters::ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("Column 1 line 39"), "{md}");
    let (reads_after, held_after) = crate::layout::whitespace_cover::obstacle_reads_and_held();
    let (reads, held) = (reads_after - reads, held_after - held);
    assert!(held > 0, "the page's separators are searched for");
    assert!(reads <= 2 * held, "{reads} reads of {held} obstacles held");
}

/// A page of filled boxes standing between many column rules, with a
/// few lines of text: whether each box is a highlight set in from the
/// rules is asked of the rules through their index, so the rules
/// visited grow with the boxes and the rules, not with their product.
#[test]
fn test_boxes_between_many_column_rules_visit_the_rules_a_bounded_number_of_times() {
    const RULES: usize = 160;
    const BOXES: usize = 160;
    let mut content = String::from("0.5 w\n");
    for k in 0..RULES {
        let x = 40 + 3 * k;
        content.push_str(&format!("{x} 80 m {x} 760 l S\n"));
    }
    for k in 0..BOXES {
        let (x, y) = (60 + (k % 8) * 50, 100 + (k / 8) * 30);
        content.push_str(&format!("0.9 g {x} {y} 20 12 re f\n"));
    }
    for line in 0..6 {
        let y = 60 - 8 * line;
        content.push_str(&format!("0 g BT /F1 6 Tf 72 {y} Td (Note line {line}) Tj ET\n"));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("opens");
    use crate::structure::spatial_table_detector::{edge_extractions, rule_visits};
    let (visits_before, extractions_before) = (rule_visits(), edge_extractions());
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Note line 5"), "{text}");
    let visits = rule_visits() - visits_before;
    let extractions = edge_extractions() - extractions_before;
    assert!(visits > 0, "the boxes are asked of the rules");
    // Each edge extraction asks of each box and rule a few times the
    // depth of the index; their product is 25,600 per extraction.
    let bound = 40 * (RULES + BOXES);
    assert!(
        visits <= bound * extractions.max(1),
        "{visits} rule visits over {extractions} edge extractions"
    );
}
