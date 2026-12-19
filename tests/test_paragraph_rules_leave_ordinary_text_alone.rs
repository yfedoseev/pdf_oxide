//! The paragraph rules for wide pitch, indents and short titles leave ordinary
//! text as it was: a hanging indent, a line of runs, and a scan's pitch.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn blocks(s: &str) -> Vec<String> {
    s.split("\n\n")
        .map(|b| b.trim().to_string())
        .filter(|b| !b.is_empty())
        .collect()
}

#[test]
fn test_a_hanging_indent_keeps_each_entry_whole() {
    // Six entries of two lines at a normal 12 pt pitch: the first line at the
    // margin ends mid-sentence, the second is indented 18 pt.
    let mut content = String::new();
    let mut y = 700.0;
    for k in 0..6 {
        content.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 72 {y} Tm (Entry {k} of the reference list by an author in the Journal of) Tj ET "
        ));
        y -= 12.0;
        content.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 90 {y} Tm (Tests and Samples {k}, volume 3.) Tj ET "
        ));
        y -= 12.0;
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    for text in [
        doc.to_markdown(0, &Default::default()).unwrap(),
        doc.to_plain_text(0, &Default::default()).unwrap(),
    ] {
        for k in 0..6 {
            let entry = blocks(&text)
                .into_iter()
                .find(|b| b.contains(&format!("Entry {k} ")))
                .unwrap_or_else(|| panic!("entry {k} missing: {text:?}"));
            assert!(entry.contains(&format!("Samples {k}")), "entry {k} was split: {text:?}");
        }
    }
}

#[test]
fn test_a_short_line_of_runs_with_a_number_is_not_split() {
    // `Figure` and `3.1 Results` are two runs of one short line, after a gap.
    let mut content = String::new();
    for k in 0..6 {
        content.push_str(&format!(
            "BT /F1 10 Tf 1 0 0 1 72 {} Tm (An ordinary line of running text that fills the measure of the page {k}.) Tj ET ",
            720.0 - 12.0 * k as f32
        ));
    }
    content.push_str("BT /F1 10 Tf 1 0 0 1 72 600 Tm (Figure) Tj ET ");
    content.push_str("BT /F1 10 Tf 1 0 0 1 110 600 Tm (3.1 Results) Tj ET ");
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(
        md.contains("Figure 3.1 Results") || md.contains("Figure3.1"),
        "the line was split: {md:?}"
    );
}

#[test]
fn test_a_scan_text_layer_at_a_wide_pitch_is_one_paragraph() {
    // 7.6 pt text on 12.3 pt lines: 1.62 sizes, over the old limit.
    let mut content = String::new();
    for k in 0..8 {
        content.push_str(&format!(
            "BT /F1 7.6 Tf 1 0 0 1 72 {} Tm (the words of line {k} run on across the whole of the measure of this page) Tj ET ",
            700.0 - 12.3 * k as f32
        ));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert_eq!(blocks(&md).len(), 1, "a scan's lines were split into paragraphs: {md:?}");
}

#[test]
fn test_one_line_items_spaced_alike_stay_separate() {
    // Single-line items of unequal length at 2.5 sizes apart: the spacing of
    // the items is no line pitch, and each stays a paragraph of its own.
    let items = [
        "Dear Sir,",
        "Thank you for your letter of the third of the month.",
        "Yours faithfully,",
        "A. Writer",
        "Enclosure: one page of notes on the matter in question for the file",
        "cc: file",
    ];
    let mut content = String::new();
    for (k, item) in items.iter().enumerate() {
        content.push_str(&format!(
            "BT /F1 12 Tf 1 0 0 1 72 {} Tm ({item}) Tj ET ",
            700.0 - 30.0 * k as f32
        ));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert_eq!(blocks(&md).len(), items.len(), "items were merged: {md:?}");
}

#[test]
fn test_small_text_keeps_its_paragraph_gaps_on_a_page_of_ordinary_pitch() {
    // A 12 pt body at a 14.4 pt pitch, and a block of 8 pt notes below whose
    // paragraphs are 13 pt apart (a 9.6 pt pitch and some space): the page's
    // pitch is no measure for the smaller text.
    let mut content = String::new();
    for k in 0..8 {
        content.push_str(&format!(
            "BT /F1 12 Tf 1 0 0 1 72 {} Tm (An ordinary body line of running text that fills the measure of this page {k}) Tj ET ",
            720.0 - 14.4 * k as f32
        ));
    }
    let notes = [
        "First note about the matter, set small.",
        "Second note about the matter, set small.",
        "Third note about the matter, set small.",
    ];
    for (k, note) in notes.iter().enumerate() {
        content.push_str(&format!(
            "BT /F1 8 Tf 1 0 0 1 72 {} Tm ({note}) Tj ET ",
            500.0 - 13.0 * k as f32
        ));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    for note in notes {
        let block = blocks(&md)
            .into_iter()
            .find(|b| b.contains(note))
            .expect("note");
        assert_eq!(block, note, "notes were merged: {md:?}");
    }
}

#[test]
#[ignore = "open: on a page of two text columns aligned row by row the gutter keeps every row out of the paragraph pitch, so double-spaced column lines are read as paragraphs"]
fn test_a_wrapped_column_beside_a_shorter_one_stays_one_paragraph() {
    // Two double-spaced columns: the left one's wrapped lines end well short
    // of the page's right edge, which only the right column reaches.
    let mut content = String::new();
    for k in 0..10 {
        let y = 700.0 - 24.0 * k as f32;
        content.push_str(&format!(
            "BT /F1 12 Tf 1 0 0 1 72 {y} Tm (left column line {k} of one running paragraph) Tj ET "
        ));
        content.push_str(&format!(
            "BT /F1 12 Tf 1 0 0 1 330 {y} Tm (right column line {k} runs on to the edge of the page ok) Tj ET "
        ));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let left_blocks = blocks(&md)
        .into_iter()
        .filter(|b| b.contains("left column"))
        .count();
    assert!(
        left_blocks <= 2,
        "the left column was cut into {left_blocks} paragraphs: {md:?}"
    );
}

#[test]
fn test_a_label_and_its_value_set_in_on_a_widely_spaced_page_are_two_paragraphs() {
    // A résumé at a wide pitch: a short label at the margin, its value on the
    // next line set in six sizes, then another label and value.
    let rows = [
        (72, "Languages"),
        (140, "English reading and writing, speaking and listening"),
        (72, "Skills"),
        (140, "Working with the English language for twelve months"),
        (72, "Experience"),
        (140, "Three years of work with samples of every kind of test material"),
    ];
    let mut content = String::new();
    for (k, (x, line)) in rows.iter().enumerate() {
        let y = 700 - 28 * k as i32;
        content.push_str(&format!("BT /F1 10.5 Tf 1 0 0 1 {x} {y} Tm ({line}) Tj ET "));
    }
    let doc = PdfDocument::from_bytes(one_page(&content)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert!(
        !md.contains("Languages English") && !md.contains("LanguagesEnglish"),
        "a label ran into its value: {md:?}"
    );
}
