//! An element of a page is removed, or its text replaced, by redacting where
//! it is drawn. The box of a run of text is measured along the run (ISO
//! 32000-1:2008 §9.4.4), and the run may be drawn at any angle, on a page that
//! is shown turned (`/Rotate`, §7.7.3.3).

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;

/// A page of three lines under the text matrix `matrix`, 24 apart.
fn lines(rotate: u32, matrix: [f32; 6]) -> Vec<u8> {
    let [a, b, c, d, e, f] = matrix;
    let content = format!(
        "BT /F1 12 Tf {a} {b} {c} {d} {e} {f} Tm (Account statement) Tj \
         0 -24 Td (Account SECRET-7731) Tj 0 -24 Td (Thank you) Tj ET"
    );
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Rotate {rotate} /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
    );
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.into_bytes()),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

/// The words of page 0, in any order.
fn words(pdf: Vec<u8>) -> Vec<String> {
    let text = PdfDocument::from_bytes(pdf)
        .expect("open")
        .extract_text(0)
        .expect("text");
    let mut words: Vec<String> = text.split_whitespace().map(String::from).collect();
    words.sort();
    words
}

fn turned_pages() -> Vec<(u32, [f32; 6])> {
    let upright = [1.0, 0.0, 0.0, 1.0, 200.0, 500.0];
    let up = [0.0, 1.0, -1.0, 0.0, 200.0, 300.0];
    let down = [0.0, -1.0, 1.0, 0.0, 200.0, 500.0];
    let over = [-1.0, 0.0, 0.0, -1.0, 400.0, 500.0];
    let leaning = [0.8, 0.6, -0.6, 0.8, 200.0, 300.0];
    [0, 90, 180, 270]
        .into_iter()
        .flat_map(|rotate| [upright, up, down, over, leaning].map(|matrix| (rotate, matrix)))
        .collect()
}

#[test]
fn test_removed_text_is_gone_and_its_neighbours_stay() {
    for (rotate, matrix) in turned_pages() {
        let mut editor = DocumentEditor::from_bytes(lines(rotate, matrix)).expect("open");
        editor
            .edit_page(0, |page| {
                let line = page.find_text_containing("SECRET").remove(0);
                assert!(page.remove_element(line.id()));
                Ok(())
            })
            .expect("edit");
        assert_eq!(
            words(editor.save_to_bytes().expect("save")),
            ["Account", "Thank", "statement", "you"],
            "/Rotate {rotate}, {matrix:?}"
        );
    }
}

/// The new text is drawn where the old was, the same way up.
#[test]
fn test_replaced_text_stands_where_it_stood() {
    for (rotate, matrix) in turned_pages() {
        let place = |pdf: &[u8], text: &str| {
            let document = PdfDocument::from_bytes(pdf.to_vec()).expect("open");
            let spans = document.extract_spans(0).expect("spans");
            let span = spans.iter().find(|s| s.text == text).expect("the line");
            let b = span.bbox;
            (
                [b.x, b.y].map(|n| (n * 10.0).round() as i32),
                span.rotation_degrees.round() as i32,
            )
        };
        let before = lines(rotate, matrix);
        let mut editor = DocumentEditor::from_bytes(before.clone()).expect("open");
        editor
            .edit_page(0, |page| {
                let line = page.find_text_containing("SECRET").remove(0);
                page.set_text(line.id(), "Account number-7731")
            })
            .expect("edit");
        let after = editor.save_to_bytes().expect("save");
        let case = format!("/Rotate {rotate}, {matrix:?}");
        assert_eq!(
            words(after.clone()),
            [
                "Account",
                "Account",
                "Thank",
                "number-7731",
                "statement",
                "you"
            ],
            "{case}"
        );
        // The box of a line on a turned page starts where the line ends.
        if rotate == 0 {
            assert_eq!(
                place(&after, "Account number-7731"),
                place(&before, "Account SECRET-7731"),
                "{case}"
            );
        }
    }
}

/// A page shown with a half turn may have upright text beside text drawn upside
/// down for it. Each is replaced the way up it was, where it was.
#[test]
fn test_replaced_text_of_a_half_turned_page_keeps_its_own_way_up() {
    let content = "BT /F1 12 Tf 1 0 0 1 100 300 Tm (Upright one) Tj \
                   -1 0 0 -1 500 500 Tm (Turned one) Tj \
                   -1 0 0 -1 500 540 Tm (Turned two lines of text) Tj ET";
    let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Rotate 180 \
                /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>";
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, page.as_bytes().to_vec()),
        (4, 0, stream_body("", content.as_bytes())),
        (5, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ]);
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .edit_page(0, |page| {
            for (old, new) in [("Upright one", "Plain"), ("Turned one", "Over")] {
                let line = page.find_text_containing(old).remove(0);
                page.set_text(line.id(), new)?;
            }
            Ok(())
        })
        .expect("edit");

    // Where each line starts, and its angle, on the same page not shown turned.
    editor.set_page_rotation(0, 0).expect("rotate");
    let document = PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("open");
    let mut lines: Vec<(String, [i32; 3])> = document
        .extract_spans(0)
        .expect("spans")
        .into_iter()
        .map(|s| (s.text, [s.bbox.x, s.bbox.y, s.rotation_degrees].map(|n| n.round() as i32)))
        .collect();
    lines.sort();
    assert_eq!(
        lines,
        [
            ("Over".to_string(), [500, 500, 180]),
            ("Plain".to_string(), [100, 300, 0]),
            ("Turned two lines of text".to_string(), [500, 540, 180]),
        ]
    );
}
