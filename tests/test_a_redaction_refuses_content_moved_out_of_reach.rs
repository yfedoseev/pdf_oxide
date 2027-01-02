//! Coordinates are single precision numbers here, and need not be in other readers (ISO
//! 32000-1:2008, Annex C). A move of 10¹⁰ and back loses the smaller moves between them: a
//! redaction would look for what is drawn then in another place than a reader shows it at.

mod common;

use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::redaction::RedactionOptions;

const REFUSED: &str = "Unsupported feature: the content moves so far away and back that where it \
                       then draws cannot be told; redaction is refused rather than risk leaving \
                       content";

/// The text of a page of `content` from which `region` was redacted.
fn redacted(content: &str, region: [f32; 4]) -> Result<String, String> {
    let pdf = common::sized_page(content, (612.0, 792.0), "", "", &[]);
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open");
    editor
        .add_redaction(0, region, None)
        .and_then(|()| editor.apply_redactions_destructive(RedactionOptions::default()))
        .map_err(|e| e.to_string())?;
    let saved = editor.save_to_bytes().expect("save");
    let text = PdfDocument::from_bytes(saved)
        .and_then(|document| document.extract_text(0))
        .expect("text");
    Ok(text.trim().to_string())
}

/// Text whose place on the page, where the region is, is lost in single precision.
#[test]
fn test_text_moved_far_away_and_back_is_refused() {
    let many = |by: &str, times: usize| format!("[{by}] TJ ").repeat(times);
    let along = format!(
        "BT /F1 12 Tf -2780 300 Td {}{}{}(S) Tj ET",
        many("-100000000", 250),
        many("-400", 600),
        many("100000000", 250)
    );
    let small_steps = format!(
        "1 0 0 1 1000000 0 cm {}1 0 0 1 -1000000 0 cm BT /F1 12 Tf 0 300 Td (S) Tj ET",
        "1 0 0 1 0.03 0 cm ".repeat(5_000)
    );
    let rounded = format!(
        "{}BT /F1 12 Tf 0 300 Td (S) Tj ET",
        "1 0 0 1 10000000.4 0 cm 1 0 0 1 -10000000 0 cm ".repeat(500)
    );
    let scale = |by: &str| format!("{by} 0 0 {by} 0 0 cm ");
    let tiny = scale(&format!("0.{}1", "0".repeat(29)));
    let huge = scale(&format!("1{}.0", "0".repeat(30)));
    for content in [
        "1 0 0 1 10000000000 0 cm 1 0 0 1 200 0 cm 1 0 0 1 -10000000000 0 cm \
         BT /F1 12 Tf 0 300 Td (S) Tj ET",
        "BT /F1 12 Tf 10000000000 300 Td 200 0 Td -10000000000 0 Td (S) Tj ET",
        "BT /F1 12 Tf 1 0 0 1 100 -10000000000 Tm 0 300 Td 10000000000 Ts (S) Tj ET",
        "BT /F1 10 Tf 1 0 0 1 10000000000 300 Tm 200 0 Td [1000000000000 (S)] TJ ET",
        "1 0 100000000 1 0 0 cm 1 0 0.3 1 0 0 cm 1 0 -100000000 1 0 0 cm \
         BT /F1 12 Tf 0 300 Td (S) Tj ET",
        // A fraction that single precision does not hold.
        &rounded,
        &format!(
            "1 0 0 1 -16777215 0 cm {}1 0 0 1 16777215 0 cm BT /F1 12 Tf -540 300 Td (S) Tj ET",
            "1.00000005 0 0 1 0 0 cm ".repeat(1_000)
        ),
        // A scale that it does not hold.
        &format!(
            "{tiny}{tiny}{huge}{huge}{huge}{huge}1 0 0 1 1.1 0 cm 1 0 0 1 -1.1 0 cm {tiny}{tiny}\
             BT /F1 12 Tf 200 300 Td (S) Tj ET"
        ),
        &along,
        &small_steps,
    ] {
        let region = [80.0, 290.0, 320.0, 320.0];
        assert_eq!(redacted(content, region), Err(REFUSED.to_string()), "{content:.120}");
    }
}

/// So is anything else that is drawn there.
#[test]
fn test_drawings_moved_far_away_and_back_are_refused() {
    let moved = "1 0 0 1 10000000000 0 cm 1 0 0 1 200 0 cm 1 0 0 1 -10000000000 0 cm";
    for drawn in [
        "0 300 50 9 re f",
        "0 300 m 50 309 l S",
        "0 300 m 10 320 40 320 50 300 c f",
        "0 300 50 9 re W n 0 0 612 792 re f",
        "50 0 0 50 0 300 cm BI /W 1 /H 1 /CS /G /BPC 8 ID x EI",
    ] {
        let content = format!("{moved} {drawn}");
        let region = [190.0, 290.0, 260.0, 320.0];
        assert_eq!(redacted(&content, region), Err(REFUSED.to_string()), "{content}");
    }
    let at_once = "1 0 0 1 10000000000 0 cm 1 0 0 1 200 0 cm -10000000000 300 50 9 re f";
    assert_eq!(redacted(at_once, [190.0, 290.0, 260.0, 320.0]), Err(REFUSED.to_string()));
}

/// A wide line reaches into a region that its middle, even where it may be, is apart from.
#[test]
fn test_a_wide_line_moved_far_away_and_back_is_refused() {
    let content = format!(
        "1 0 0 1 1000000 0 cm {}1 0 0 1 -1000000 0 cm 80 w 0 290 m 0 320 l S",
        "1 0 0 1 0.03 0 cm ".repeat(5_000)
    );
    assert_eq!(redacted(&content, [180.0, 290.0, 320.0, 320.0]), Err(REFUSED.to_string()));
}

/// A whole number that an integer does not hold is a real number to other readers (§7.3.3).
#[test]
fn test_whole_numbers_too_large_to_read_are_refused() {
    let large = format!("1{}", "0".repeat(20));
    for moved in [
        format!("1 0 0 1 {large} 0 cm 1 0 0 1 -{large}.0 0 cm BT /F1 12 Tf 200 300 Td"),
        format!("BT /F1 12 Tf 200 300 Td [{large} -{large}.0] TJ"),
    ] {
        let refused = redacted(&format!("{moved} (S) Tj ET"), [190.0, 290.0, 260.0, 320.0]);
        assert_eq!(
            refused,
            Err(
                "Unsupported feature: the page's content is damaged, so what it shows cannot be \
                 located with certainty; redaction is refused rather than risk leaving text: \
                 Invalid PDF: content stream has a whole number of more than 64 bits"
                    .to_string()
            )
        );
    }
}

/// Text that single precision places well is taken out as ever.
#[test]
fn test_text_whose_place_is_known_is_redacted() {
    let line = "BT /F1 12 Tf 0 300 Td (SECRET) Tj 0 -50 Td (kept) Tj ET";
    let long = format!("{}{line}", "1 0 0 1 0.02 0 cm ".repeat(10_000));
    for content in [
        &format!("1 0 0 1 2097152 0 cm 1 0 0 1 200 0 cm 1 0 0 1 -2097152 0 cm {line}"),
        &format!("1 0 0 1 100000 0 cm 1 0 0 1 200 0 cm 1 0 0 1 -100000 0 cm {line}"),
        // What was far away is left behind.
        &format!("q 1 0 0 1 10000000000 0 cm Q 1 0 0 1 200 0 cm {line}"),
        &format!("BT 10000000000 0 Td ET 1 0 0 1 200 0 cm {line}"),
        // A clip over everything does not reach into the region with an edge.
        &format!("-1e10 -1e10 2e10 2e10 re W n 1 0 0 1 200 0 cm {line}")
            .replace("1e10", "10000000000")
            .replace("2e10", "20000000000"),
        &long,
    ] {
        let region = [190.0, 290.0, 320.0, 320.0];
        assert_eq!(redacted(content, region), Ok("kept".to_string()), "{content:.120}");
    }
}

/// What stays far from every region stops no redaction.
#[test]
fn test_content_lost_away_from_the_region_is_kept() {
    let on_a_map = "1 0 0 1 -5000000.3 0 cm 1 0 0 1 5000100.1 0 cm";
    for drawn in [
        "50 0 0 50 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID x EI",
        "0 0 m 50 0 l 50 60 l h W n 0 0 50 50 re f",
        "0 300 m 400 300 l n",
    ] {
        let content =
            format!("BT /F1 12 Tf 200 300 Td (SECRET) Tj 0 -50 Td (kept) Tj ET {on_a_map} {drawn}");
        assert_eq!(
            redacted(&content, [190.0, 290.0, 320.0, 320.0]),
            Ok("kept".to_string()),
            "{content}"
        );
    }
    let content = "BT /F1 12 Tf 200 300 Td (SECRET) Tj 0 -200 Td (kept) Tj ET \
                   1 0 0 1 100000000 0 cm 1 0 0 1 -100000000 0 cm 200 100 50 9 re f";
    assert_eq!(redacted(content, [190.0, 290.0, 320.0, 320.0]), Ok("kept".to_string()));
}
