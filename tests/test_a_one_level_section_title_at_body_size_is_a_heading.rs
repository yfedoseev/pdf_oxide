//! A section title that is only a number and a short title (`1. Introduction`,
//! `I. INTRODUCTION`) and is set in the body's size is a heading when it stands
//! alone on its line over body text, in bold or in capitals. A bold numbered
//! list, and a bold label that runs on into its sentence, are not.

mod common;

use common::text_pages::{body_lines, bold, line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn md_of(page: Vec<common::text_pages::Line>) -> String {
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    doc.to_markdown(0, &ConversionOptions::default()).unwrap()
}

#[test]
fn test_a_one_level_section_title_at_body_size_is_a_heading() {
    let mut page = vec![bold(72.0, 700.0, 10.0, "1. Introduction")];
    page.extend(body_lines(72.0, 686.0, 10.0, 12.0, 4));
    page.push(bold(72.0, 600.0, 10.0, "2. "));
    page.push(bold(86.0, 600.0, 10.0, "Experimental Methods"));
    page.extend(body_lines(72.0, 586.0, 10.0, 12.0, 4));
    page.push(line(72.0, 500.0, 10.0, "II. BACKGROUND"));
    page.extend(body_lines(72.0, 486.0, 10.0, 12.0, 4));
    let md = md_of(page);
    let lines: Vec<&str> = md.lines().collect();
    let heading = |title: &str| {
        lines
            .iter()
            .any(|l| l.starts_with('#') && l.contains(title))
    };
    assert!(heading("1. Introduction"), "{md:?}");
    assert!(heading("2. Experimental Methods"), "{md:?}");
    assert!(heading("II. BACKGROUND"), "{md:?}");
}

/// Guard: a manual's bold step titles, each over its own regular-weight
/// description at the body's pitch, are a procedure, not sections.
#[test]
fn test_bold_step_titles_each_over_a_description_are_not_section_titles() {
    let mut page = vec![
        line(72.0, 730.0, 10.0, "Follow the steps below in order and do not skip any of them"),
        bold(72.0, 700.0, 10.0, "1. Preheat the oven"),
        line(
            72.0,
            688.0,
            10.0,
            "set it to the temperature on the front of the packet and wait",
        ),
        line(72.0, 676.0, 10.0, "until the light on the dial goes out before you go on"),
        bold(72.0, 664.0, 10.0, "2. Mix the flour"),
        line(72.0, 652.0, 10.0, "sift it twice into the large bowl and add the salt and the"),
        line(
            72.0,
            640.0,
            10.0,
            "sugar then stir with a wooden spoon until the lumps are gone",
        ),
        bold(72.0, 628.0, 10.0, "3. Bake until golden"),
        line(
            72.0,
            616.0,
            10.0,
            "leave the tray on the middle shelf for the time on the packet",
        ),
    ];
    page.extend(body_lines(72.0, 580.0, 10.0, 12.0, 3));
    let md = md_of(page);
    assert!(
        !md.lines().any(|l| l.starts_with('#')),
        "a step was taken for a section: {md:?}"
    );
}

/// A page of twenty thousand runs on one baseline is read in bounded time.
#[test]
fn test_a_line_of_twenty_thousand_runs_is_read_in_bounded_time() {
    let page: Vec<_> = (0..20_000)
        .map(|k| bold(10.0 + 0.01 * k as f32, 700.0, 6.0, "1."))
        .collect();
    let started = common::cost::thread_cpu();
    let _ = md_of(page);
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(60),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
}

/// Guard: bold numbered steps one under another are a list, and a bold
/// label that runs into its sentence is a paragraph.
#[test]
fn test_bold_numbered_steps_and_bold_labels_are_not_section_titles() {
    let mut page = vec![
        bold(72.0, 700.0, 10.0, "1. Preheat the oven"),
        bold(72.0, 688.0, 10.0, "2. Mix the flour"),
        bold(72.0, 676.0, 10.0, "3. Bake until golden"),
    ];
    page.extend(body_lines(72.0, 640.0, 10.0, 12.0, 4));
    page.push(bold(72.0, 560.0, 10.0, "4. Note"));
    page.push(line(110.0, 560.0, 10.0, "that the oven must be hot before the tray goes in."));
    page.extend(body_lines(72.0, 548.0, 10.0, 12.0, 4));
    let md = md_of(page);
    assert!(!md.lines().any(|l| l.starts_with('#')), "a heading was invented: {md:?}");
}

/// A single Roman letter and a full stop is an initial unless the page holds a
/// sequence of numerals: `X. Wang` is an author, `I.` and `II.` are sections.
#[test]
fn test_initials_are_not_roman_section_numbers() {
    for name in ["X. Wang", "L. Zhang", "C. Li", "V. Nabokov"] {
        for (bold_face, label) in [(true, "bold"), (false, "capitals")] {
            let text = if bold_face {
                name.to_string()
            } else {
                name.to_uppercase()
            };
            let mut page = vec![if bold_face {
                bold(72.0, 700.0, 10.0, &text)
            } else {
                line(72.0, 700.0, 10.0, &text)
            }];
            page.extend(body_lines(72.0, 686.0, 10.0, 12.0, 4));
            let md = md_of(page);
            assert!(
                !md.lines().any(|l| l.starts_with('#')),
                "{name} ({label}) was taken for a section: {md:?}"
            );
        }
    }
}

#[test]
fn test_a_sequence_of_roman_numerals_makes_single_letter_sections() {
    let mut page = vec![line(72.0, 700.0, 10.0, "I. INTRODUCTION")];
    page.extend(body_lines(72.0, 686.0, 10.0, 12.0, 4));
    page.push(line(72.0, 600.0, 10.0, "II. BACKGROUND"));
    page.extend(body_lines(72.0, 586.0, 10.0, 12.0, 4));
    let md = md_of(page);
    for title in ["I. INTRODUCTION", "II. BACKGROUND"] {
        assert!(md.lines().any(|l| l.starts_with('#') && l.contains(title)), "{title}: {md:?}");
    }
}

/// A bold figure that leads a line (`12 Months Ended`, `10 Downing Street`) is
/// no section title without the full stop of a numbered one.
#[test]
fn test_a_bold_number_without_a_full_stop_is_no_section_title() {
    for text in ["12 Months Ended", "10 Downing Street"] {
        let mut page = vec![bold(72.0, 700.0, 10.0, text)];
        page.extend(body_lines(72.0, 686.0, 10.0, 12.0, 4));
        let md = md_of(page);
        assert!(!md.lines().any(|l| l.starts_with('#')), "{text}: {md:?}");
    }
}
