//! A tagged paragraph whose line ends a sentence with the script's own full
//! stop (`。`, `।`) is not run on into the next line when the next stands
//! a paragraph's gap below: the sentence end is a hard boundary in every
//! script, as `.` is in English. A line wrapped mid-sentence still joins
//! the next.

mod common;

use common::scripts::tagged_paragraph;
use pdf_oxide::PdfDocument;

/// The markdown paragraphs of `lines`.
fn paragraphs(lines: &[(f32, &str)]) -> Vec<String> {
    let doc = PdfDocument::from_bytes(tagged_paragraph(lines)).unwrap();
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    md.split("\n\n")
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

/// Two lines of one paragraph's sentence and a second paragraph after a
/// sentence end, in each script: (the wrapped lines, the end and the
/// next paragraph).
const SCRIPTS: [(&str, &str, &str, &str); 3] = [
    (
        "园中河水清晨光线石路安静小窗桌上纸张",
        "绿田风后沿着园中",
        "园中河水清晨光线石路安静小窗桌上纸张。",
        "绿田风后沿着园中河水",
    ),
    (
        "庭の小道を朝の光が静かに川の水は窓の外",
        "には紙と机の上に",
        "庭の小道を朝の光が静かに川の水は窓の外。",
        "には紙と机の上に庭の",
    ),
    (
        "बगीचा नदी सुबह रोशनी पत्थर रास्ता शांत",
        "छोटा खिड़की मेज",
        "बगीचा नदी सुबह रोशनी पत्थर रास्ता शांत।",
        "छोटा खिड़की मेज कागज",
    ),
];

#[test]
fn test_a_sentence_end_in_any_script_ends_a_tagged_paragraph() {
    let mut failures = Vec::new();
    for (_, _, end, next) in SCRIPTS {
        let p = paragraphs(&[(700.0, end), (676.0, next)]);
        if p.len() != 2 {
            failures.push(format!("{end:?} ran on into {next:?}: {p:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn test_a_tagged_line_wrapped_mid_sentence_joins_the_next_in_any_script() {
    let mut failures = Vec::new();
    for (wrapped, rest, _, _) in SCRIPTS {
        let p = paragraphs(&[(700.0, wrapped), (676.0, rest)]);
        if p.len() != 1 {
            failures.push(format!("{wrapped:?} did not join {rest:?}: {p:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A line wrapped in a script that does not space its words joins the next
/// line with nothing between them: the wrap is not a word break. In a
/// script that spaces its words the join is a space.
#[test]
fn test_a_wrapped_line_joins_with_a_space_only_where_the_script_spaces_words() {
    let mut failures = Vec::new();
    for (wrapped, rest, _, _) in SCRIPTS {
        let p = paragraphs(&[(700.0, wrapped), (676.0, rest)]);
        let spaced = wrapped.contains(' ');
        let expected = if spaced {
            format!("{wrapped} {rest}")
        } else {
            format!("{wrapped}{rest}")
        };
        if p.first() != Some(&expected) {
            failures.push(format!("expected {expected:?}, got {p:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
