use super::*;

/// One span on its own line, default geometry. `merge_lines_into_spans`
/// only inspects `.text` at the seam, so geometry is irrelevant here.
fn line(text: &str) -> Vec<TextSpan> {
    vec![TextSpan {
        text: text.to_string(),
        ..Default::default()
    }]
}

fn merged_text(lines: &[Vec<TextSpan>]) -> String {
    merge_lines_into_spans(lines)
        .iter()
        .map(|s| s.text.as_str())
        .collect()
}

/// §14.8.2.2.3 soft-hyphen line break of a single word: the hyphen is an
/// incidental layout artifact — drop it and join with no space.
#[test]
fn soft_hyphen_lowercase_continuation_drops_hyphen() {
    assert_eq!(merged_text(&[line("captur-"), line("ing")]), "capturing");
}

/// A hard hyphen in a compound proper noun that happened to wrap at the
/// hyphen (e.g. "sub-Neptune" split into "sub-" / "Neptune"). The hyphen
/// is real content (§14.8.2.2.3 distinguishes it from the soft hyphen):
/// keep it and, crucially, do NOT insert a space at the line seam.
#[test]
fn line_end_hyphen_uppercase_continuation_joins_without_space() {
    assert_eq!(merged_text(&[line("sub-"), line("Neptune")]), "sub-Neptune");
}

/// Two ordinary words split across lines with no whitespace on either
/// side must gain a single separating space so they are not fused.
#[test]
fn missing_inter_line_space_is_inserted() {
    assert_eq!(merged_text(&[line("the"), line("Chinese")]), "the Chinese");
}

/// A line seam where one side already carries whitespace must be left
/// untouched (no double space).
#[test]
fn existing_whitespace_seam_unchanged() {
    assert_eq!(merged_text(&[line("hello "), line("world")]), "hello world");
}

/// The column-left histogram inside `detect_columns` ties 4-to-4 between
/// the x=50 and x=100 bins. `max_by_key` over the backing `HashMap`
/// returned whichever bin the per-process-randomized iteration order
/// visited last, so the derived column width flapped between runs. The
/// tie must resolve to the SMALLER bin (x=50), giving a 250 pt column
/// (5000 twips) rather than the 200 pt (4000 twips) the other bin yields.
#[test]
fn column_left_histogram_tie_resolves_to_smaller_bin() {
    fn span_at(x: f32, w: f32) -> TextSpan {
        TextSpan {
            text: "x".to_string(),
            bbox: crate::geometry::Rect::new(x, 0.0, w, 12.0),
            ..Default::default()
        }
    }
    // Eight two-column lines. Four start column 1 at x=50, four at x=100
    // — an exact tie. Column 1 always ends at x=250; column 2 always
    // starts at x=350, so the gutter and midline gates all pass.
    let mut lines: Vec<Vec<TextSpan>> = Vec::new();
    for i in 0..8 {
        let left_x = if i < 4 { 50.0 } else { 100.0 };
        lines.push(vec![span_at(left_x, 250.0 - left_x), span_at(350.0, 200.0)]);
    }
    let layout = detect_columns(&lines, 612.0).expect("two-column layout expected");
    assert_eq!(
        layout.column_widths_twips,
        vec![5000, 5000],
        "tie must resolve to the smaller column-left bin (x=50 → 250 pt columns)"
    );
}

/// What the library infers to be chrome (a constant line at the page edge,
/// an overlay stamp, artwork an optional-content group names) is left in
/// the office export; what the file declares as pagination is dropped.
#[test]
fn test_inferred_chrome_is_not_dropped_from_the_office_export() {
    use crate::extractors::text::{ArtifactType, PaginationSubtype};
    let with = |a: Option<ArtifactType>| TextSpan {
        artifact_type: a,
        ..Default::default()
    };
    assert!(!is_page_artifact(&with(None)));
    assert!(!is_page_artifact(&with(Some(ArtifactType::InferredRunningLine))));
    assert!(!is_page_artifact(&with(Some(ArtifactType::InferredOverlay))));
    assert!(is_page_artifact(&with(Some(ArtifactType::Pagination(
        PaginationSubtype::Header
    )))));
    assert!(is_page_artifact(&with(Some(ArtifactType::Pagination(
        PaginationSubtype::PageNumber
    )))));
}
