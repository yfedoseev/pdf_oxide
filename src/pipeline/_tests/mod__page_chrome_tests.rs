use super::*;
use crate::model::{ArtifactType, PaginationSubtype};

fn run(text: &str, y: f32, artifact: Option<ArtifactType>) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_size: 10.0,
        bbox: crate::geometry::Rect::new(72.0, y, 100.0, 10.0),
        artifact_type: artifact,
        ..TextSpan::default()
    }
}

#[test]
fn test_page_chrome_takes_its_edge_from_its_role_or_its_half_of_the_page() {
    let middle = ChromeExtent { lo: 0.0, hi: 800.0 };
    let pagination = |s| Some(ArtifactType::Pagination(s));
    // A declared role names the edge, for a run in that edge's band.
    assert_eq!(
        page_chrome_edge(&run("h", 760.0, pagination(PaginationSubtype::Header)), middle),
        Some(PageEdge::Head)
    );
    assert_eq!(
        page_chrome_edge(&run("f", 30.0, pagination(PaginationSubtype::Footer)), middle),
        Some(PageEdge::Foot)
    );
    // A declared head drawn at the foot, or a block marked pagination in
    // the middle of the page, is not moved.
    assert_eq!(
        page_chrome_edge(&run("h", 30.0, pagination(PaginationSubtype::Header)), middle),
        None
    );
    assert_eq!(
        page_chrome_edge(&run("t", 600.0, pagination(PaginationSubtype::Header)), middle),
        None
    );
    assert_eq!(
        page_chrome_edge(&run("t", 600.0, pagination(PaginationSubtype::Other)), middle),
        None
    );
    // No role: the half of the page.
    assert_eq!(
        page_chrome_edge(&run("n", 30.0, pagination(PaginationSubtype::PageNumber)), middle),
        Some(PageEdge::Foot)
    );
    assert_eq!(
        page_chrome_edge(&run("r", 760.0, Some(ArtifactType::InferredRunningLine)), middle),
        Some(PageEdge::Head)
    );
    assert_eq!(
        page_chrome_edge(&run("o", 395.0, pagination(PaginationSubtype::Other)), middle),
        None,
        "across the middle"
    );
    // Not chrome of an edge.
    assert_eq!(
        page_chrome_edge(&run("w", 760.0, pagination(PaginationSubtype::Watermark)), middle),
        None
    );
    assert_eq!(page_chrome_edge(&run("b", 760.0, None), middle), None);
    assert_eq!(page_chrome_edge(&run("l", 760.0, Some(ArtifactType::Layout)), middle), None);
}

fn sized(text: &str, x: f32, y: f32, size: f32) -> TextSpan {
    TextSpan {
        text: text.to_string(),
        font_size: size,
        bbox: crate::geometry::Rect::new(x, y, 6.0 * size, size),
        ..TextSpan::default()
    }
}

#[test]
fn test_blocks_side_by_side_in_a_page_order_are_each_read_whole() {
    // A title and the small lines beside it in row order, then a body
    // line well below them, which no block reaches.
    let mut runs = vec![
        sized("first small line", 450.0, 826.0, 10.0),
        sized("Title in a large face", 50.0, 822.0, 20.0),
        sized("second small line", 450.0, 817.0, 10.0),
        sized("third small line", 450.0, 808.0, 10.0),
        sized("body", 50.0, 700.0, 10.0),
    ];
    assert!(read_side_by_side_blocks_in_rows(&mut runs, |s| s));
    let order: Vec<&str> = runs.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(
        order,
        [
            "Title in a large face",
            "first small line",
            "second small line",
            "third small line",
            "body"
        ]
    );
    // Read whole already: nothing moves.
    assert!(!read_side_by_side_blocks_in_rows(&mut runs, |s| s));
    // One line across a gap: no stacked block, nothing moves.
    let mut line = vec![
        sized("left end", 50.0, 760.0, 9.0),
        sized("middle", 250.0, 760.0, 9.0),
        sized("right end", 450.0, 760.0, 9.0),
    ];
    assert!(!read_side_by_side_blocks_in_rows(&mut line, |s| s));
    // A table's rows set at 1.2 em: each row's cells share a baseline
    // across the gap, and the rows keep their order.
    let mut table = Vec::new();
    for (k, y) in [700.0f32, 688.0, 676.0].iter().enumerate() {
        table.push(sized(&format!("label {k}"), 50.0, *y, 10.0));
        table.push(sized(&format!("value {k}"), 330.0, *y, 10.0));
    }
    let before: Vec<String> = table.iter().map(|s| s.text.clone()).collect();
    assert!(!read_side_by_side_blocks_in_rows(&mut table, |s| s));
    assert_eq!(table.iter().map(|s| s.text.clone()).collect::<Vec<_>>(), before);
    // Vertical writing: not blocks along x.
    let mut vertical = vec![
        sized("first small line", 450.0, 826.0, 10.0),
        sized("Title in a large face", 50.0, 822.0, 20.0),
        sized("second small line", 450.0, 817.0, 10.0),
    ];
    for s in &mut vertical {
        s.wmode = 1;
    }
    assert!(!read_side_by_side_blocks_whole(&mut vertical, |s| s));
    // Labels of one size, stacked in one box beside a label in another:
    // a form's layout, read as before.
    let mut form = vec![
        sized("Foreign label", 50.0, 700.0, 7.0),
        sized("Side label", 300.0, 698.0, 7.0),
        sized("Second language label", 50.0, 692.0, 7.0),
    ];
    assert!(!read_side_by_side_blocks_in_rows(&mut form, |s| s));
}

#[test]
fn test_chrome_sharing_its_line_with_content_keeps_its_place() {
    let foot_half =
        run("Rev 2 page 7", 30.0, Some(ArtifactType::Pagination(PaginationSubtype::Footer)));
    let lone_foot =
        run("Form line", 10.0, Some(ArtifactType::Pagination(PaginationSubtype::Footer)));
    let body = run("body", 400.0, None);
    let mut claimed_half = run("Company confidential", 31.0, None);
    claimed_half.mcid = Some(4);
    let items = vec![foot_half.clone(), body.clone(), lone_foot.clone()];
    // The claimed half of the line is among the others.
    let edges =
        page_chrome_edges(&items, [&claimed_half], ChromeExtent { lo: 0.0, hi: 800.0 }, |s| s);
    assert_eq!(edges, vec![None, None, Some(PageEdge::Foot)]);
    // Without it, the half line is a foot like the other.
    let edges =
        page_chrome_edges(&items, std::iter::empty(), ChromeExtent { lo: 0.0, hi: 800.0 }, |s| s);
    assert_eq!(edges, vec![Some(PageEdge::Foot), None, Some(PageEdge::Foot)]);
}

#[test]
fn test_claimed_content_is_no_edge_of_the_page() {
    let mut claimed = run("r", 760.0, Some(ArtifactType::InferredRunningLine));
    claimed.mcid = Some(3);
    assert_eq!(page_chrome_edge(&claimed, ChromeExtent { lo: 0.0, hi: 800.0 }), None);
    let blank = run(" ", 760.0, Some(ArtifactType::Pagination(PaginationSubtype::Header)));
    assert_eq!(
        page_chrome_edge(&blank, ChromeExtent { lo: 0.0, hi: 800.0 }),
        None,
        "white space is no line of chrome"
    );
    assert!(is_page_chrome(&run("h", 760.0, Some(ArtifactType::InferredRunningLine))));
    assert!(!is_page_chrome(&run(
        "w",
        760.0,
        Some(ArtifactType::Pagination(PaginationSubtype::Watermark))
    )));
    assert!(!is_page_chrome(&run("b", 760.0, None)));
    assert!(!is_page_chrome(&run(
        " ",
        760.0,
        Some(ArtifactType::Pagination(PaginationSubtype::Header))
    )));
}

#[test]
fn test_page_chrome_moves_to_the_edges_and_the_rest_keeps_its_order() {
    let mut runs = vec![
        run("body one", 600.0, None),
        run("foot", 30.0, Some(ArtifactType::Pagination(PaginationSubtype::Footer))),
        run("body two", 500.0, None),
        run("head", 760.0, Some(ArtifactType::Pagination(PaginationSubtype::Header))),
        run("body three", 400.0, None),
    ];
    assert!(place_page_chrome_at_edges(&mut runs, |s| s));
    let order: Vec<&str> = runs.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order, ["head", "body one", "body two", "body three", "foot"]);
    assert!(!place_page_chrome_at_edges(&mut runs, |s| s), "nothing left to move");
    // About the page's middle, not the part's: a folio and a foot line
    // are both below the page's middle.
    let mut part = vec![
        run("folio", 60.0, Some(ArtifactType::Pagination(PaginationSubtype::PageNumber))),
        run("widget value", 300.0, None),
        run("foot line", 40.0, Some(ArtifactType::InferredRunningLine)),
    ];
    assert!(place_page_chrome_at_edges_about(
        &mut part,
        ChromeExtent { lo: 0.0, hi: 800.0 },
        |s| s
    ));
    let order: Vec<&str> = part.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(order, ["widget value", "folio", "foot line"]);
    assert_eq!(chrome_extent(&[] as &[TextSpan]), None);
}
