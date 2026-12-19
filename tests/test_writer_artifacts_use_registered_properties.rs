//! Artifact marked content written by the content-stream builder carries
//! only registered property-list entries, and a background artifact carries
//! the bounding box it requires.

use pdf_oxide::elements::{ContentElement, FontSpec, TextContent, TextStyle};
use pdf_oxide::extractors::text::{ArtifactType, PaginationSubtype};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::PdfWriter;
use pdf_oxide::PdfDocument;

fn text_with(artifact: ArtifactType, text: &str, bbox: Rect) -> ContentElement {
    ContentElement::Text(
        TextContent::new(text, bbox, FontSpec::default(), TextStyle::default())
            .with_artifact_type(artifact),
    )
}

fn page_with(elements: &[ContentElement]) -> (Vec<u8>, String) {
    let mut writer = PdfWriter::new();
    {
        let mut page = writer.add_page(595.0, 842.0);
        for e in elements {
            page.add_element(e);
        }
    }
    let bytes = writer.finish().expect("finish");
    let doc = PdfDocument::from_bytes(bytes.clone()).expect("parse");
    let content = doc.get_page_content_data(0).expect("content");
    (bytes, String::from_utf8_lossy(&content).into_owned())
}

/// The property dictionaries of every `/Artifact <<...>> BDC` in `content`.
fn artifact_dicts(content: &str) -> Vec<String> {
    content
        .split("/Artifact")
        .skip(1)
        .filter_map(|rest| {
            let start = rest.find("<<")?;
            let end = rest.find(">> BDC")?;
            Some(rest[start + 2..end].trim().to_string())
        })
        .collect()
}

#[test]
fn test_page_number_artifact_has_no_unregistered_subtype() {
    let (_, content) = page_with(&[text_with(
        ArtifactType::Pagination(PaginationSubtype::PageNumber),
        "7",
        Rect::new(300.0, 20.0, 20.0, 12.0),
    )]);
    let dicts = artifact_dicts(&content);
    assert_eq!(dicts.len(), 1, "{content}");
    assert!(dicts[0].contains("/Type /Pagination"), "{}", dicts[0]);
    if let Some(at) = dicts[0].find("/Subtype") {
        let value = dicts[0][at + "/Subtype".len()..].trim_start();
        let name = value.trim_start_matches('/');
        let prefix_ok = name.len() > 5 && name.as_bytes()[4] == b'_';
        assert!(prefix_ok, "subtype must be registered or prefixed: {}", dicts[0]);
    }
}

#[test]
fn test_background_artifact_carries_a_bounding_box() {
    let (_, content) = page_with(&[text_with(
        ArtifactType::Background,
        "DRAFT",
        Rect::new(100.0, 200.0, 50.0, 30.0),
    )]);
    let dicts = artifact_dicts(&content);
    assert_eq!(dicts.len(), 1, "{content}");
    let at = dicts[0]
        .find("/BBox")
        .unwrap_or_else(|| panic!("no /BBox: {}", dicts[0]));
    let inside = dicts[0][at..].split(['[', ']']).nth(1).expect("array");
    let nums: Vec<f32> = inside
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
    assert_eq!(nums, vec![100.0, 200.0, 150.0, 230.0]);
}

#[test]
fn test_registered_pagination_subtypes_and_layout_are_written_as_before() {
    let (_, content) = page_with(&[
        text_with(
            ArtifactType::Pagination(PaginationSubtype::Header),
            "Title",
            Rect::new(72.0, 800.0, 100.0, 12.0),
        ),
        text_with(
            ArtifactType::Pagination(PaginationSubtype::Footer),
            "Foot",
            Rect::new(72.0, 20.0, 100.0, 12.0),
        ),
        text_with(ArtifactType::Layout, "rule", Rect::new(72.0, 40.0, 100.0, 1.0)),
    ]);
    let dicts = artifact_dicts(&content);
    assert_eq!(dicts[0], "/Type /Pagination /Subtype /Header");
    assert_eq!(dicts[1], "/Type /Pagination /Subtype /Footer");
    assert_eq!(dicts[2], "/Type /Layout");
}

fn background_bbox(matrix: Option<[f32; 6]>) -> Vec<f32> {
    use pdf_oxide::elements::PathContent;
    let mut path = PathContent::rect(1.0, 2.0, 3.0, 3.0);
    path.fill_color = Some(pdf_oxide::layout::Color::black());
    path.artifact_type = Some(ArtifactType::Background);
    path.matrix = matrix;
    let (_, content) = page_with(&[ContentElement::Path(path)]);
    let dicts = artifact_dicts(&content);
    assert_eq!(dicts.len(), 1, "{content}");
    let at = dicts[0]
        .find("/BBox")
        .unwrap_or_else(|| panic!("no /BBox: {}", dicts[0]));
    let inside = dicts[0][at..].split(['[', ']']).nth(1).expect("array");
    inside
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect()
}

#[test]
fn test_background_path_bounding_box_follows_the_paths_own_transform() {
    // Scale by (2, 3), then move by (10, 20): the box (1, 2)-(4, 5) lands at
    // (12, 26)-(18, 35) in default user space.
    assert_eq!(
        background_bbox(Some([2.0, 0.0, 0.0, 3.0, 10.0, 20.0])),
        vec![12.0, 26.0, 18.0, 35.0]
    );
    // A quarter turn swaps the extents: (x, y) -> (-y, x).
    assert_eq!(
        background_bbox(Some([0.0, 1.0, -1.0, 0.0, 0.0, 0.0])),
        vec![-5.0, 1.0, -2.0, 4.0]
    );
}

#[test]
fn test_background_path_without_a_transform_keeps_its_own_box() {
    assert_eq!(background_bbox(None), vec![1.0, 2.0, 4.0, 5.0]);
}
