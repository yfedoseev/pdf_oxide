use super::*;

fn item(title: &str, page: Option<usize>, children: Vec<OutlineItem>) -> OutlineItem {
    OutlineItem::new(title.to_string(), page.map(Destination::PageIndex), children)
}

#[test]
fn flatten_depth_filter() {
    let tree = vec![
        item("Ch1", Some(0), vec![item("S1.1", Some(1), vec![])]),
        item(
            "Ch2",
            Some(3),
            vec![item("S2.1", Some(4), vec![item("S2.1.1", Some(5), vec![])])],
        ),
    ];
    let top: Vec<_> = flatten_outline(&tree, BookmarkLevel::TopLevel)
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    assert_eq!(top, vec!["Ch1", "Ch2"]);

    let upto2: Vec<_> = flatten_outline(&tree, BookmarkLevel::UpTo(2))
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    assert_eq!(upto2, vec!["Ch1", "S1.1", "Ch2", "S2.1"]);

    let all: Vec<_> = flatten_outline(&tree, BookmarkLevel::All)
        .into_iter()
        .map(|(t, _)| t)
        .collect();
    assert_eq!(all, vec!["Ch1", "S1.1", "Ch2", "S2.1", "S2.1.1"]);
}

#[test]
fn from_u32_mapping() {
    assert_eq!(BookmarkLevel::from_u32(0), BookmarkLevel::All);
    assert_eq!(BookmarkLevel::from_u32(1), BookmarkLevel::TopLevel);
    assert_eq!(BookmarkLevel::from_u32(3), BookmarkLevel::UpTo(3));
}

#[test]
fn collect_prefix_filter_case_and_sort_dedupe() {
    let flat = vec![
        ("Chapter 2".to_string(), Some(5)),
        ("chapter 1".to_string(), Some(2)),
        ("Appendix".to_string(), Some(8)),
        ("Chapter 1 (dup page)".to_string(), Some(2)), // same page as ch1
        ("Bad".to_string(), None),                     // unresolvable -> dropped
    ];
    let opts = SplitByBookmarksOptions {
        title_prefix: Some("Chapter".to_string()),
        ..Default::default()
    };
    // Case-sensitive: lowercase "chapter 1" excluded; both
    // "Chapter …" entries kept (incl. the page-2 dup), sorted by
    // page ascending.
    let cs = collect_split_points(flat.clone(), &opts);
    assert_eq!(
        cs,
        vec![
            (2, "Chapter 1 (dup page)".to_string()),
            (5, "Chapter 2".to_string())
        ]
    );

    // Case-insensitive: both chapters; sorted by page; page 2
    // de-duped to the first document-order title.
    let ci = collect_split_points(
        flat,
        &SplitByBookmarksOptions {
            ignore_case: true,
            ..opts.clone()
        },
    );
    assert_eq!(ci, vec![(2, "chapter 1".to_string()), (5, "Chapter 2".to_string())]);
}

#[test]
fn build_segments_ranges_frontmatter_and_eof() {
    let points = vec![(2, "Ch1".to_string()), (5, "Ch2".to_string())];
    let segs = build_segments(&points, 9, &SplitByBookmarksOptions::default()).unwrap();
    // front-matter [0,2), Ch1 [2,5), Ch2 [5,9)
    assert_eq!(segs.len(), 3);
    assert_eq!((segs[0].start_page, segs[0].end_page), (0, 2));
    assert_eq!(segs[0].file_stem, "front-matter");
    assert_eq!(segs[0].title, None);
    assert_eq!((segs[1].start_page, segs[1].end_page), (2, 5));
    assert_eq!(segs[1].file_stem, "Ch1");
    assert_eq!((segs[2].start_page, segs[2].end_page), (5, 9));
    assert_eq!((segs[0].index, segs[1].index, segs[2].index), (1, 2, 3));

    // No front-matter when first point is page 0.
    let s2 = build_segments(
        &[(0, "A".to_string()), (3, "B".to_string())],
        6,
        &SplitByBookmarksOptions::default(),
    )
    .unwrap();
    assert_eq!(s2.len(), 2);
    assert_eq!((s2[0].start_page, s2[0].end_page), (0, 3));

    // include_front_matter=false drops the cover.
    let s3 = build_segments(
        &points,
        9,
        &SplitByBookmarksOptions {
            include_front_matter: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(s3.len(), 2);
    assert_eq!(s3[0].file_stem, "Ch1");
}

#[test]
fn build_segments_dedupes_stems_and_drops_past_eof() {
    let points = vec![
        (0, "Record".to_string()),
        (2, "Record".to_string()),
        (4, "Record".to_string()),
        (99, "Past EOF".to_string()), // page >= count -> dropped
    ];
    let segs = build_segments(&points, 6, &SplitByBookmarksOptions::default()).unwrap();
    assert_eq!(segs.len(), 3);
    assert_eq!(segs[0].file_stem, "Record");
    assert_eq!(segs[1].file_stem, "Record (2)");
    assert_eq!(segs[2].file_stem, "Record (3)");
    assert_eq!((segs[2].start_page, segs[2].end_page), (4, 6));
}

#[test]
fn build_segments_empty_is_invalid_operation() {
    let err = build_segments(&[], 10, &SplitByBookmarksOptions::default()).unwrap_err();
    assert!(matches!(err, Error::InvalidOperation(_)));
    // All points past EOF -> same error.
    let err2 = build_segments(&[(20, "X".to_string())], 5, &SplitByBookmarksOptions::default())
        .unwrap_err();
    assert!(matches!(err2, Error::InvalidOperation(_)));
}

/// Cross-binding wire-shape golden. Every an earlier report surface (C-ABI →
/// Go/C#/Node, WASM, Python) marshals `BookmarkSegment` through
/// this exact JSON shape; a field rename/reorder would silently
/// break all of them at once. This is the single source of truth
/// the binding parity tests compare against (foundation §5.3).
#[test]
fn bookmark_segment_json_wire_shape_is_frozen() {
    let titled = BookmarkSegment {
        index: 2,
        start_page: 3,
        end_page: 7,
        title: Some("Chapter 1".to_string()),
        file_stem: "Chapter-1".to_string(),
        page_label: None,
    };
    assert_eq!(
        serde_json::to_string(&titled).unwrap(),
        r#"{"index":2,"start_page":3,"end_page":7,"title":"Chapter 1","file_stem":"Chapter-1","page_label":null}"#
    );
    // Front-matter segment: null title.
    let fm = BookmarkSegment {
        index: 1,
        start_page: 0,
        end_page: 3,
        title: None,
        file_stem: "front-matter".to_string(),
        page_label: Some("iii".to_string()),
    };
    assert_eq!(
        serde_json::to_string(&fm).unwrap(),
        r#"{"index":1,"start_page":0,"end_page":3,"title":null,"file_stem":"front-matter","page_label":"iii"}"#
    );
    // Round-trips (Deserialize parity for any binding that reads back).
    let back: BookmarkSegment =
        serde_json::from_str(&serde_json::to_string(&titled).unwrap()).unwrap();
    assert_eq!(back, titled);
}

/// A split that fails part of the way can be run again: the files it wrote
/// are not there to be refused as another's.
#[test]
fn test_a_failed_split_leaves_none_of_its_files() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("a.pdf");
    let parts = [
        (first.clone(), b"one".to_vec()),
        (dir.path().join("missing").join("b.pdf"), b"two".to_vec()),
    ];
    assert!(create_files(&parts).is_err());
    assert!(!first.exists());
    create_files(&parts[..1]).unwrap();
    assert_eq!(std::fs::read(&first).unwrap(), b"one");
}
