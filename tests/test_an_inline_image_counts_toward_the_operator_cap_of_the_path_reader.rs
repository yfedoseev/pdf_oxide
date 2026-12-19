//! The operator cap bounds how much of a content stream is read: each
//! operator counts, an inline image as one (ISO 32000-1:2008 §8.9.7: the
//! `BI` … `EI` sequence is one image). The reader of a page's paths skips an
//! inline image without parsing it, and still counts it, so it stops where
//! the full parser does. This test file holds one test: the cap is the
//! process's.

use pdf_oxide::content::parser::{
    parse_content_stream, parse_content_stream_paths_only, set_max_ops_per_stream,
};
use pdf_oxide::content::Operator;

#[test]
fn test_the_path_reader_stops_where_the_full_parser_does_after_inline_images() {
    let mut data = Vec::new();
    for _ in 0..3 {
        data.extend_from_slice(b"BI /W 2 /H 1 /BPC 8 /CS /G ID ab\nEI\n");
    }
    data.extend_from_slice(b"0 0 10 10 re f\n");
    let rectangles = |ops: &[Operator]| {
        ops.iter()
            .filter(|o| matches!(o, Operator::Rectangle { .. }))
            .count()
    };
    let previous = set_max_ops_per_stream(Some(3));
    let full = parse_content_stream(&data).unwrap();
    let paths = parse_content_stream_paths_only(&data).unwrap();
    set_max_ops_per_stream(previous);
    assert_eq!(rectangles(&full), 0, "the full parser reads three operators: {full:?}");
    assert_eq!(rectangles(&paths), 0, "the path reader read past the cap: {paths:?}");
    // Guard: under the default cap both read the rectangle.
    let paths = parse_content_stream_paths_only(&data).unwrap();
    assert_eq!(rectangles(&paths), 1, "{paths:?}");
}
