//! A content stream that paints one shading and then holds a commented-out
//! fill (a colour space, a rectangle, a fill, each line behind `%`) parses
//! to the one shading operator only.

use pdf_oxide::content::parse_content_stream;

#[test]
fn test_a_stream_of_one_shading_and_commented_operators_parses_to_one_operator() {
    let content =
        b"/Sh0 sh\n\n%/Pattern cs\n%/P0 scn\n%0 0 400 300 re\n%f\n\n%10 10 40 40 re\n%f\n";
    let ops = parse_content_stream(content).expect("parses");
    let names: Vec<String> = ops.iter().map(|o| format!("{o:?}")).collect();
    assert_eq!(ops.len(), 1, "{names:?}");
    assert!(names[0].contains("Sh") || names[0].to_lowercase().contains("shad"), "{names:?}");
}

/// Control: the same fill uncommented parses to its operators.
#[test]
fn test_the_same_fill_uncommented_is_parsed() {
    let ops = parse_content_stream(b"/Sh0 sh\n0 0 400 300 re\nf\n").expect("parses");
    assert_eq!(ops.len(), 3);
}
