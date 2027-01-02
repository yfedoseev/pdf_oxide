use super::*;
use crate::content::parser::parse_content_stream;

/// The stream `content` as it is kept, one operator a line.
fn kept(content: &str) -> String {
    let operators = parse_content_stream(content.as_bytes()).expect("content");
    let mut out = Vec::new();
    for operator in &without_unused_state(operators) {
        crate::redaction::serialize::serialize_operator(&mut out, operator);
    }
    String::from_utf8(out).expect("ASCII")
}

/// `content` as it is written when nothing is dropped.
fn as_is(content: &str) -> String {
    let mut out = Vec::new();
    for operator in &parse_content_stream(content.as_bytes()).expect("content") {
        crate::redaction::serialize::serialize_operator(&mut out, operator);
    }
    String::from_utf8(out).expect("ASCII")
}

/// What prepared the showing of removed glyphs leaves nothing behind, whether each
/// had a saved state, a text object or a move of its own: the stream is the same
/// however many there were and however wide.
#[test]
fn test_nothing_is_left_of_what_placed_removed_glyphs() {
    for (source, expected) in [
        (
            "q 1 0 0 1 5 7 cm BT /F 9 Tf ET Q q 1 0 0 1 9 7 cm BT /F 9 Tf ET Q (x) Tj",
            "(x) Tj",
        ),
        ("q q 1 0 0 1 5 7 cm Q 2 w Q 1 w 0 0 m S", "1 w 0 0 m S"),
        ("BT 5 0 Td 7 0 Td -12 -14 Td (x) Tj ET", "BT 0 -14 Td (x) Tj ET"),
        ("BT 5 0 Td 7 0 Td 1 0 0 1 3 4 Tm (x) Tj ET", "BT 1 0 0 1 3 4 Tm (x) Tj ET"),
        ("BT (x) Tj 5 0 Td 7 0 Td ET", "BT (x) Tj ET"),
        ("BT 5 -3 TD ET BT T* (x) Tj ET", "3 TL BT T* (x) Tj ET"),
        ("/F 9 Tf /G 8 Tf /F 9 Tf 1 Tc 0 Tc 0 g 0 g (x) Tj", "/F 9 Tf 0 Tc 0 g (x) Tj"),
        ("1 0 0 1 5 0 cm 1 0 0 1 6 0 cm 0 0 m S", "1 0 0 1 11 0 cm 0 0 m S"),
        ("/P <</MCID 1>> BDC q BT 5 0 Td ET Q EMC", "/P <</MCID 1>> BDC EMC"),
    ] {
        assert_eq!(kept(source), as_is(expected), "{source}");
    }
}

/// What something is drawn by stays, and so does what stands for more than it
/// seems: the state after a `Q`, the matrix a soft mask is set under, a leading that
/// a move to the next line has used.
#[test]
fn test_what_is_drawn_by_stays() {
    for source in [
        "q 1 0 0 1 5 7 cm 0 0 m S Q",
        "1 0 0 RG q 0 1 0 RG 0 0 m S Q 0 0 m S",
        "q /F 9 Tf (x) Tj Q (x) Tj",
        "1 0 0 1 5 0 cm /M gs 1 0 0 1 6 0 cm 0 0 m S",
        "2 0 0 2 0 0 cm 3 0 0 3 0 0 cm 0 0 m S",
        "BT 9 TL T* 8 TL T* (x) Tj ET",
        "BT 1 0 0 1 3 4 Tm 5 0 Td (x) Tj 5 0 Td (y) Tj ET",
        "1 0 0 rg 0 g 0 0 1 1 re f",
        "q 0 0 5 5 re W n /X Do Q",
        "/A gs /B gs 0 0 m S",
    ] {
        assert_eq!(kept(source), as_is(source), "{source}");
    }
}

/// The offset a saved state gives text is put into its text matrices, and only where
/// nothing else is drawn by it.
#[test]
fn test_text_is_placed_by_its_own_matrix() {
    for (source, expected) in [
        (
            "q 2 0 0 2 10 20 cm BT 1 0 0 1 3 4 Tm (x) Tj 5 0 Td (y) Tj ET Q",
            "q 2 0 0 2 0 0 cm BT 1 0 0 1 8 14 Tm (x) Tj 5 0 Td (y) Tj ET Q",
        ),
        (
            "q 1 0 0 1 10 20 cm q 1 g BT 1 0 0 1 3 4 Tm (x) Tj ET Q Q",
            "q 1 0 0 1 0 0 cm q 1 g BT 1 0 0 1 13 24 Tm (x) Tj ET Q Q",
        ),
        (
            "q 0 0 5 5 re W n 1 0 0 1 1 2 cm BT 1 0 0 1 3 4 Tm (x) Tj ET Q",
            "q 0 0 5 5 re W n 1 0 0 1 0 0 cm BT 1 0 0 1 4 6 Tm (x) Tj ET Q",
        ),
    ] {
        let mut operators = parse_content_stream(source.as_bytes()).expect("content");
        place_by_text_matrix(&mut operators);
        assert_eq!(operators, parse_content_stream(expected.as_bytes()).expect("content"));
    }
    for source in [
        "q 1 0 0 1 10 20 cm BT 1 0 0 1 3 4 Tm (x) Tj ET 0 0 5 5 re f Q",
        "q 1 0 0 1 10 20 cm BT (x) Tj 1 0 0 1 3 4 Tm (x) Tj ET Q",
        "q 1 0 0 1 10 20 cm BT 3 4 Td (x) Tj ET Q",
        "q 1 0 0 1 10 20 cm /M gs BT 1 0 0 1 3 4 Tm (x) Tj ET Q",
        "1 0 0 1 10 20 cm BT 1 0 0 1 3 4 Tm (x) Tj ET",
    ] {
        let as_read = parse_content_stream(source.as_bytes()).expect("content");
        let mut operators = as_read.clone();
        place_by_text_matrix(&mut operators);
        assert_eq!(operators, as_read, "{source}");
    }
}

/// A long run of operators that draw nothing is read in time that grows with it.
#[test]
fn test_a_long_run_of_settings_is_read_in_proportion() {
    let source: String = (0..200_000).map(|i| format!("/A{i} gs ")).collect();
    let began = crate::test_clock::thread_cpu();
    assert_eq!(kept(&source), as_is(&source));
    assert!(crate::test_clock::thread_cpu() - began < std::time::Duration::from_secs(20));
}

/// A clip to where removed text was goes with it, and one that something is drawn in
/// stays, placed as it was.
#[test]
fn test_a_clip_nothing_is_drawn_in_is_dropped() {
    for (source, expected) in [
        ("q 20 697 33 12 re W n BT /F 9 Tf 20 700 Td ET Q", ""),
        ("q 1 0 0 1 2 3 cm 0 0 m 9 9 l 9 0 l h W* n Q 0 0 5 5 re f", "0 0 5 5 re f"),
        ("q 0 0 9 9 re W n q 1 1 2 2 re W n Q (x) Tj Q", "q 0 0 9 9 re W n (x) Tj Q"),
        (
            "q 1 0 0 1 2 3 cm 0 0 9 9 re W n 1 0 0 1 4 5 cm /X Do Q",
            "q 1 0 0 1 2 3 cm 0 0 9 9 re W n 1 0 0 1 4 5 cm /X Do Q",
        ),
    ] {
        let read = |source: &str| parse_content_stream(source.as_bytes()).expect("content");
        assert_eq!(without_unused_state(read(source)), read(expected), "{source}");
    }
}

/// A path is dropped whole or not at all: a part of a clip that stayed would be
/// painted with the next path.
#[test]
fn test_a_clip_is_never_cut() {
    let clip = |lines: usize| format!("0 0 m {} h W n", "1 1 l ".repeat(lines));
    for lines in [1, 200, 251, 252, 253, 254, 300, 600] {
        let stream = kept(&format!("q {} Q 0 0 5 5 re f", clip(lines)));
        let whole = as_is(&format!("q {} Q 0 0 5 5 re f", clip(lines)));
        // Or its `q` and `Q` stay, when the first is further back than is looked.
        let without = [as_is("0 0 5 5 re f"), as_is("q Q 0 0 5 5 re f")];
        assert!(stream == whole || without.contains(&stream), "{lines} lines: {stream}");
        // Further back than is looked, with what does not draw in between.
        let marks = "/Artifact BMC EMC ".repeat(40);
        for more in [60, 100, 130, 200] {
            let source = format!("q {} {} {marks}", clip(lines), "1 w 2 w ".repeat(more));
            let stream = kept(&format!("{source} Q 0 0 5 5 re f"));
            let parts = stream.lines().filter(|line| line.ends_with(" l")).count();
            assert!(parts == 0 || parts == lines, "{lines} lines, {more} widths: {parts}");
        }
    }
}

/// A path that is not ended before a `Q` is painted by readers with what follows.
#[test]
fn test_a_path_that_outlives_its_saved_state_stays() {
    for source in [
        "q 0 0 5 5 re Q f",
        "q 0 0 m 5 5 l 2 w 5 0 l W n 0 0 1 1 re Q f",
        "q 0 0 m 5 5 l Q 5 0 l W n 0 0 1 1 re f",
    ] {
        assert_eq!(kept(source), as_is(source), "{source}");
    }
}
