use super::*;

fn font_file_dict(path: &str) -> HashMap<String, Object> {
    let mut font = EmbeddedFont::from_file(path).expect("fixture font");
    font.encode_string("ab");
    let mut next = 0;
    let (ids, objects, _) = build_embedded_font_objects(&mut font, || {
        next += 1;
        next
    })
    .expect("build");
    match objects.into_iter().find(|(id, _)| *id == ids.font_file) {
        Some((_, Object::Stream { dict, .. })) => dict,
        other => panic!("font file stream missing: {other:?}"),
    }
}

#[test]
fn cff_opentype_program_is_labelled_opentype() {
    let dict = font_file_dict("tests/fixtures/fonts/StandardSymbolsPS.otf");
    assert_eq!(dict.get("Subtype"), Some(&ObjectSerializer::name("OpenType")));
    assert!(!dict.contains_key("Length1"));
}

#[test]
fn truetype_program_keeps_length1_and_no_subtype() {
    let dict = font_file_dict("tests/fixtures/fonts/DejaVuSans.ttf");
    assert!(dict.contains_key("Length1"));
    assert!(!dict.contains_key("Subtype"));
}

#[test]
fn parse_widths_simple() {
    let parsed = parse_widths_string_to_array("[ 36 [ 600 600 ] 65 [ 720 ] ]");
    // Outer is an array of: integer 36, inner-array [600,600], integer 65, inner [720].
    match parsed {
        Object::Array(items) => assert_eq!(items.len(), 4),
        other => panic!("expected array, got {other:?}"),
    }
}

#[test]
fn parse_widths_empty() {
    let parsed = parse_widths_string_to_array("[]");
    match parsed {
        Object::Array(items) => assert!(items.is_empty()),
        other => panic!("expected empty array, got {other:?}"),
    }
}
