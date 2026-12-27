use super::*;

fn colours_and_names(content: &ContentUse) -> Vec<String> {
    content
        .steps
        .iter()
        .map(|step| match step {
            ContentStep::DeviceColour(operator, family) => format!("{operator} {family:?}"),
            ContentStep::ColourSpace(name) => format!("space {name}"),
            ContentStep::XObject(name) => format!("draw {name}"),
            ContentStep::InlineImage(dict) => format!("inline {:?}", dict.get("CS")),
        })
        .collect()
}

/// One parse notes every colour, drawn name and inline image, in the order of
/// the content.
#[test]
fn test_a_stream_s_steps_are_noted_in_order() {
    let data = b"1 0 0 rg 0 0 1 RG 0 0 0 1 k 0 0 0 1 K 0.5 g 0.5 G /CS0 cs /CS1 CS /Im1 Do \
                 BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI /Fm1 Do";
    let content = ContentUse::read(data, ContentRead::Drawing);
    assert_eq!(content.unparsed, None);
    assert_eq!(
        colours_and_names(&content),
        [
            "rg operator DeviceRgb",
            "RG operator DeviceRgb",
            "k operator DeviceCmyk",
            "K operator DeviceCmyk",
            "g operator DeviceGray",
            "G operator DeviceGray",
            "space CS0",
            "space CS1",
            "draw Im1",
            "inline Some(Name(\"G\"))",
            "draw Fm1",
        ]
    );
    assert_eq!(content.drawn_names().collect::<Vec<_>>(), ["Im1", "Fm1"]);
    assert_eq!(content.inline_images().count(), 1);
    assert!(!content.has_postscript);
}

#[test]
fn test_the_ps_operator_is_noted() {
    assert!(ContentUse::read(b"q (code) PS Q", ContentRead::Drawing).has_postscript);
}

/// The strings of `Tj`, `TJ`, `'` and `"` go to the font in force; a check
/// that does not ask for the text gets none.
#[test]
fn test_shown_strings_are_kept_by_font_when_asked_for() {
    let data = b"BT (none) Tj /F1 9 Tf (a) Tj (a) Tj [(b) -20 (c)] TJ /F2 9 Tf (d) ' 1 1 (e) \" ET";
    let with_text = ContentUse::read(data, ContentRead::DrawingAndText);
    let strings = |texts: &[&[u8]]| {
        texts
            .iter()
            .map(|text| text.to_vec())
            .collect::<HashSet<_>>()
    };
    let expected = HashMap::from([
        ("F1".to_string(), strings(&[b"a", b"b", b"c"])),
        ("F2".to_string(), strings(&[b"d", b"e"])),
    ]);
    assert_eq!(with_text.shown, expected);
    assert_eq!(ContentUse::read(data, ContentRead::Drawing).shown, HashMap::new());
}

/// What the content repeats is kept once: a stream of a million colour
/// operators leaves a few steps, not a million.
#[test]
fn test_a_repeated_step_is_kept_once() {
    let data = b"0 g /CS0 cs /Fm1 Do 0 g /CS1 cs /CS0 cs /Fm1 Do 1 0 0 rg /CS0 Do 0 g".repeat(50);
    assert_eq!(
        colours_and_names(&ContentUse::read(&data, ContentRead::Drawing)),
        [
            "g operator DeviceGray",
            "space CS0",
            "draw Fm1",
            "space CS1",
            "rg operator DeviceRgb",
            "draw CS0",
        ]
    );
}

/// An inline image is kept once for each set of the entries a check asks for,
/// and without the others, however many the content draws.
#[test]
fn test_inline_images_that_differ_in_nothing_asked_for_are_kept_once() {
    let data =
        b"BI /W 1 /H 1 /BPC 8 /CS /G ID \x00 EI BI /W 1 /H 1 /BPC 8 /CS /RGB ID \x00\x00\x00 EI \
                 BI /W 2 /H 1 /BPC 8 /CS /G ID \x00\x00 EI "
            .repeat(50);
    let content = ContentUse::read(&data, ContentRead::Drawing);
    let image = |space: &str| {
        HashMap::from([
            ("BPC".to_string(), Object::Integer(8)),
            ("CS".to_string(), Object::Name(space.to_string())),
        ])
    };
    assert_eq!(content.inline_images().collect::<Vec<_>>(), [&image("G"), &image("RGB")]);
}

/// Two dictionaries with the same entries are the same, in whatever order each
/// keeps them.
#[test]
fn test_equal_dictionaries_of_inline_images_are_one_kind() {
    let data = b"BI /CS << /A 1 /B 1 /C 1 /D 1 /E 1 /F 1 /G 1 /H 1 >> ID x EI ".repeat(50);
    let content = ContentUse::read(&data, ContentRead::Drawing);
    let space = "ABCDEFGH"
        .chars()
        .map(|key| (key.to_string(), Object::Integer(1)))
        .collect();
    let image = HashMap::from([("CS".to_string(), Object::Dictionary(space))]);
    assert_eq!(content.inline_images().collect::<Vec<_>>(), [&image]);
}

/// `3.0` is not the integer `3`, and a check of the bits per component takes
/// only the integer: neither hides the other.
#[test]
fn test_inline_images_whose_numbers_differ_in_type_are_two_kinds() {
    let data = b"BI /BPC 3.0 /CS [/I << /N 3 >>] ID x EI BI /BPC 3 /CS [/I << /N 3 >>] ID x EI \
                 BI /BPC 3 /CS [/I << /N 3.0 >>] ID x EI ";
    let content = ContentUse::read(data, ContentRead::Drawing);
    let image = |bits: Object, components: Object| {
        let space = HashMap::from([("N".to_string(), components)]);
        let space = Object::Array(vec![Object::Name("I".to_string()), Object::Dictionary(space)]);
        HashMap::from([("BPC".to_string(), bits), ("CS".to_string(), space)])
    };
    assert_eq!(
        content.inline_images().collect::<Vec<_>>(),
        [
            &image(Object::Real(3.0), Object::Integer(3)),
            &image(Object::Integer(3), Object::Integer(3)),
            &image(Object::Integer(3), Object::Real(3.0)),
        ]
    );
}
