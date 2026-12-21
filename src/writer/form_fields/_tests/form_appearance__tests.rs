use super::*;

#[test]
fn test_escape_pdf_string() {
    assert_eq!(escape_pdf_string("Hello"), "Hello");
    assert_eq!(escape_pdf_string("Hello (World)"), "Hello \\(World\\)");
    assert_eq!(escape_pdf_string("Back\\slash"), "Back\\\\slash");
}

/// Every character half an em wide.
fn half_em(_: char) -> f32 {
    500.0
}

fn variable(text: &str, layout: VariableText<'_>) -> String {
    FormAppearanceGenerator::new().variable_text_appearance(
        Rect::new(0.0, 0.0, 200.0, 40.0),
        text,
        "/Helv",
        10.0,
        &layout,
        &half_em,
    )
}

/// The x of each `Tm` / `Td` placement, in order.
fn placements(stream: &str) -> Vec<f32> {
    stream
        .lines()
        .filter_map(|l| {
            let t: Vec<&str> = l.split_whitespace().collect();
            match t.as_slice() {
                [_, _, _, _, x, _, "Tm", ..] => x.parse().ok(),
                [x, _, "Td"] => x.parse().ok(),
                _ => None,
            }
        })
        .collect()
}

/// §12.7.3.3: the text is marked `/Tx BMC … EMC` and drawn in the /DA
/// colour; /Q aligns it.
#[test]
fn test_variable_text_is_marked_coloured_and_aligned() {
    let left = variable(
        "abcd",
        VariableText {
            color_op: "1 0 0 rg",
            ..Default::default()
        },
    );
    assert!(left.contains("/Tx BMC") && left.trim_end().ends_with("EMC"), "{left}");
    assert!(left.contains("1 0 0 rg") && left.contains("(abcd) Tj"), "{left}");
    // "abcd" is 20 wide at 10 pt.
    assert_eq!(placements(&left), [2.0]);
    let centred = variable(
        "abcd",
        VariableText {
            quadding: 1,
            ..Default::default()
        },
    );
    assert_eq!(placements(&centred), [90.0]);
    let right = variable(
        "abcd",
        VariableText {
            quadding: 2,
            ..Default::default()
        },
    );
    assert_eq!(placements(&right), [178.0]);
    assert!(centred.contains("0 g"), "black when /DA gives no colour: {centred}");
}

/// §12.7.4.3: a comb field puts one character centred in each of its
/// MaxLen cells; a password field is not shown; a multiline field breaks
/// at line ends and wraps.
#[test]
fn test_comb_password_and_multiline_layouts() {
    let comb = variable(
        "ab",
        VariableText {
            comb: Some(4),
            ..Default::default()
        },
    );
    // Cells 50 wide, characters 5 wide: 22.5 and 72.5.
    assert_eq!(placements(&comb), [22.5, 72.5]);
    let masked = variable(
        "secret",
        VariableText {
            password: true,
            ..Default::default()
        },
    );
    assert!(!masked.contains("secret") && masked.contains("(******) Tj"), "{masked}");
    let lines = variable(
        "one two three\nfour",
        VariableText {
            multiline: true,
            ..Default::default()
        },
    );
    assert!(lines.contains("(one two three) Tj") && lines.contains("(four) Tj"), "{lines}");
    let wrapped = variable(
        &"word ".repeat(20),
        VariableText {
            multiline: true,
            ..Default::default()
        },
    );
    assert!(placements(&wrapped).len() >= 2, "a long line wraps: {wrapped}");
    let empty = variable("", VariableText::default());
    assert!(empty.contains("/Tx BMC") && !empty.contains("Tj"), "{empty}");
}

#[test]
fn test_text_field_appearance() {
    let gen = FormAppearanceGenerator::new()
        .with_background(1.0, 1.0, 1.0)
        .with_border(1.0, 0.0, 0.0, 0.0);

    let rect = Rect::new(0.0, 0.0, 200.0, 20.0);
    let stream = gen.text_field_appearance(rect, "Hello", "/Helv", 12.0, (0.0, 0.0, 0.0));

    assert!(stream.contains("rg")); // Fill color
    assert!(stream.contains("re")); // Rectangle
    assert!(stream.contains("BT")); // Begin text
    assert!(stream.contains("(Hello)")); // Text
    assert!(stream.contains("ET")); // End text
}

#[test]
fn test_checkbox_on_appearance() {
    let gen = FormAppearanceGenerator::new()
        .with_background(1.0, 1.0, 1.0)
        .with_border(1.0, 0.0, 0.0, 0.0);

    let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
    let stream = gen.checkbox_on_appearance(rect, (0.0, 0.0, 0.0));

    assert!(stream.contains("re")); // Border rectangle
    assert!(stream.contains("m")); // Move to (checkmark start)
    assert!(stream.contains("l")); // Line to (checkmark)
}

#[test]
fn test_checkbox_off_appearance() {
    let gen = FormAppearanceGenerator::new()
        .with_background(1.0, 1.0, 1.0)
        .with_border(1.0, 0.0, 0.0, 0.0);

    let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
    let stream = gen.checkbox_off_appearance(rect);

    assert!(stream.contains("re")); // Border rectangle
                                    // Should not contain checkmark paths
    assert!(!stream.contains("("));
}

#[test]
fn test_radio_on_appearance() {
    let gen = FormAppearanceGenerator::new()
        .with_background(1.0, 1.0, 1.0)
        .with_border(1.0, 0.0, 0.0, 0.0);

    let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
    let stream = gen.radio_on_appearance(rect, (0.0, 0.0, 0.0));

    assert!(stream.contains("c")); // Bezier curves for circle
    assert!(stream.contains("f")); // Fill (for inner circle)
}

#[test]
fn test_radio_off_appearance() {
    let gen = FormAppearanceGenerator::new()
        .with_background(1.0, 1.0, 1.0)
        .with_border(1.0, 0.0, 0.0, 0.0);

    let rect = Rect::new(0.0, 0.0, 15.0, 15.0);
    let stream = gen.radio_off_appearance(rect);

    assert!(stream.contains("c")); // Circle outline
}

#[test]
fn test_button_appearance() {
    let gen = FormAppearanceGenerator::new()
        .with_background(0.85, 0.85, 0.85)
        .with_border(1.0, 0.0, 0.0, 0.0);

    let rect = Rect::new(0.0, 0.0, 80.0, 25.0);
    let stream = gen.button_appearance(rect, "Submit", "/Helv", 12.0, (0.0, 0.0, 0.0));

    assert!(stream.contains("re")); // Background
    assert!(stream.contains("(Submit)")); // Caption
}

#[test]
fn test_circle_path() {
    let path = circle_path(10.0, 10.0, 5.0);

    assert!(path.contains("m")); // Move to
    assert!(path.contains("c")); // Bezier curves
}

#[test]
fn test_empty_text_field() {
    let gen = FormAppearanceGenerator::new().with_background(1.0, 1.0, 1.0);

    let rect = Rect::new(0.0, 0.0, 200.0, 20.0);
    let stream = gen.text_field_appearance(rect, "", "/Helv", 12.0, (0.0, 0.0, 0.0));

    // Should not contain text operations for empty text
    assert!(!stream.contains("BT"));
}

/// A field's text is written in the WinAnsi encoding its `/DR` font
/// declares, not as UTF-8 bytes.
#[test]
fn test_field_text_is_written_as_winansi_bytes() {
    let gen = FormAppearanceGenerator::new();
    let rect = Rect::new(0.0, 0.0, 100.0, 20.0);
    let text = gen.text_field_appearance(rect, "Café", "/Helv", 12.0, (0.0, 0.0, 0.0));
    let button = gen.button_appearance(rect, "Café", "/Helv", 12.0, (0.0, 0.0, 0.0));
    for stream in [text, button] {
        assert!(stream.contains("(Caf\\351)"), "{stream}");
        assert!(!stream.contains('é'), "{stream}");
    }
}

#[test]
fn test_winansi_operand_escapes_delimiters_and_refuses_unencodable_text() {
    assert_eq!(winansi_operand("a)(\\ b").as_deref(), Some("(a\\)\\(\\\\ b)"));
    assert_eq!(winansi_operand("caf\u{e9}").as_deref(), Some("(caf\\351)"));
    assert_eq!(winansi_operand("\u{43f}"), None);
}

#[test]
fn test_a_non_finite_size_or_unknown_font_is_invalid() {
    let style = |font: &'static str, size: f32| WidgetStyle {
        rect: Rect::new(0.0, 0.0, 10.0, 10.0),
        font_name: font,
        font_size: size,
        text_color: (0.0, 0.0, 0.0),
        border: None,
        border_width: 1.0,
        background: None,
    };
    assert!(style("Helv", 12.0).check().is_ok());
    assert!(matches!(style("Helv", f32::NAN).check(), Err(AppearanceFault::Invalid(_))));
    assert!(matches!(style("Helv", f32::INFINITY).check(), Err(AppearanceFault::Invalid(_))));
    assert!(matches!(style("ZaDb", 12.0).check(), Err(AppearanceFault::Invalid(_))));
}
