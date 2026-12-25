use super::*;

fn ops(content: &[u8]) -> Vec<Operator> {
    parse_content_stream(content).unwrap()
}

#[test]
fn test_an_operator_binds_its_last_operands() {
    assert!(matches!(ops(b"9 10 20 m")[..], [Operator::MoveTo { x, y }] if x == 10.0 && y == 20.0));
    assert!(matches!(
        ops(b"1 1 0 0 rg")[..],
        [Operator::SetFillRgb { r, g, b }] if r == 1.0 && g == 0.0 && b == 0.0
    ));
}

#[test]
fn test_an_operator_short_of_operands_is_skipped() {
    assert!(matches!(&ops(b"0.5 rg")[..], [Operator::Other { name, .. }] if name == "rg"));
    assert!(matches!(&ops(b"2 0 0 2 cm")[..], [Operator::Other { name, .. }] if name == "cm"));
}

#[test]
fn test_an_operator_given_the_wrong_kind_of_operand_is_skipped() {
    assert!(matches!(&ops(b"0 (x) 1 rg")[..], [Operator::Other { name, .. }] if name == "rg"));
    assert!(matches!(&ops(b"12 /F1 Tf")[..], [Operator::Other { name, .. }] if name == "Tf"));
}

/// A rendering mode outside 0 to 7, or not an integer, names no mode: the
/// operator is skipped, in a text object or out of one.
#[test]
fn test_a_rendering_mode_outside_its_range_is_skipped() {
    assert!(matches!(&ops(b"2 Tr")[..], [Operator::Tr { render: 2 }]));
    for bad in [&b"9 Tr"[..], b"-1 Tr", b"1.5 Tr", b"300 Tr"] {
        assert!(
            matches!(&ops(bad)[..], [Operator::Other { name, .. }] if name == "Tr"),
            "{:?}",
            String::from_utf8_lossy(bad)
        );
    }
    let in_text = ops(b"BT 1 Tr 9 Tr (x) Tj ET");
    assert!(in_text
        .iter()
        .any(|o| matches!(o, Operator::Tr { render: 1 })));
    assert!(!in_text
        .iter()
        .any(|o| matches!(o, Operator::Tr { render } if *render != 1)));
}

#[test]
fn test_a_text_operator_binds_its_last_operands() {
    let parsed = ops(b"BT 5 72 700 Td ET");
    assert!(
        parsed
            .iter()
            .any(|op| matches!(op, Operator::Td { tx, ty } if *tx == 72.0 && *ty == 700.0)),
        "{parsed:?}"
    );
}

#[test]
fn test_the_byte_fast_path_takes_exactly_its_operands() {
    assert_eq!(parse_floats::<2>(b"9 10 20"), None);
    assert_eq!(parse_floats::<2>(b" 10 20 "), Some([10.0, 20.0]));
    assert_eq!(parse_floats_str::<2>(b"9 10 20"), None);
}

/// The parser reads `J` and `j` in three places: with paths, in a text object
/// and among any other operators.
#[test]
fn test_a_line_style_is_the_same_wherever_it_is_read() {
    for (written, style) in [("1", 1), ("1.0", 1), ("2", 2), ("-1", 255), ("300", 255)] {
        let line = format!("{written} J {written} j");
        for content in [
            line.clone(),
            format!("0 0 m {line} 5 5 l S"),
            format!("BT {line} ET"),
        ] {
            let styles: Vec<_> = ops(content.as_bytes())
                .iter()
                .filter_map(|op| match op {
                    Operator::SetLineCap { cap_style } => Some(("J", *cap_style)),
                    Operator::SetLineJoin { join_style } => Some(("j", *join_style)),
                    _ => None,
                })
                .collect();
            assert_eq!(styles, [("J", style), ("j", style)], "{content}");
        }
    }
}
