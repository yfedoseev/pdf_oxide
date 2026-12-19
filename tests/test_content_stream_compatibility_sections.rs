//! Compatibility sections, marked-content points and operand counts in a
//! content stream follow Annex A.
//!
//! ISO 32000-1:2008 §7.8.2: an operator a reader does not recognise is an
//! error, except inside a compatibility section, `BX` … `EX` (Table 32),
//! where it "shall be ignored without error". §14.6: `MP` and `DP` mark a
//! point in the stream, as `BMC` and `BDC` mark a sequence. `BX`, `EX`, `MP`
//! and `DP` were all parsed as unknown operators, nothing told an unknown
//! operator outside a section from one inside, and the painting, clipping
//! and line-style operators took any number of operands.

use pdf_oxide::content::parser::validate_content_stream;
use pdf_oxide::content::{parse_content_stream, Operator};
use pdf_oxide::object::Object;

#[test]
fn test_an_unknown_operator_is_an_error_outside_a_compatibility_section() {
    assert!(validate_content_stream(b"0 0 m 100 100 l S").is_ok());
    assert!(validate_content_stream(b"0 0 m 100 100 l XYZ S").is_err());
    assert!(validate_content_stream(b"BX 0 0 m 100 100 l XYZ S EX").is_ok());
}

#[test]
fn test_compatibility_sections_must_balance() {
    assert!(validate_content_stream(b"BX 0 0 m").is_err());
    assert!(validate_content_stream(b"0 0 m EX").is_err());
    assert!(validate_content_stream(b"BX BX XYZ EX EX").is_ok());
}

#[test]
fn test_painting_and_line_style_operators_take_their_operand_counts() {
    assert!(validate_content_stream(b"0 0 m 1 1 l 1 f").is_err());
    assert!(validate_content_stream(b"0 0 m 1 1 l 1 S").is_err());
    assert!(validate_content_stream(b"2 w 0 J [3 1] 0 d 0 0 m 1 1 l S").is_ok());
    assert!(validate_content_stream(b"w").is_err());
}

#[test]
fn test_compatibility_and_point_operators_are_parsed() {
    let ops = parse_content_stream(b"BX EX /P MP /Span << /MCID 0 >> DP").unwrap();
    assert!(matches!(ops[0], Operator::BeginCompatibility), "{ops:?}");
    assert!(matches!(ops[1], Operator::EndCompatibility), "{ops:?}");
    assert!(matches!(&ops[2], Operator::MarkedContentPoint { tag } if tag == "P"), "{ops:?}");
    match &ops[3] {
        Operator::MarkedContentPointDict { tag, properties } => {
            assert_eq!(tag, "Span");
            assert!(matches!(properties.as_ref(), Object::Dictionary(_)));
        },
        other => panic!("{other:?}"),
    }
}
