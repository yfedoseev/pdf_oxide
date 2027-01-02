use super::*;

fn around(content: &str) -> (String, String) {
    let isolation = Isolation::of(content.as_bytes());
    assert!(!isolation.is_unsure, "{content}");
    text_of(isolation)
}

fn text_of(isolation: Isolation) -> (String, String) {
    let text = |operators| String::from_utf8(operators).unwrap();
    (text(isolation.begin), text(isolation.end))
}

fn pair(begin: &str, end: &str) -> (String, String) {
    (begin.to_string(), end.to_string())
}

#[test]
fn test_content_that_leaves_something_set_stands_between_q_and_q() {
    let plain = pair("q\n", "\nQ\n");
    assert_eq!(around(""), plain);
    assert_eq!(around("q 2 0 0 2 0 0 cm Q"), plain);
    assert_eq!(around("2 0 0 2 0 0 cm"), plain);
    // Each `q` that is left open gets its `Q`.
    assert_eq!(around("2 0 0 2 0 0 cm q q"), pair("q\n", "\nQ\nQ\nQ\n"));
}

#[test]
fn test_what_the_content_leaves_open_is_closed() {
    assert_eq!(around("q BT (q) Tj"), pair("q\n", "\nET\nQ\nQ\n"));
    assert_eq!(around("BT (a) Tj ET /A BMC EMC EMC"), pair("q\n", "\nQ\n"));
    assert_eq!(around("/A BMC /OC /L BDC EMC /B BMC"), pair("q\n", "\nEMC\nEMC\nQ\n"));
    // The one that began last ends first.
    assert_eq!(around("BT /A BMC (a) Tj"), pair("q\n", "\nEMC\nET\nQ\n"));
    assert_eq!(around("/A BMC BT (a) Tj"), pair("q\n", "\nET\nEMC\nQ\n"));
    assert_eq!(around("0 0 5 5 re f 0 0 9 9 re"), pair("q\n", "\nn\nQ\n"));
    assert_eq!(around("0 0 5 5 re W n"), pair("q\n", "\nQ\n"));
}

/// As long as nothing was changed, the state that the `Q` restores is the one it finds.
#[test]
fn test_a_q_too_many_gets_its_own_before_the_content() {
    assert_eq!(around("Q"), pair("q\nq\n", "\nQ\n"));
    assert_eq!(around("q 1 g Q BT (a) Tj ET Q Q 2 0 0 2 0 0 cm"), pair("q\nq\nq\n", "\nQ\n"));
    assert_eq!(around("Q 2 0 0 2 0 0 cm q"), pair("q\nq\n", "\nQ\nQ\n"));
}

/// The state is set back then, not restored: only a clip and an `ExtGState` stay.
#[test]
fn test_content_that_a_q_too_many_would_change_is_left_as_it_is() {
    let set_back = |before: &str| {
        let state = "0 g 0 G 1 w 0 J 0 j 10 M [] 0 d 0 Tc 0 Tw 100 Tz 0 TL 0 Ts 0 Tr";
        pair("", &format!("\n{before}{state}\n"))
    };
    assert_eq!(around("1 g Q"), set_back(""));
    assert_eq!(around("BT 3 Tr /F1 12 Tf (a) Tj ET Q"), set_back(""));
    assert_eq!(around("2 0 0 4 6 8 cm Q"), set_back("0.5 0 0 0.25 -3 -2 cm\n"));
    assert_eq!(
        around("2 0 0 4 6 8 cm Q q 3 0 0 3 0 0 cm"),
        set_back("Q\n0.5 0 0 0.25 -3 -2 cm\n")
    );
}

#[test]
fn test_what_can_still_hide_a_drawing_is_told() {
    for content in [
        // Nothing leads back from a coordinate system without an area.
        "0 0 0 0 0 0 cm Q",
        "0 0 5 5 re W n Q",
        "/G gs Q",
        "BT 7 Tr (a) Tj ET Q",
    ] {
        assert!(Isolation::of(content.as_bytes()).is_unsure, "{content}");
    }
}

/// What comes after such content would be a part of what has no end, which is left out.
#[test]
fn test_content_that_ends_within_an_operand_is_cut_before_it() {
    for unended in [
        "(b",
        "(b)) (a",
        "(b\\",
        "<41",
        "[1 (b)",
        "[1 (b",
        "[1 (b]",
        "[(a) (b]",
        "/A << /B 1",
        "/A << /B (b>>",
        "1 2 [1 } (b]",
        "BI /W 1 /H 1 /BPC 8 /CS /G ID x",
        "BI /W 1 /H 1 /BPC 8 /CS /G ID xxxxEIxx",
        // Read as a dictionary to the end: what stands in it is not drawn.
        "<< /B 1 BDC 0 0 1 rg 10 10 80 80 re f",
        "/A << /B 1 BDC 0 0 1 rg 10 10 80 80 re f",
    ] {
        let drawn = "q 0 0 5 5 re f";
        let content = format!("{drawn} {unended}");
        let isolation = Isolation::of(content.as_bytes());
        assert!(!isolation.is_unsure && isolation.leaves_something, "{unended}");
        let paints = |content: &[u8]| {
            let operators = crate::content::parse_content_stream(content).expect("operators");
            let is_fill = |op: &&Operator| matches!(op, Operator::Fill);
            operators.iter().filter(is_fill).count()
        };
        assert_eq!(paints(content.as_bytes()), 1, "{unended}");
        let whole = isolation.between(content.as_bytes(), b"1 g");
        let whole = String::from_utf8(whole).expect("text");
        let kept = whole.replace("re f \n", "re f\n");
        assert_eq!(kept, format!("q\n{drawn}\nQ\nQ\n1 g"), "{unended}");
    }
    // Malformed, but with an end.
    for ended in [
        "<4x> Tj",
        "[1 ) 2] TJ",
        "[1 [2]]",
        "/A << /B 1 >>",
        "/A << /B [1 >>",
        "BI /W 1 /H 1 /BPC 8 /CS /G ID x EI",
        "BI /W 1 /H 1 /BPC 8 /CS /G ID xEI",
        "/A << /B ) >> BDC EMC",
    ] {
        assert_eq!(around(ended), pair("q\n", "\nQ\n"), "{ended}");
    }
}

/// What follows is drawn by this library, and can be taken for a part of the operand by another.
#[test]
fn test_content_after_a_broken_operand_is_kept_and_told() {
    for broken in ["[3 0 d", "BI /W 1 /H 1 /BPC 8"] {
        let content = format!("{broken} 0 0 1 rg 10 10 80 80 re f");
        let isolation = Isolation::of(content.as_bytes());
        assert!(isolation.is_unsure, "{broken}");
        assert_eq!(isolation.kept, content.len(), "{broken}");
    }
    assert!(Isolation::of(b"BI /W 1 /H 1 /BPC 8").is_unsure);
}

/// An operator that is only found by the parser of whole streams counts as well.
#[test]
fn test_what_malformed_content_leaves_open_is_closed() {
    assert_eq!(around("q { BT (a) Tj"), pair("q\n", "\nET\nQ\nQ\n"));
}
