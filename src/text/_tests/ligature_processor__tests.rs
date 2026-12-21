use super::*;

#[test]
fn test_get_ligature_components_all_ligatures() {
    assert_eq!(get_ligature_components('ﬀ'), Some("ff"));
    assert_eq!(get_ligature_components('ﬁ'), Some("fi"));
    assert_eq!(get_ligature_components('ﬂ'), Some("fl"));
    assert_eq!(get_ligature_components('ﬃ'), Some("ffi"));
    assert_eq!(get_ligature_components('ﬄ'), Some("ffl"));
}

#[test]
fn test_get_ligature_components_non_ligatures() {
    assert_eq!(get_ligature_components('a'), None);
    assert_eq!(get_ligature_components('A'), None);
    assert_eq!(get_ligature_components('1'), None);
    assert_eq!(get_ligature_components(' '), None);
}

#[test]
fn test_expand_ligature_fi() {
    let result = expand_ligature_to_chars('ﬁ', 500.0);
    assert_eq!(result.len(), 2);
    assert_eq!(result[0], ('f', 250.0));
    assert_eq!(result[1], ('i', 250.0));
}

#[test]
fn test_expand_ligature_ffl() {
    let result = expand_ligature_to_chars('ﬄ', 600.0);
    assert_eq!(result.len(), 3);
    assert_eq!(result[0], ('f', 200.0));
    assert_eq!(result[1], ('f', 200.0));
    assert_eq!(result[2], ('l', 200.0));
}

#[test]
fn test_expand_non_ligature() {
    let result = expand_ligature_to_chars('a', 400.0);
    assert!(result.is_empty());
}

#[test]
fn test_ligature_decision_no_next_char() {
    let char_info = CharacterInfo {
        code: 0xFB01,
        glyph_id: Some(1),
        width: 500.0,
        x_position: 0.0,
        tj_offset: None,
        font_size: 12.0,
        is_ligature: true,
        original_ligature: None,
        protected_from_split: false,
    };

    let context = BoundaryContext::new(12.0);
    let decision = LigatureDecisionMaker::decide(&char_info, &context, None);

    assert_eq!(decision, LigatureDecision::Keep);
}

#[test]
fn test_ligature_decision_large_tj_offset() {
    let ligature = CharacterInfo {
        code: 0xFB01,
        glyph_id: Some(1),
        width: 500.0,
        x_position: 0.0,
        tj_offset: None,
        font_size: 12.0,
        is_ligature: true,
        original_ligature: None,
        protected_from_split: false,
    };

    let next = CharacterInfo {
        code: 0x63,
        glyph_id: Some(2),
        width: 400.0,
        x_position: 500.0,
        tj_offset: Some(-150),
        font_size: 12.0,
        is_ligature: false,
        original_ligature: None,
        protected_from_split: false,
    };

    let context = BoundaryContext::new(12.0);
    let decision = LigatureDecisionMaker::decide(&ligature, &context, Some(&next));

    assert_eq!(decision, LigatureDecision::Split);
}

#[test]
fn test_ligature_decision_large_gap() {
    let ligature = CharacterInfo {
        code: 0xFB01,
        glyph_id: Some(1),
        width: 500.0,
        x_position: 0.0,
        tj_offset: None,
        font_size: 12.0,
        is_ligature: true,
        original_ligature: None,
        protected_from_split: false,
    };

    let next = CharacterInfo {
        code: 0x61,
        glyph_id: Some(2),
        width: 400.0,
        x_position: 510.0, // Gap of 10.0 (>= 6.0 threshold)
        tj_offset: None,
        font_size: 12.0,
        is_ligature: false,
        original_ligature: None,
        protected_from_split: false,
    };

    let context = BoundaryContext::new(12.0);
    let decision = LigatureDecisionMaker::decide(&ligature, &context, Some(&next));

    assert_eq!(decision, LigatureDecision::Split);
}

#[test]
fn test_ligature_decision_keep() {
    let ligature = CharacterInfo {
        code: 0xFB01,
        glyph_id: Some(1),
        width: 500.0,
        x_position: 0.0,
        tj_offset: None,
        font_size: 12.0,
        is_ligature: true,
        original_ligature: None,
        protected_from_split: false,
    };

    let next = CharacterInfo {
        code: 0x6E,
        glyph_id: Some(2),
        width: 400.0,
        x_position: 500.0, // No gap, no TJ offset
        tj_offset: None,
        font_size: 12.0,
        is_ligature: false,
        original_ligature: None,
        protected_from_split: false,
    };

    let context = BoundaryContext::new(12.0);
    let decision = LigatureDecisionMaker::decide(&ligature, &context, Some(&next));

    assert_eq!(decision, LigatureDecision::Keep);
}
