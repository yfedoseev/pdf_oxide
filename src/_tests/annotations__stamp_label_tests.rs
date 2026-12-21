#[test]
fn test_stamp_label_spells_out_the_standard_names() {
    assert_eq!(super::stamp_label("NotForPublicRelease"), Some("NOT FOR PUBLIC RELEASE"));
    assert_eq!(super::stamp_label("Draft"), Some("DRAFT"));
}

#[test]
fn test_stamp_label_has_no_label_for_another_name() {
    assert_eq!(super::stamp_label("Custom"), None);
    assert_eq!(super::stamp_label("draft"), None);
}
