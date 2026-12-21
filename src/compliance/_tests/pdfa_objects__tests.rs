use super::*;

#[test]
fn test_cmap_wmode_reads_the_programs_writing_mode() {
    assert_eq!(cmap_wmode(b"/CMapName /X def /WMode 1 def"), Some(1));
    assert_eq!(cmap_wmode(b"/CMapName /X def"), None);
}

#[test]
fn test_predefined_cmaps_include_identity_and_unicode_cmaps() {
    assert!(PREDEFINED_CMAPS.contains(&"Identity-H"));
    assert!(PREDEFINED_CMAPS.contains(&"UniJIS-UTF16-V"));
    assert!(!PREDEFINED_CMAPS.contains(&"Custom-H"));
}
