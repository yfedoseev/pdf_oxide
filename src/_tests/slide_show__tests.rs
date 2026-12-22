use super::*;
use crate::object::Object;
use std::collections::HashMap;

fn dict(entries: &[(&str, &str)]) -> HashMap<String, Object> {
    entries
        .iter()
        .map(|(k, v)| (k.to_string(), Object::Name(v.to_string())))
        .collect()
}

#[test]
fn test_only_embedded_slide_shows_are_presented() {
    assert!(is_embedded_slide_show(&dict(&[("Type", "SlideShow"), ("Subtype", "Embedded")])));
    assert!(!is_embedded_slide_show(&dict(&[("Type", "SlideShow"), ("Subtype", "Other")])));
    assert!(!is_embedded_slide_show(&dict(&[("Type", "Filespec")])));
    assert!(!is_embedded_slide_show(&dict(&[("Subtype", "Embedded")])));
}
