//! A page-label tree has an entry for the first page.
//!
//! ISO 32000-1 Table 28: the page-label number tree "shall include a value for
//! page index 0". The builder wrote the ranges it was given, so labels starting
//! at the fourth page (roman front matter after a cover) left pages 0–2
//! without a label. The pages before the first range are labelled as a reader
//! with no labels shows them: decimal from 1.

use pdf_oxide::object::Object;
use pdf_oxide::writer::PageLabelsBuilder;

#[test]
fn test_labels_starting_later_gain_a_decimal_range_at_page_zero() {
    let tree = PageLabelsBuilder::new().roman_lower(3).decimal(8).build();
    let nums = tree
        .as_dict()
        .unwrap()
        .get("Nums")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(nums[0], Object::Integer(0), "no entry for page index 0: {nums:?}");
    let first = nums[1].as_dict().unwrap();
    assert_eq!(first.get("S"), Some(&Object::Name("D".into())));
    assert_eq!(nums[2], Object::Integer(3), "the caller's ranges follow: {nums:?}");
}

#[test]
fn test_labels_starting_at_page_zero_are_left_as_given() {
    let tree = PageLabelsBuilder::new().roman_lower(0).decimal(4).build();
    let nums = tree
        .as_dict()
        .unwrap()
        .get("Nums")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(nums.len(), 4);
    assert_eq!(nums[0], Object::Integer(0));
    assert_eq!(nums[1].as_dict().unwrap().get("S"), Some(&Object::Name("r".into())));
}
