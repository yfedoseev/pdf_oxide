use super::*;

#[test]
fn test_page_labels_builder() {
    let labels = PageLabelsBuilder::new()
        .roman_lower(0)
        .decimal(4)
        .prefixed(7, "A-", 8)
        .build();

    let dict = labels.as_dict().unwrap();
    let nums = dict.get("Nums").unwrap().as_array().unwrap();

    // Should have 6 entries: 3 pairs of (index, dict)
    assert_eq!(nums.len(), 6);

    // First range: page 0, roman lower
    assert_eq!(nums[0].as_integer(), Some(0));
    let dict1 = nums[1].as_dict().unwrap();
    assert_eq!(dict1.get("S").unwrap().as_name(), Some("r"));

    // Second range: page 4, decimal
    assert_eq!(nums[2].as_integer(), Some(4));
    let dict2 = nums[3].as_dict().unwrap();
    assert_eq!(dict2.get("S").unwrap().as_name(), Some("D"));

    // Third range: page 7, prefixed decimal
    assert_eq!(nums[4].as_integer(), Some(7));
    let dict3 = nums[5].as_dict().unwrap();
    assert_eq!(dict3.get("S").unwrap().as_name(), Some("D"));
    assert_eq!(dict3.get("P").unwrap().as_string(), Some("A-".as_bytes()));
    assert_eq!(dict3.get("St").unwrap().as_integer(), Some(8));
}

#[test]
fn test_range_to_object_minimal() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::Decimal);
    let obj = range_to_object(&range);
    let dict = obj.as_dict().unwrap();

    // Should have /S but no /St or /P since defaults are used
    assert!(dict.contains_key("S"));
    assert!(!dict.contains_key("St")); // Default 1
    assert!(!dict.contains_key("P")); // No prefix
}

#[test]
fn test_range_to_object_full() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::RomanUpper)
        .with_prefix("Chapter-")
        .with_start_value(5);
    let obj = range_to_object(&range);
    let dict = obj.as_dict().unwrap();

    assert_eq!(dict.get("S").unwrap().as_name(), Some("R"));
    assert_eq!(dict.get("P").unwrap().as_string(), Some("Chapter-".as_bytes()));
    assert_eq!(dict.get("St").unwrap().as_integer(), Some(5));
}
