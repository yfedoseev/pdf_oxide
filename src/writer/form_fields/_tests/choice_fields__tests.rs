use super::*;

#[test]
fn test_choice_option() {
    let opt = ChoiceOption::new("USA");
    assert_eq!(opt.display, "USA");
    assert_eq!(opt.export, "USA");

    let opt2 = ChoiceOption::new_with_export("United States", "USA");
    assert_eq!(opt2.display, "United States");
    assert_eq!(opt2.export, "USA");
}

#[test]
fn test_combo_box_new() {
    let combo = ComboBoxWidget::new("country", Rect::new(72.0, 700.0, 150.0, 20.0));

    assert_eq!(combo.name, "country");
    assert!(combo.flags.contains(ChoiceFieldFlags::COMBO));
}

#[test]
fn test_combo_box_with_options() {
    let combo = ComboBoxWidget::new("country", Rect::new(72.0, 700.0, 150.0, 20.0))
        .with_options(vec!["USA", "Canada", "UK"])
        .with_value("USA");

    assert_eq!(combo.options.len(), 3);
    assert_eq!(combo.value, Some("USA".to_string()));
}

#[test]
fn test_combo_box_editable() {
    let combo = ComboBoxWidget::new("country", Rect::new(72.0, 700.0, 150.0, 20.0)).editable();

    assert!(combo.flags.contains(ChoiceFieldFlags::EDIT));
}

#[test]
fn test_combo_box_build_field_dict() {
    let combo = ComboBoxWidget::new("country", Rect::new(72.0, 700.0, 150.0, 20.0))
        .with_options(vec!["USA", "Canada"])
        .with_value("USA")
        .required();

    let dict = combo.build_field_dict();

    assert_eq!(dict.get("FT"), Some(&Object::Name("Ch".to_string())));
    assert!(dict.contains_key("Opt"));
    assert!(dict.contains_key("V"));
    assert!(dict.contains_key("Ff"));
    assert!(dict.contains_key("DA"));
}

#[test]
fn test_list_box_new() {
    let list = ListBoxWidget::new("interests", Rect::new(72.0, 600.0, 150.0, 80.0));

    assert_eq!(list.name, "interests");
    assert!(!list.flags.contains(ChoiceFieldFlags::COMBO));
}

#[test]
fn test_list_box_multi_select() {
    let list = ListBoxWidget::new("interests", Rect::new(72.0, 600.0, 150.0, 80.0))
        .with_options(vec!["Sports", "Music", "Art"])
        .multi_select()
        .with_values(vec!["Sports", "Music"]);

    assert!(list.flags.contains(ChoiceFieldFlags::MULTI_SELECT));
    assert_eq!(list.values.len(), 2);
}

#[test]
fn test_list_box_build_field_dict() {
    let list = ListBoxWidget::new("items", Rect::new(72.0, 600.0, 150.0, 80.0))
        .with_options(vec!["A", "B", "C"])
        .with_value("A")
        .with_top_index(0);

    let dict = list.build_field_dict();

    assert_eq!(dict.get("FT"), Some(&Object::Name("Ch".to_string())));
    assert!(dict.contains_key("Opt"));
    assert!(dict.contains_key("V"));
    assert!(dict.contains_key("TI"));
}

#[test]
fn test_list_box_multi_value_dict() {
    let list = ListBoxWidget::new("items", Rect::new(72.0, 600.0, 150.0, 80.0))
        .with_options(vec!["A", "B", "C"])
        .multi_select()
        .with_values(vec!["A", "B"]);

    let dict = list.build_field_dict();

    // Multiple values should be an array
    if let Some(Object::Array(arr)) = dict.get("V") {
        assert_eq!(arr.len(), 2);
    } else {
        panic!("Expected V to be an array for multi-select");
    }
}

#[test]
fn test_combo_widget_dict() {
    let combo = ComboBoxWidget::new("test", Rect::new(72.0, 700.0, 150.0, 20.0))
        .with_tooltip("Select a value")
        .with_border_color(0.0, 0.0, 1.0);

    let page_ref = ObjectRef::new(10, 0);
    let dict = combo.build_widget_dict(page_ref);

    assert_eq!(dict.get("Type"), Some(&Object::Name("Annot".to_string())));
    assert_eq!(dict.get("Subtype"), Some(&Object::Name("Widget".to_string())));
    assert!(dict.contains_key("TU"));
    assert!(dict.contains_key("MK"));
}

#[test]
fn test_choice_option_pairs() {
    let combo = ComboBoxWidget::new("status", Rect::new(72.0, 700.0, 150.0, 20.0))
        .with_choice_options(vec![
            ChoiceOption::new_with_export("Active", "1"),
            ChoiceOption::new_with_export("Inactive", "0"),
        ]);

    let dict = combo.build_field_dict();

    if let Some(Object::Array(opts)) = dict.get("Opt") {
        // Each option should be an array [export, display]
        if let Object::Array(first) = &opts[0] {
            assert_eq!(first.len(), 2);
        } else {
            panic!("Expected option to be array for export/display pair");
        }
    }
}

fn opt_displays(dict: &HashMap<String, Object>) -> Vec<String> {
    let Some(Object::Array(opts)) = dict.get("Opt") else {
        panic!("no /Opt");
    };
    opts.iter()
        .map(|o| match o {
            Object::Array(pair) => String::from_utf8_lossy(pair[1].as_string().unwrap()).into(),
            other => String::from_utf8_lossy(other.as_string().unwrap()).into(),
        })
        .collect()
}

#[test]
fn test_sorted_combo_box_orders_opt_by_display_text() {
    let combo = ComboBoxWidget::new("c", Rect::new(72.0, 700.0, 150.0, 20.0))
        .with_choice_options(vec![
            ChoiceOption::new_with_export("zebra", "1"),
            ChoiceOption::new_with_export("Apple", "2"),
            ChoiceOption::new_with_export("Mango", "3"),
        ])
        .sorted();
    assert_eq!(opt_displays(&combo.build_field_dict()), ["Apple", "Mango", "zebra"]);
}

#[test]
fn test_sorted_list_box_selected_indices_follow_the_sorted_order() {
    let list = ListBoxWidget::new("l", Rect::new(72.0, 600.0, 150.0, 60.0))
        .with_options(vec!["Zebra", "Apple", "Mango"])
        .multi_select()
        .with_values(vec!["Mango", "Zebra"])
        .sorted();
    let dict = list.build_field_dict();
    assert_eq!(opt_displays(&dict), ["Apple", "Mango", "Zebra"]);
    assert_eq!(
        dict.get("I"),
        Some(&Object::Array(vec![Object::Integer(1), Object::Integer(2)]))
    );
}

#[test]
fn test_unsorted_choice_fields_keep_insertion_order() {
    let combo = ComboBoxWidget::new("c", Rect::new(72.0, 700.0, 150.0, 20.0))
        .with_options(vec!["Zebra", "Apple"]);
    assert_eq!(opt_displays(&combo.build_field_dict()), ["Zebra", "Apple"]);
}
