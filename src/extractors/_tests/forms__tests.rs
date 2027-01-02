use super::*;

/// A field whose widget is a kid takes /Rect, /MK and /BS from it.
#[test]
fn test_widget_entries_from_a_kid_widget() {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Annots [5 0 R] >>",
        "<< /FT /Tx /T (f) /Kids [5 0 R] >>",
        "<< /Parent 4 0 R /Subtype /Widget /Rect [1 2 3 4] /BS << /W 3 >> >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let fields = FormExtractor::extract_fields(&doc).unwrap();
    let f = fields.iter().find(|f| f.full_name == "f").unwrap();
    assert_eq!(f.bounds, Some([1.0, 2.0, 3.0, 4.0]));
    assert_eq!(f.border_style.as_ref().map(|b| b.width), Some(3.0));
}

/// A field's own entry overrides its ancestor's; the others are kept,
/// and keys outside the inheritable set are not recorded.
#[test]
fn test_inherited_entries_overlay_by_key() {
    let mut parent = Inherited::default();
    parent.set("FT", Object::Name("Tx".to_string()).into());
    parent.set("Q", Object::Integer(1).into());
    let mut child = parent.clone();
    child.set("Q", Object::Integer(2).into());
    child.set("Opt", Object::Integer(9).into());
    assert_eq!(child.get("FT"), Some(&Object::Name("Tx".to_string())));
    assert_eq!(child.get("Q"), Some(&Object::Integer(2)));
    assert_eq!(parent.get("Q"), Some(&Object::Integer(1)));
    assert_eq!(child.get("Opt"), None);
}

#[test]
fn test_parse_field_type() {
    assert_eq!(FormExtractor::parse_field_type("Btn"), FieldType::Button);
    assert_eq!(FormExtractor::parse_field_type("Tx"), FieldType::Text);
    assert_eq!(FormExtractor::parse_field_type("Ch"), FieldType::Choice);
    assert_eq!(FormExtractor::parse_field_type("Sig"), FieldType::Signature);
    assert!(matches!(FormExtractor::parse_field_type("Unknown"), FieldType::Unknown(_)));
}

/// A selected button whose export value is `/No` reports that value, not
/// `Boolean(false)`.
///
/// §12.7.4.2.3 reserves exactly one off-state name: the off appearance
/// "shall be stored … under the name **Off**", while "**Yes** **should** be
/// used as the name for the on state". `Off` is a *shall*, `Yes` only a
/// *should* — so `/No` is as legitimate an on-state as `/Yes`, and `/V` is
/// an appearance-state selector rather than a boolean.
#[test]
fn test_a_selected_no_button_reports_its_export_value() {
    let obj = Object::Name("No".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(
        matches!(value, FieldValue::Name(ref n) if n == "No"),
        "a /No on-state must keep its name, not collapse to false: {value:?}"
    );
}

/// Only `/Off` means unselected. Every other name is an export value.
#[test]
fn test_only_off_means_unselected() {
    let off =
        FormExtractor::parse_field_value(&Object::Name("Off".to_string()), &FieldType::Button);
    assert!(matches!(off, FieldValue::Boolean(false)), "{off:?}");

    for name in ["No", "Nein", "2", "Choice1", "off"] {
        let v =
            FormExtractor::parse_field_value(&Object::Name(name.to_string()), &FieldType::Button);
        assert!(
            matches!(v, FieldValue::Name(ref n) if n == name),
            "/{name} is an export value, not the reserved off state: {v:?}"
        );
    }
}

/// The guard against over-fixing: existing callers depend on the two
/// conventional on-state names still reporting true.
#[test]
fn test_yes_and_on_still_report_true() {
    for name in ["Yes", "On"] {
        let v =
            FormExtractor::parse_field_value(&Object::Name(name.to_string()), &FieldType::Button);
        assert!(matches!(v, FieldValue::Boolean(true)), "/{name}: {v:?}");
    }
}

/// The assertion the issue is actually about: a selected `/No` must be
/// distinguishable from a field nobody answered.
#[test]
fn test_an_unset_button_is_distinguishable_from_a_selected_no() {
    let selected =
        FormExtractor::parse_field_value(&Object::Name("No".to_string()), &FieldType::Button);
    let unset =
        FormExtractor::parse_field_value(&Object::Name("Off".to_string()), &FieldType::Button);
    assert_ne!(
        format!("{selected:?}"),
        format!("{unset:?}"),
        "a selected /No and an unanswered field must not read the same"
    );
}

#[test]
fn test_parse_field_value_string() {
    let obj = Object::String(b"John Doe".to_vec());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
    assert!(matches!(value, FieldValue::Text(ref s) if s == "John Doe"));
}

#[test]
fn test_parse_field_value_boolean() {
    // Test checkbox "Yes" name
    let obj = Object::Name("Yes".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(matches!(value, FieldValue::Boolean(true)));

    // Test checkbox "Off" name
    let obj = Object::Name("Off".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(matches!(value, FieldValue::Boolean(false)));
}

#[test]
fn test_parse_field_value_array() {
    let obj = Object::Array(vec![
        Object::String(b"Option1".to_vec()),
        Object::String(b"Option2".to_vec()),
    ]);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
    assert!(matches!(
        value,
        FieldValue::Array(ref v) if v.len() == 2 && v[0] == "Option1"
    ));
}

// === FormField construction tests ===

#[test]
fn test_form_field_construction_minimal() {
    let field = FormField {
        name: "field1".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::None,
        tooltip: None,
        full_name: "field1".to_string(),
        bounds: None,
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };
    assert_eq!(field.name, "field1");
    assert_eq!(field.field_type, FieldType::Text);
    assert_eq!(field.value, FieldValue::None);
    assert!(field.tooltip.is_none());
    assert!(field.bounds.is_none());
    assert!(field.object_ref.is_none());
    assert!(field.flags.is_none());
}

#[test]
fn test_form_field_construction_full() {
    let field = FormField {
        name: "name".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text("John".to_string()),
        tooltip: Some("Enter name".to_string()),
        full_name: "form.name".to_string(),
        bounds: Some([10.0, 20.0, 200.0, 40.0]),
        object_ref: Some(ObjectRef::new(5, 0)),
        flags: Some(field_flags::REQUIRED),
        default_value: Some(FieldValue::Text("Default".to_string())),
        max_length: Some(100),
        alignment: Some(1),
        default_appearance: Some("/Helv 12 Tf 0 g".to_string()),
        border_style: Some(BorderStyle::default()),
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: Some(AppearanceCharacteristics::default()),
    };
    assert_eq!(field.full_name, "form.name");
    assert_eq!(field.bounds.unwrap()[0], 10.0);
    assert_eq!(field.object_ref.unwrap().id, 5);
    assert_eq!(field.flags.unwrap(), field_flags::REQUIRED);
    assert_eq!(field.max_length.unwrap(), 100);
    assert_eq!(field.alignment.unwrap(), 1);
    assert!(field.default_appearance.is_some());
    assert!(field.border_style.is_some());
    assert!(field.appearance_chars.is_some());
}

// === FieldType tests ===

#[test]
fn test_field_type_equality() {
    assert_eq!(FieldType::Button, FieldType::Button);
    assert_eq!(FieldType::Text, FieldType::Text);
    assert_eq!(FieldType::Choice, FieldType::Choice);
    assert_eq!(FieldType::Signature, FieldType::Signature);
    assert_ne!(FieldType::Button, FieldType::Text);
}

#[test]
fn test_field_type_unknown_variant() {
    let unknown = FieldType::Unknown("Custom".to_string());
    assert!(matches!(unknown, FieldType::Unknown(ref s) if s == "Custom"));
    // Two Unknown with same string should be equal
    assert_eq!(FieldType::Unknown("X".to_string()), FieldType::Unknown("X".to_string()));
    // Two Unknown with different strings should differ
    assert_ne!(FieldType::Unknown("X".to_string()), FieldType::Unknown("Y".to_string()));
}

#[test]
fn test_field_type_clone() {
    let ft = FieldType::Button;
    let cloned = ft.clone();
    assert_eq!(ft, cloned);
}

// === FieldValue tests ===

#[test]
fn test_field_value_text() {
    let val = FieldValue::Text("hello".to_string());
    assert!(matches!(val, FieldValue::Text(ref s) if s == "hello"));
}

#[test]
fn test_field_value_boolean_true() {
    let val = FieldValue::Boolean(true);
    assert!(matches!(val, FieldValue::Boolean(true)));
}

#[test]
fn test_field_value_boolean_false() {
    let val = FieldValue::Boolean(false);
    assert!(matches!(val, FieldValue::Boolean(false)));
}

#[test]
fn test_field_value_name() {
    let val = FieldValue::Name("Option1".to_string());
    assert!(matches!(val, FieldValue::Name(ref s) if s == "Option1"));
}

#[test]
fn test_field_value_array_empty() {
    let val = FieldValue::Array(vec![]);
    assert!(matches!(val, FieldValue::Array(ref v) if v.is_empty()));
}

#[test]
fn test_field_value_none() {
    let val = FieldValue::None;
    assert!(matches!(val, FieldValue::None));
}

#[test]
fn test_field_value_clone() {
    let val = FieldValue::Text("test".to_string());
    let cloned = val.clone();
    assert_eq!(val, cloned);
}

// === parse_field_value edge cases ===

#[test]
fn test_parse_field_value_button_on() {
    let obj = Object::Name("On".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(matches!(value, FieldValue::Boolean(true)));
}

/// This test used to assert `/No` → `Boolean(false)` — it was pinning the
/// defect, and it is the likely reason an earlier report was closed
/// unmerged: the correct fix turns this red.
///
/// §12.7.4.2.3 reserves `Off` with a *shall* and only *should*s `Yes`, so
/// `/No` is an on-state name like any other and `/V` is an appearance-state
/// selector rather than a boolean.
#[test]
fn test_parse_field_value_button_no() {
    let obj = Object::Name("No".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(
        matches!(value, FieldValue::Name(ref n) if n == "No"),
        "/No is an export value, not the reserved off state: {value:?}"
    );
}

#[test]
fn test_parse_field_value_button_custom_name() {
    // A radio button with a custom name value (not Yes/On/No/Off)
    let obj = Object::Name("RadioOption3".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(matches!(value, FieldValue::Name(ref s) if s == "RadioOption3"));
}

#[test]
fn test_parse_field_value_name_for_choice() {
    let obj = Object::Name("SelectedItem".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
    assert!(matches!(value, FieldValue::Name(ref s) if s == "SelectedItem"));
}

#[test]
fn test_parse_field_value_name_for_text_field() {
    let obj = Object::Name("SomeName".to_string());
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
    assert!(matches!(value, FieldValue::Name(ref s) if s == "SomeName"));
}

#[test]
fn test_parse_field_value_boolean_object() {
    let obj = Object::Boolean(true);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(matches!(value, FieldValue::Boolean(true)));

    let obj = Object::Boolean(false);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Button);
    assert!(matches!(value, FieldValue::Boolean(false)));
}

#[test]
fn test_parse_field_value_null_returns_none() {
    let obj = Object::Null;
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
    assert!(matches!(value, FieldValue::None));
}

#[test]
fn test_parse_field_value_integer_returns_none() {
    let obj = Object::Integer(42);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
    assert!(matches!(value, FieldValue::None));
}

#[test]
fn test_parse_field_value_array_with_names() {
    let obj = Object::Array(vec![
        Object::Name("Item1".to_string()),
        Object::Name("Item2".to_string()),
    ]);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
    match value {
        FieldValue::Array(v) => {
            assert_eq!(v.len(), 2);
            assert_eq!(v[0], "Item1");
            assert_eq!(v[1], "Item2");
        },
        _ => panic!("Expected Array"),
    }
}

#[test]
fn test_parse_field_value_array_mixed_types() {
    // Array with mixed types - non-string/name items should be filtered out
    let obj = Object::Array(vec![
        Object::String(b"Text".to_vec()),
        Object::Integer(42), // Should be filtered out
        Object::Name("Name".to_string()),
    ]);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Choice);
    match value {
        FieldValue::Array(v) => {
            assert_eq!(v.len(), 2);
            assert_eq!(v[0], "Text");
            assert_eq!(v[1], "Name");
        },
        _ => panic!("Expected Array"),
    }
}

// === BorderStyle tests ===

#[test]
fn test_border_style_default() {
    let bs = BorderStyle::default();
    assert_eq!(bs.width, 1.0);
    assert_eq!(bs.style, BorderStyleType::Solid);
    assert!(bs.dash_array.is_none());
}

#[test]
fn test_border_style_custom() {
    let bs = BorderStyle {
        width: 2.5,
        style: BorderStyleType::Dashed,
        dash_array: Some(vec![3.0, 2.0]),
    };
    assert_eq!(bs.width, 2.5);
    assert_eq!(bs.style, BorderStyleType::Dashed);
    assert_eq!(bs.dash_array.as_ref().unwrap(), &vec![3.0, 2.0]);
}

#[test]
fn test_border_style_type_from_pdf_name_all_variants() {
    assert_eq!(BorderStyleType::from_pdf_name("S"), BorderStyleType::Solid);
    assert_eq!(BorderStyleType::from_pdf_name("D"), BorderStyleType::Dashed);
    assert_eq!(BorderStyleType::from_pdf_name("B"), BorderStyleType::Beveled);
    assert_eq!(BorderStyleType::from_pdf_name("I"), BorderStyleType::Inset);
    assert_eq!(BorderStyleType::from_pdf_name("U"), BorderStyleType::Underline);
}

#[test]
fn test_border_style_type_from_pdf_name_unknown() {
    // Unknown names should default to Solid
    assert_eq!(BorderStyleType::from_pdf_name("X"), BorderStyleType::Solid);
    assert_eq!(BorderStyleType::from_pdf_name(""), BorderStyleType::Solid);
}

#[test]
fn test_border_style_type_to_pdf_name() {
    assert_eq!(BorderStyleType::Solid.to_pdf_name(), "S");
    assert_eq!(BorderStyleType::Dashed.to_pdf_name(), "D");
    assert_eq!(BorderStyleType::Beveled.to_pdf_name(), "B");
    assert_eq!(BorderStyleType::Inset.to_pdf_name(), "I");
    assert_eq!(BorderStyleType::Underline.to_pdf_name(), "U");
}

#[test]
fn test_border_style_type_roundtrip() {
    let variants = vec![
        BorderStyleType::Solid,
        BorderStyleType::Dashed,
        BorderStyleType::Beveled,
        BorderStyleType::Inset,
        BorderStyleType::Underline,
    ];
    for v in variants {
        let name = v.to_pdf_name();
        let back = BorderStyleType::from_pdf_name(name);
        assert_eq!(v, back);
    }
}

#[test]
fn test_border_style_type_default() {
    let bst: BorderStyleType = Default::default();
    assert_eq!(bst, BorderStyleType::Solid);
}

// === AppearanceCharacteristics tests ===

#[test]
fn test_appearance_characteristics_default() {
    let ac = AppearanceCharacteristics::default();
    assert!(ac.background_color.is_none());
    assert!(ac.border_color.is_none());
    assert!(ac.caption.is_none());
    assert!(ac.rollover_caption.is_none());
    assert!(ac.alternate_caption.is_none());
    assert!(ac.rotation.is_none());
}

#[test]
fn test_appearance_characteristics_custom() {
    let ac = AppearanceCharacteristics {
        background_color: Some([1.0, 0.0, 0.0]),
        border_color: Some([0.0, 0.0, 1.0]),
        caption: Some("OK".to_string()),
        rollover_caption: Some("Hover".to_string()),
        alternate_caption: Some("Pressed".to_string()),
        rotation: Some(90),
    };
    assert_eq!(ac.background_color.unwrap(), [1.0, 0.0, 0.0]);
    assert_eq!(ac.border_color.unwrap(), [0.0, 0.0, 1.0]);
    assert_eq!(ac.caption.as_deref(), Some("OK"));
    assert_eq!(ac.rollover_caption.as_deref(), Some("Hover"));
    assert_eq!(ac.alternate_caption.as_deref(), Some("Pressed"));
    assert_eq!(ac.rotation.unwrap(), 90);
}

// === parse_border_style tests ===

#[test]
fn test_parse_border_style_full() {
    use std::collections::HashMap;
    let mut dict = HashMap::new();
    dict.insert("W".to_string(), Object::Real(2.0));
    dict.insert("S".to_string(), Object::Name("D".to_string()));
    dict.insert("D".to_string(), Object::Array(vec![Object::Integer(3), Object::Integer(1)]));
    let obj = Object::Dictionary(dict);
    let bs = FormExtractor::parse_border_style(&obj).unwrap();
    assert_eq!(bs.width, 2.0);
    assert_eq!(bs.style, BorderStyleType::Dashed);
    assert_eq!(bs.dash_array.unwrap(), vec![3.0, 1.0]);
}

#[test]
fn test_parse_border_style_integer_width() {
    use std::collections::HashMap;
    let mut dict = HashMap::new();
    dict.insert("W".to_string(), Object::Integer(3));
    let obj = Object::Dictionary(dict);
    let bs = FormExtractor::parse_border_style(&obj).unwrap();
    assert_eq!(bs.width, 3.0);
    assert_eq!(bs.style, BorderStyleType::Solid); // default
}

/// Table 166: a dashed style without /D takes [3]; dash lengths are
/// numbers, kept as given.
#[test]
fn test_parse_border_style_dash_default_and_numbers() {
    use std::collections::HashMap;
    let mut d = HashMap::new();
    d.insert("S".to_string(), Object::Name("D".into()));
    let bs = FormExtractor::parse_border_style(&Object::Dictionary(d.clone())).unwrap();
    assert_eq!(bs.dash_array, Some(vec![3.0]));
    d.insert("D".to_string(), Object::Array(vec![Object::Real(2.5), Object::Integer(1)]));
    let bs = FormExtractor::parse_border_style(&Object::Dictionary(d)).unwrap();
    assert_eq!(bs.dash_array, Some(vec![2.5, 1.0]));
}

#[test]
fn test_parse_border_style_defaults() {
    use std::collections::HashMap;
    let dict = HashMap::new();
    let obj = Object::Dictionary(dict);
    let bs = FormExtractor::parse_border_style(&obj).unwrap();
    assert_eq!(bs.width, 1.0); // default width
    assert_eq!(bs.style, BorderStyleType::Solid); // default style
    assert!(bs.dash_array.is_none());
}

#[test]
fn test_parse_border_style_not_dict() {
    let obj = Object::Integer(42);
    let result = FormExtractor::parse_border_style(&obj);
    assert!(result.is_none());
}

// === field_flags tests ===

#[test]
fn test_field_flags_read_only() {
    assert_eq!(field_flags::READ_ONLY, 1);
}

#[test]
fn test_field_flags_required() {
    assert_eq!(field_flags::REQUIRED, 2);
}

#[test]
fn test_field_flags_no_export() {
    assert_eq!(field_flags::NO_EXPORT, 4);
}

#[test]
fn test_a_comb_needs_its_flag_a_max_len_and_no_conflicting_flag() {
    use field_flags::{COMB, MULTILINE, PASSWORD};
    assert_eq!(comb_cells(COMB, Some(6)), Some(6));
    assert_eq!(comb_cells(COMB, None), None);
    assert_eq!(comb_cells(COMB, Some(0)), None);
    assert_eq!(comb_cells(0, Some(6)), None);
    assert_eq!(comb_cells(COMB | MULTILINE, Some(6)), None);
    assert_eq!(comb_cells(COMB | PASSWORD, Some(6)), None);
    assert_eq!(comb_cells(COMB | 1 << 20, Some(6)), None, "FileSelect");
}

#[test]
fn test_field_flags_combined() {
    let flags = field_flags::READ_ONLY | field_flags::REQUIRED;
    assert_eq!(flags, 3);
    assert!(flags & field_flags::READ_ONLY != 0);
    assert!(flags & field_flags::REQUIRED != 0);
    assert!(flags & field_flags::NO_EXPORT == 0);
}

#[test]
fn test_field_flags_button_flags() {
    assert_eq!(field_flags::PUSH_BUTTON, 1 << 16);
    assert_eq!(field_flags::RADIO, 1 << 15);
}

#[test]
fn test_field_flags_text_flags() {
    assert_eq!(field_flags::MULTILINE, 1 << 12);
    assert_eq!(field_flags::PASSWORD, 1 << 13);
    assert_eq!(field_flags::DO_NOT_SCROLL, 1 << 23);
    assert_eq!(field_flags::COMB, 1 << 24);
    assert_eq!(field_flags::RICH_TEXT, 1 << 25);
}

#[test]
fn test_field_flags_choice_flags() {
    assert_eq!(field_flags::COMBO, 1 << 17);
    assert_eq!(field_flags::EDIT, 1 << 18);
    assert_eq!(field_flags::SORT, 1 << 19);
    assert_eq!(field_flags::MULTI_SELECT, 1 << 21);
    assert_eq!(field_flags::DO_NOT_SPELL_CHECK, 1 << 22);
    assert_eq!(field_flags::COMMIT_ON_SEL_CHANGE, 1 << 26);
}

// === decode_text_string tests ===

#[test]
fn test_decode_text_string_ascii() {
    let bytes = b"Hello World";
    let result = FormExtractor::decode_text_string(bytes);
    assert_eq!(result, Some("Hello World".to_string()));
}

#[test]
fn test_decode_text_string_utf16be() {
    // UTF-16BE BOM + "Hi"
    let bytes = vec![0xFE, 0xFF, 0x00, 0x48, 0x00, 0x69];
    let result = FormExtractor::decode_text_string(&bytes);
    assert_eq!(result, Some("Hi".to_string()));
}

#[test]
fn test_decode_text_string_empty() {
    let bytes = b"";
    let result = FormExtractor::decode_text_string(bytes);
    assert_eq!(result, Some("".to_string()));
}

#[test]
fn test_decode_text_string_utf16be_empty_after_bom() {
    // Just the BOM, no content
    let bytes = vec![0xFE, 0xFF];
    let result = FormExtractor::decode_text_string(&bytes);
    assert_eq!(result, Some("".to_string()));
}

// === FormField clone and debug tests ===

#[test]
fn test_form_field_clone() {
    let field = FormField {
        name: "test".to_string(),
        field_type: FieldType::Text,
        value: FieldValue::Text("val".to_string()),
        tooltip: Some("tip".to_string()),
        full_name: "test".to_string(),
        bounds: Some([0.0, 0.0, 100.0, 20.0]),
        object_ref: None,
        flags: Some(1),
        default_value: None,
        max_length: Some(50),
        alignment: Some(0),
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };
    let cloned = field.clone();
    assert_eq!(cloned.name, "test");
    assert_eq!(cloned.flags, Some(1));
    assert_eq!(cloned.max_length, Some(50));
}

#[test]
fn test_form_field_debug() {
    let field = FormField {
        name: "f".to_string(),
        field_type: FieldType::Signature,
        value: FieldValue::None,
        tooltip: None,
        full_name: "f".to_string(),
        bounds: None,
        object_ref: None,
        flags: None,
        default_value: None,
        max_length: None,
        alignment: None,
        default_appearance: None,
        border_style: None,
        options: Vec::new(),
        top_index: None,
        selected_indices: Vec::new(),
        mapping_name: None,
        rich_value: None,
        default_style: None,
        appearance_chars: None,
    };
    let debug_str = format!("{:?}", field);
    assert!(debug_str.contains("Signature"));
}

// === FieldType and FieldValue parse tests ===

#[test]
fn test_parse_field_type_all_known() {
    assert_eq!(FormExtractor::parse_field_type("Btn"), FieldType::Button);
    assert_eq!(FormExtractor::parse_field_type("Tx"), FieldType::Text);
    assert_eq!(FormExtractor::parse_field_type("Ch"), FieldType::Choice);
    assert_eq!(FormExtractor::parse_field_type("Sig"), FieldType::Signature);
}

#[test]
fn test_parse_field_type_preserves_unknown_name() {
    match FormExtractor::parse_field_type("FooBar") {
        FieldType::Unknown(s) => assert_eq!(s, "FooBar"),
        _ => panic!("Expected Unknown variant"),
    }
}

#[test]
fn test_parse_field_value_utf16be_string() {
    // UTF-16BE BOM + "AB"
    let bytes = vec![0xFE, 0xFF, 0x00, 0x41, 0x00, 0x42];
    let obj = Object::String(bytes);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
    assert!(matches!(value, FieldValue::Text(ref s) if s == "AB"));
}

#[test]
fn test_parse_field_value_real_returns_none() {
    let obj = Object::Real(std::f64::consts::PI);
    let value = FormExtractor::parse_field_value(&obj, &FieldType::Text);
    assert!(matches!(value, FieldValue::None));
}

/// A document with the form field 5, its kids, and the objects 4 and 6 on.
fn form_of(parent: &str, kid: &str, kids: usize, shared: &str) -> crate::document::PdfDocument {
    let kids = kid.repeat(kids);
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>".into(),
        format!("({shared})"),
        format!("<< {parent} /Kids [{kids}] >>"),
        "[4 0 R]".into(),
        format!("<< /Length {} >>\nstream\n{shared}\nendstream", shared.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (at, object) in objects.iter().enumerate() {
        table.push_str(&format!("{:010} 00000 n \n", pdf.len()));
        pdf.extend_from_slice(format!("{} 0 obj\n{object}\nendobj\n", at + 1).as_bytes());
    }
    let size = objects.len() + 1;
    let at = pdf.len();
    pdf.extend_from_slice(
        format!("{table}trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{at}\n%%EOF\n")
            .as_bytes(),
    );
    crate::document::PdfDocument::from_bytes(pdf).unwrap()
}

/// A field keeps its ancestors' names and values, and any number of fields may
/// name one long string: what the fields take in is bounded as a whole, and a
/// form cut short says so.
#[test]
fn test_what_all_fields_hold_is_bounded() {
    const KIDS: usize = 40;
    let long = "A".repeat(MAX_FIELD_BYTES / 16);
    let said = |doc: &crate::document::PdfDocument| -> Vec<String> {
        doc.structured_warnings()
            .into_iter()
            .map(|warning| warning.message)
            .collect()
    };
    for (parent, kid) in [
        ("/T 4 0 R", "<< /T (a) /FT /Tx >>"),
        ("/T (p)", "<< /T 4 0 R /FT /Tx >>"),
        ("/T (p) /V 4 0 R", "<< /T (a) /FT /Tx >>"),
        ("/T (p) /DV 4 0 R", "<< /T (a) /FT /Tx >>"),
        ("/T (p) /DA 4 0 R", "<< /T (a) /FT /Tx >>"),
        ("/T (p)", "<< /T (a) /FT /Tx /TU 4 0 R >>"),
        ("/T (p)", "<< /T (a) /FT /Ch /Opt 6 0 R >>"),
        ("/T (p)", "<< /T (a) /FT /Tx /RV 7 0 R >>"),
        ("/T (p)", "<< /T (a) /FT /Btn /MK << /CA 4 0 R >> >>"),
    ] {
        let few = form_of(parent, kid, 2, &long);
        assert_eq!(FormExtractor::extract_fields(&few).unwrap().len(), 3, "{parent} {kid}");
        assert_eq!(said(&few), Vec::<String>::new(), "{parent} {kid}");

        let many = form_of(parent, kid, KIDS, &long);
        let fields = FormExtractor::extract_fields(&many).unwrap();
        assert!((4..=16).contains(&fields.len()), "{parent} {kid}: {}", fields.len());
        assert_eq!(
            said(&many),
            [
                "the form's fields hold more than 1048576 bytes of names and values; the \
                 field that went past them and those after it are not read"
            ],
            "{parent} {kid}"
        );
    }
}

/// A rich value whose stream fails was decoded all the same, for every field
/// that names it.
#[test]
fn test_rich_values_that_give_no_text_are_counted() {
    use std::io::Write;
    let doc = form_of("", "", 1, "");
    // The last filter is unknown, or ends before it gives a byte.
    for (last, gives) in [
        ("NoSuchDecode", None),
        ("ASCIIHexDecode", Some(String::new())),
    ] {
        let allowance = Allowance::of(MAX_FIELD_BYTES);
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        let mut data = vec![b' '; MAX_FIELD_BYTES / 2 + 1];
        data.push(b'>');
        encoder.write_all(&data).unwrap();
        let filters = ["FlateDecode", last].map(|f| Object::Name(f.into()));
        let stream = Object::Stream {
            dict: std::collections::HashMap::from([(
                "Filter".to_string(),
                Object::Array(filters.to_vec()),
            )]),
            data: encoder.finish().unwrap().into(),
        };
        assert_eq!(rich_text_within(&doc, &stream, &allowance), gives, "{last}");
        assert!(!allowance.is_spent(), "{last}");
        assert_eq!(rich_text_within(&doc, &stream, &allowance), None, "{last}");
        assert!(allowance.is_spent(), "{last}");
    }
}
