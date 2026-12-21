use super::*;

#[test]
fn test_acroform_new() {
    let acroform = AcroFormBuilder::new();

    assert!(!acroform.has_fields());
    assert!(acroform.need_appearances);
    assert!(acroform.default_appearance.is_some());
}

#[test]
fn test_acroform_add_fields() {
    let mut acroform = AcroFormBuilder::new();
    acroform.add_field(ObjectRef::new(5, 0));
    acroform.add_field(ObjectRef::new(6, 0));

    assert_eq!(acroform.field_count(), 2);
    assert!(acroform.has_fields());
}

#[test]
fn test_acroform_need_appearances() {
    let acroform = AcroFormBuilder::new().no_need_appearances();
    assert!(!acroform.need_appearances);

    let acroform = acroform.need_appearances();
    assert!(acroform.need_appearances);
}

#[test]
fn test_acroform_default_appearance() {
    let acroform = AcroFormBuilder::new().with_default_appearance("/Cour 10 Tf 0 0 1 rg");

    assert_eq!(acroform.default_appearance, Some("/Cour 10 Tf 0 0 1 rg".to_string()));
}

#[test]
fn test_acroform_sig_flags() {
    let acroform = AcroFormBuilder::new().signatures_exist().append_only();

    assert_eq!(acroform.sig_flags, Some(3)); // bits 1 and 2
}

#[test]
fn test_acroform_build() {
    let mut acroform = AcroFormBuilder::new();
    acroform.add_field(ObjectRef::new(10, 0));

    let dict = acroform.build(None);

    assert!(dict.contains_key("Fields"));
    assert!(dict.contains_key("NeedAppearances"));
    assert!(dict.contains_key("DA"));

    if let Some(Object::Array(fields)) = dict.get("Fields") {
        assert_eq!(fields.len(), 1);
    }
}

#[test]
fn test_acroform_build_with_resources() {
    let mut acroform = AcroFormBuilder::new();
    acroform.add_field(ObjectRef::new(10, 0));

    let dict = acroform.build_with_resources();

    assert!(dict.contains_key("Fields"));
    assert!(dict.contains_key("DR"));

    if let Some(Object::Dictionary(dr)) = dict.get("DR") {
        assert!(dr.contains_key("Font"));

        if let Some(Object::Dictionary(fonts)) = dr.get("Font") {
            assert!(fonts.contains_key("Helv"));
            assert!(fonts.contains_key("ZaDb"));
        }
    }
}

#[test]
fn test_default_resources() {
    let dr = AcroFormBuilder::build_default_resources();

    assert!(dr.contains_key("Font"));

    if let Some(Object::Dictionary(fonts)) = dr.get("Font") {
        // Check all standard form fonts are present
        assert!(fonts.contains_key("Helv"));
        assert!(fonts.contains_key("Cour"));
        assert!(fonts.contains_key("TiRo"));
        assert!(fonts.contains_key("ZaDb"));
    }
}

#[test]
fn test_acroform_calc_order() {
    let acroform =
        AcroFormBuilder::new().with_calc_order(vec![ObjectRef::new(5, 0), ObjectRef::new(6, 0)]);

    let dict = acroform.build(None);

    assert!(dict.contains_key("CO"));

    if let Some(Object::Array(co)) = dict.get("CO") {
        assert_eq!(co.len(), 2);
    }
}
