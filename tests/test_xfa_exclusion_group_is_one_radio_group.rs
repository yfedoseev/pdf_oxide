//! An XFA exclusion group is one radio group, not a set of check boxes.
//!
//! `<exclGroup>` makes its check buttons mutually exclusive (XFA 3.3 §2.9):
//! the group is the field, each button is an option with the on value its
//! `<items>` give, and the data names the one chosen. The parser read no
//! `exclGroup` at all, so each button became a check box of its own and the
//! choice was lost. A `choiceList` open `always` or `multiSelect` is a list
//! box, not a drop-down.

use pdf_oxide::xfa::{XfaFieldType, XfaParser};

const PACKAGE: &str = r#"<?xml version="1.0"?>
<xdp:xdp xmlns:xdp="http://ns.adobe.com/xdp/">
<template xmlns="http://www.xfa.org/schema/xfa-template/3.0/">
  <subform name="form1">
    <exclGroup name="status">
      <field name="single">
        <ui><checkButton shape="round"/></ui>
        <caption><value><text>Single</text></value></caption>
        <items><text>S</text></items>
      </field>
      <field name="married">
        <ui><checkButton shape="round"/></ui>
        <caption><value><text>Married</text></value></caption>
        <items><text>MFJ</text></items>
      </field>
    </exclGroup>
    <field name="colours">
      <ui><choiceList open="multiSelect"/></ui>
      <items><text>Red</text><text>Blue</text></items>
    </field>
  </subform>
</template>
<xfa:datasets xmlns:xfa="http://www.xfa.org/schema/xfa-data/1.0/">
  <xfa:data><form1><status>MFJ</status></form1></xfa:data>
</xfa:datasets>
</xdp:xdp>"#;

#[test]
fn test_the_group_is_one_field_with_its_buttons_as_options() {
    let form = XfaParser::new().parse(PACKAGE.as_bytes()).expect("parse");
    assert!(
        form.fields
            .iter()
            .all(|f| f.name != "single" && f.name != "married"),
        "the buttons were read as fields of their own"
    );
    let group = form
        .fields
        .iter()
        .find(|f| f.name == "status")
        .expect("the group");
    assert_eq!(group.field_type, XfaFieldType::RadioGroup);
    let options: Vec<(&str, &str)> = group
        .options
        .iter()
        .map(|o| (o.text.as_str(), o.value.as_str()))
        .collect();
    assert_eq!(options, [("Single", "S"), ("Married", "MFJ")]);
    assert_eq!(group.value.as_deref(), Some("MFJ"));
}

#[test]
fn test_a_multi_select_choice_list_is_a_list_box() {
    let form = XfaParser::new().parse(PACKAGE.as_bytes()).expect("parse");
    let colours = form
        .fields
        .iter()
        .find(|f| f.name == "colours")
        .expect("field");
    assert_eq!(colours.field_type, XfaFieldType::ListBox);
}
