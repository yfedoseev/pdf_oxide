//! XFA→AcroForm conversion places each field where the form lays it out.
//!
//! An XFA template measures `y` down from the top of its container (XFA 3.3
//! §2.6), and a field's `x`/`y` are relative to the subform that holds it.
//! The page size is the `pageArea`'s `medium`. The converter used a field's
//! `y` as a PDF bottom-up coordinate, so every field landed mirrored; it
//! ignored the subform offsets; and it laid every form out on US Letter,
//! whatever size the template gave.

use pdf_oxide::writer::form_fields::FormFieldWidget;
use pdf_oxide::xfa::{ConvertedField, XfaConverter, XfaParser};

const TEMPLATE: &str = r#"<?xml version="1.0"?>
<template xmlns="http://www.xfa.org/schema/xfa-template/3.0/">
  <subform name="form1" layout="tb">
    <pageSet>
      <pageArea name="Page1">
        <contentArea x="0mm" y="0mm" w="210mm" h="297mm"/>
        <medium stock="a4" short="210mm" long="297mm"/>
      </pageArea>
    </pageSet>
    <subform name="Page1" x="10mm" y="20mm" w="190mm" h="250mm">
      <field name="fullName" x="0pt" y="30pt" w="100pt" h="20pt">
        <ui><textEdit/></ui>
      </field>
    </subform>
  </subform>
</template>"#;

#[test]
fn test_a_field_is_placed_from_the_top_of_an_a4_page() {
    let form = XfaParser::new().parse(TEMPLATE.as_bytes()).expect("parse");
    let result = XfaConverter::new().convert(&form).expect("convert");
    let page = result.pages.first().expect("a page");
    assert!((page.width - 595.28).abs() < 0.1, "width {}", page.width);
    assert!((page.height - 841.89).abs() < 0.1, "height {}", page.height);

    let rect = page
        .fields
        .iter()
        .find_map(|f| match f {
            ConvertedField::Text(t) if t.field_name() == "fullName" => Some(t.rect()),
            _ => None,
        })
        .expect("the field");
    let mm = 72.0 / 25.4;
    // Ten millimetres in from the left, as the subform places it.
    assert!((rect.x - 10.0 * mm).abs() < 0.1, "x {}", rect.x);
    // Twenty millimetres plus thirty points down from the top, twenty tall.
    let want_y = 841.89 - (20.0 * mm + 30.0) - 20.0;
    assert!((rect.y - want_y).abs() < 0.1, "y {} want {want_y}", rect.y);
}
