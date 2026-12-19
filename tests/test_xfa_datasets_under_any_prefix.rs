//! An XFA data package's filled values are read whatever prefix its packets
//! use.
//!
//! A namespace prefix is the writer's choice (Namespaces in XML §3): the
//! datasets packet is the element named `datasets` in the XFA data
//! namespace, whether it is written `<xfa:datasets>` or `<dd:datasets>`,
//! and the package root is `xdp` under any prefix. The parser looked for the
//! literal strings `<xfa:datasets` and `<xdp:xdp`, so a package that chose
//! another prefix was read as a template alone, and every filled value was
//! dropped without a word.

use pdf_oxide::xfa::XfaParser;

fn package(root: &str, data: &str) -> String {
    format!(
        r#"<?xml version="1.0"?>
<{root}:xdp xmlns:{root}="http://ns.adobe.com/xdp/">
<template xmlns="http://www.xfa.org/schema/xfa-template/3.0/">
  <subform name="form1">
    <field name="firstName"><ui><textEdit/></ui></field>
  </subform>
</template>
<{data}:datasets xmlns:{data}="http://www.xfa.org/schema/xfa-data/1.0/">
  <{data}:data><form1><firstName>John</firstName></form1></{data}:data>
</{data}:datasets>
</{root}:xdp>"#
    )
}

fn first_name(xml: &str) -> Option<String> {
    let form = XfaParser::new().parse(xml.as_bytes()).expect("parse");
    form.fields
        .iter()
        .find(|f| f.name == "firstName")
        .and_then(|f| f.value.clone())
}

#[test]
fn test_datasets_under_another_prefix_are_read() {
    assert_eq!(first_name(&package("xdp", "dd")), Some("John".to_string()));
}

#[test]
fn test_a_package_root_under_another_prefix_is_read() {
    assert_eq!(first_name(&package("pkg", "dd")), Some("John".to_string()));
}

#[test]
fn test_the_usual_prefixes_are_read() {
    // **The control.**
    assert_eq!(first_name(&package("xdp", "xfa")), Some("John".to_string()));
}
