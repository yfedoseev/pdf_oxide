//! The rows of a repeating XFA data section are each kept.
//!
//! A repeating subform's data is a run of same-named sibling elements, and
//! XFA SOM numbers them: `row[0]`, `row[1]`, `row[2]` (XFA 3.3 §3.3). The
//! dataset reader named every element `[0]`, so each row overwrote the one
//! before, and a form with three filled rows read as its last row alone.

use pdf_oxide::xfa::XfaParser;

const PACKAGE: &str = r#"<?xml version="1.0"?>
<xdp:xdp xmlns:xdp="http://ns.adobe.com/xdp/">
<template xmlns="http://www.xfa.org/schema/xfa-template/3.0/">
  <subform name="form1">
    <subform name="row">
      <field name="amount"><ui><textEdit/></ui></field>
    </subform>
  </subform>
</template>
<xfa:datasets xmlns:xfa="http://www.xfa.org/schema/xfa-data/1.0/">
  <xfa:data><form1>
    <row><amount>10</amount></row>
    <row><amount>20</amount></row>
    <row/>
    <row><amount>40</amount></row>
  </form1></xfa:data>
</xfa:datasets>
</xdp:xdp>"#;

#[test]
fn test_each_row_keeps_its_value() {
    let form = XfaParser::new().parse(PACKAGE.as_bytes()).expect("parse");
    let v = |b: &str| form.dataset_values.get(b).map(String::as_str);
    assert_eq!(v("form1[0].row[0].amount[0]"), Some("10"));
    assert_eq!(v("form1[0].row[1].amount[0]"), Some("20"));
    // An empty row still takes its place in the numbering.
    assert_eq!(v("form1[0].row[3].amount[0]"), Some("40"));
}

#[test]
fn test_the_template_field_takes_the_first_row() {
    let form = XfaParser::new().parse(PACKAGE.as_bytes()).expect("parse");
    let amount = form
        .fields
        .iter()
        .find(|f| f.name == "amount")
        .expect("field");
    assert_eq!(amount.value.as_deref(), Some("10"));
}
