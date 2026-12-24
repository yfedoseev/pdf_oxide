use super::*;

#[test]
fn test_xml_escape() {
    assert_eq!(crate::utils::escape_xml("Hello"), "Hello");
    assert_eq!(crate::utils::escape_xml("<script>"), "&lt;script&gt;");
    assert_eq!(crate::utils::escape_xml("a&b"), "a&amp;b");
    assert_eq!(crate::utils::escape_xml("\"quoted\""), "&quot;quoted&quot;");
}

#[test]
fn test_xfdf_writer_basic() {
    let mut writer = XfdfWriter::new();
    writer.add_field("name", "John Doe");
    writer.add_field("email", "john@example.com");

    let xml = writer.to_xml();

    assert!(xml.contains("<?xml version=\"1.0\""));
    assert!(xml.contains("<xfdf xmlns=\"http://ns.adobe.com/xfdf/\""));
    assert!(xml.contains("<fields>"));
    assert!(xml.contains("<field name=\"name\">"));
    assert!(xml.contains("<value>John Doe</value>"));
    assert!(xml.contains("<field name=\"email\">"));
    assert!(xml.contains("<value>john@example.com</value>"));
    assert!(xml.contains("</xfdf>"));
}

#[test]
fn test_xfdf_with_file_spec() {
    let writer = XfdfWriter::new().with_file_spec("form.pdf");
    let xml = writer.to_xml();

    assert!(xml.contains("<f href=\"form.pdf\"/>"));
}

#[test]
fn test_xfdf_escapes_special_chars() {
    let mut writer = XfdfWriter::new();
    writer.add_field("company", "Smith & Jones <Consulting>");

    let xml = writer.to_xml();

    assert!(xml.contains("<value>Smith &amp; Jones &lt;Consulting&gt;</value>"));
}

#[test]
fn test_xfdf_boolean_field() {
    let mut writer = XfdfWriter::new();
    writer.add_fdf_field(FdfField::new("agree", FdfValue::Boolean(true)));
    writer.add_fdf_field(FdfField::new("decline", FdfValue::Boolean(false)));

    let xml = writer.to_xml();

    assert!(xml.contains("<field name=\"agree\">"));
    assert!(xml.contains("<value>Yes</value>"));
    assert!(xml.contains("<field name=\"decline\">"));
    assert!(xml.contains("<value>Off</value>"));
}

#[test]
fn test_xfdf_hierarchical_field() {
    let mut writer = XfdfWriter::new();
    let parent = FdfField::new("address", FdfValue::None)
        .with_kid(FdfField::new("street", FdfValue::Text("123 Main St".into())))
        .with_kid(FdfField::new("city", FdfValue::Text("Anytown".into())));

    writer.add_fdf_field(parent);

    let xml = writer.to_xml();

    assert!(xml.contains("<field name=\"address\">"));
    assert!(xml.contains("<field name=\"street\">"));
    assert!(xml.contains("<value>123 Main St</value>"));
    assert!(xml.contains("<field name=\"city\">"));
    assert!(xml.contains("<value>Anytown</value>"));
}

#[test]
fn test_a_control_character_in_a_value_leaves_the_xfdf_well_formed() {
    let mut writer = XfdfWriter::new();
    writer.add_fdf_field(FdfField::new("a", FdfValue::Text("x\u{1}y".into())));
    let expected = r#"<?xml version="1.0" encoding="UTF-8"?>
<xfdf xmlns="http://ns.adobe.com/xfdf/" xml:space="preserve">
  <fields>
    <field name="a">
      <value>x�y</value>
    </field>
  </fields>
</xfdf>
"#;
    assert_eq!(writer.to_xml(), expected);
}

/// A name or a choice may hold a character that is markup in XML. Each choice
/// of a list is a value of its own.
#[test]
fn test_names_and_choices_are_escaped() {
    let mut writer = XfdfWriter::new();
    writer.add_fdf_field(FdfField::new("a", FdfValue::Name("R&D".into())));
    let choices = ["<5, a", "", "\u{1}"].map(String::from).to_vec();
    writer.add_fdf_field(FdfField::new("b", FdfValue::Array(choices)));
    let expected = r#"<?xml version="1.0" encoding="UTF-8"?>
<xfdf xmlns="http://ns.adobe.com/xfdf/" xml:space="preserve">
  <fields>
    <field name="a">
      <value>R&amp;D</value>
    </field>
    <field name="b">
      <value>&lt;5, a</value>
      <value></value>
      <value>�</value>
    </field>
  </fields>
</xfdf>
"#;
    assert_eq!(writer.to_xml(), expected);
}
