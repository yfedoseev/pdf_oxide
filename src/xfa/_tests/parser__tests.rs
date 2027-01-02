use super::*;

/// A field with no exact binding takes the same dataset value on every
/// run when several dataset bindings end in its name. The partial match
/// took the first one met in the dataset map's hash order, so two parses
/// of one form could fill the field with different values.
#[test]
fn test_a_partial_binding_match_is_the_same_every_run() {
    let fill = || {
        let mut parser = XfaParser::new();
        parser
            .form
            .fields
            .push(XfaField::new("name", "form1.unbound[0]"));
        for p in 1..=6 {
            parser
                .form
                .dataset_values
                .insert(format!("form1.page{p}.name[0]"), format!("value {p}"));
        }
        parser.apply_dataset_values().expect("few values");
        parser.form.fields[0].value.clone()
    };
    let first = fill();
    assert!(first.is_some(), "the field takes a partially matched value");
    for run in 1..24 {
        assert_eq!(fill(), first, "run {run} filled the field from another binding");
    }
}

#[test]
fn test_xfa_field_type_from_name() {
    assert_eq!(XfaFieldType::from_xfa_name("textEdit"), XfaFieldType::Text);
    assert_eq!(XfaFieldType::from_xfa_name("numericEdit"), XfaFieldType::Numeric);
    assert_eq!(XfaFieldType::from_xfa_name("checkButton"), XfaFieldType::Checkbox);
    assert_eq!(XfaFieldType::from_xfa_name("choiceList"), XfaFieldType::DropDown);
    assert!(matches!(XfaFieldType::from_xfa_name("unknown"), XfaFieldType::Unknown(_)));
}

#[test]
fn test_xfa_field_new() {
    let field = XfaField::new("firstName", "form.page1.firstName[0]");

    assert_eq!(field.name, "firstName");
    assert_eq!(field.binding, "form.page1.firstName[0]");
    assert_eq!(field.field_type, XfaFieldType::Text);
    assert!(field.value.is_none());
}

#[test]
fn test_xfa_page_default() {
    let page = XfaPage::default();

    assert!(page.name.is_empty());
    assert!(page.fields.is_empty());
    assert_eq!(page.width, 612.0);
    assert_eq!(page.height, 792.0);
}

#[test]
fn test_xfa_form_get_field() {
    let mut form = XfaForm::default();
    form.fields.push(XfaField::new("test", "binding"));

    assert!(form.get_field("test").is_some());
    assert!(form.get_field("nonexistent").is_none());
}

#[test]
fn test_xfa_form_get_field_by_binding() {
    let mut form = XfaForm::default();
    form.fields.push(XfaField::new("test", "root.test[0]"));

    assert!(form.get_field_by_binding("root.test[0]").is_some());
    assert!(form.get_field_by_binding("other").is_none());
}

#[test]
fn test_parser_dimension_parsing() {
    let parser = XfaParser::new();

    assert_eq!(parser.parse_dimension("72pt"), Some(72.0));
    assert_eq!(parser.parse_dimension("1in"), Some(72.0));
    assert_eq!(parser.parse_dimension("2.54cm"), Some(72.0));
    assert_eq!(parser.parse_dimension("25.4mm"), Some(72.0));
    assert_eq!(parser.parse_dimension("100"), Some(100.0));
}

#[test]
fn test_is_xfa_data() {
    assert!(is_xfa_data(b"<template xmlns=\"http://www.xfa.org/schema/xfa-template/2.8/\">"));
    assert!(is_xfa_data(b"<xfa:datasets>"));
    assert!(is_xfa_data(b"<xdp:xdp xmlns:xdp=\"http://ns.adobe.com/xdp/\">"));
    assert!(!is_xfa_data(b"<html><body>Not XFA</body></html>"));
    assert!(!is_xfa_data(b"Random data"));
}

#[test]
fn test_parse_simple_template() {
    let template = r#"<?xml version="1.0"?>
<template xmlns="http://www.xfa.org/schema/xfa-template/3.0/">
    <subform name="form1">
        <field name="firstName" w="200pt" h="20pt">
            <ui>
                <textEdit/>
            </ui>
            <caption>
                <value><text>First Name</text></value>
            </caption>
        </field>
        <field name="lastName">
            <ui>
                <textEdit/>
            </ui>
        </field>
    </subform>
</template>"#;

    let mut parser = XfaParser::new();
    let form = parser.parse(template.as_bytes()).unwrap();

    assert_eq!(form.fields.len(), 2);
    assert_eq!(form.fields[0].name, "firstName");
    assert_eq!(form.fields[0].field_type, XfaFieldType::Text);
    assert_eq!(form.fields[0].width, Some(200.0));
    assert_eq!(form.fields[0].height, Some(20.0));
    assert_eq!(form.fields[1].name, "lastName");
}

#[test]
fn test_parse_datasets() {
    let datasets = r#"<?xml version="1.0"?>
<xfa:datasets xmlns:xfa="http://www.xfa.org/schema/xfa-data/1.0/">
    <xfa:data>
        <form1>
            <firstName>John</firstName>
            <lastName>Doe</lastName>
        </form1>
    </xfa:data>
</xfa:datasets>"#;

    let mut parser = XfaParser::new();

    // First add some fields
    parser
        .form
        .fields
        .push(XfaField::new("firstName", "form1[0].firstName[0]"));
    parser
        .form
        .fields
        .push(XfaField::new("lastName", "form1[0].lastName[0]"));

    // Parse datasets and apply values
    parser.parse_datasets(datasets).unwrap();
    parser.apply_dataset_values().expect("few values");

    assert_eq!(parser.form.fields[0].value, Some("John".to_string()));
    assert_eq!(parser.form.fields[1].value, Some("Doe".to_string()));
}

#[test]
fn test_parse_field_with_options() {
    let template = r#"<?xml version="1.0"?>
<template>
    <subform name="form1">
        <field name="country">
            <ui>
                <choiceList/>
            </ui>
            <items>
                <text>United States</text>
                <text>Canada</text>
                <text>Mexico</text>
            </items>
        </field>
    </subform>
</template>"#;

    let mut parser = XfaParser::new();
    let form = parser.parse(template.as_bytes()).unwrap();

    assert_eq!(form.fields.len(), 1);
    assert_eq!(form.fields[0].name, "country");
    assert_eq!(form.fields[0].field_type, XfaFieldType::DropDown);
    assert_eq!(form.fields[0].options.len(), 3);
    assert_eq!(form.fields[0].options[0].text, "United States");
}

#[test]
fn test_parse_checkbox_field() {
    let template = r#"<?xml version="1.0"?>
<template>
    <subform name="form1">
        <field name="agree">
            <ui>
                <checkButton/>
            </ui>
            <caption>
                <value><text>I agree to the terms</text></value>
            </caption>
        </field>
    </subform>
</template>"#;

    let mut parser = XfaParser::new();
    let form = parser.parse(template.as_bytes()).unwrap();

    assert_eq!(form.fields.len(), 1);
    assert_eq!(form.fields[0].name, "agree");
    assert_eq!(form.fields[0].field_type, XfaFieldType::Checkbox);
}

#[test]
fn test_xfa_option() {
    let option = XfaOption {
        text: "Display Text".to_string(),
        value: "actual_value".to_string(),
    };

    assert_eq!(option.text, "Display Text");
    assert_eq!(option.value, "actual_value");
}

/// The path of a table's cell is far longer than the cell.
#[test]
fn test_a_table_of_many_short_cells_is_read_whole() {
    let cells: String = ('a'..='j').map(|c| format!("<{c}>1</{c}>")).collect();
    let rows = format!("<Row1>{cells}</Row1>").repeat(2_000);
    let datasets = format!(
        "<xfa:datasets xmlns:xfa=\"http://www.xfa.org/schema/xfa-data/1.0/\"><xfa:data>\
         <topmostSubform><Page1><SectionB><LineItems><Table1>{rows}</Table1></LineItems>\
         </SectionB></Page1></topmostSubform></xfa:data></xfa:datasets>"
    );
    let mut parser = XfaParser::new();
    parser.parse_datasets(&datasets).unwrap();
    assert_eq!(parser.form.dataset_values.len(), 20_000);
}

/// Each field carries the names of all it stands in, so a long one costs its
/// length once per field: a megabyte of XML asked for gigabytes.
#[test]
fn test_a_long_name_carried_by_many_fields_is_refused() {
    let name = "n".repeat(1 << 20);
    let template = |fields: String| {
        format!("<template><subform name=\"{name}\">{fields}</subform></template>")
    };
    let too_large = "Invalid PDF: the form data's fields are larger than its size allows";
    for field in [
        "<field name=\"a\"></field>",
        "<exclGroup name=\"a\"></exclGroup>",
    ] {
        let mut parser = XfaParser::new();
        assert!(parser.parse_template(&template(field.repeat(9))).is_ok(), "{field}");
        let refused = parser.parse_template(&template(field.repeat(100)));
        let refused = refused.unwrap_err().to_string();
        assert_eq!(refused, too_large);
    }
    let datasets = |rows: usize| {
        let rows = "<a>1</a>".repeat(rows);
        format!("<datasets><data><{name}>{rows}</{name}></data></datasets>")
    };
    let mut parser = XfaParser::new();
    assert!(parser.parse_datasets(&datasets(9)).is_ok());
    let refused = parser
        .parse_datasets(&datasets(100))
        .unwrap_err()
        .to_string();
    assert_eq!(refused, too_large);
}

/// Elements nest up to 256 deep; past that the packet is refused.
#[test]
fn test_elements_nest_up_to_the_limit() {
    let nested = |depth: usize| {
        let inner = depth - 1;
        format!("<template>{}{}</template>", "<area>".repeat(inner), "</area>".repeat(inner))
    };
    assert!(XfaParser::new().parse_template(&nested(256)).is_ok());
    let refused = XfaParser::new().parse_template(&nested(257)).unwrap_err();
    assert_eq!(refused.to_string(), "Invalid PDF: XFA elements nest too deeply");
}

/// Of several values a name could mean, the smallest binding's is taken,
/// whatever order they come in.
#[test]
fn test_a_name_means_the_smallest_binding_that_ends_in_it() {
    let values: HashMap<String, String> = ["c[0].x[0]", "a[0].x[0]", "b[0].x[0]", "a[0].b.y[0]"]
        .into_iter()
        .map(|binding| (binding.to_string(), format!("of {binding}")))
        .collect();
    let by_name = values_by_name(&values);
    assert_eq!(by_name["x[0]"].1, "of a[0].x[0]");
    assert_eq!(by_name["y[0]"].1, "of a[0].b.y[0]");
    assert_eq!(by_name["b.y[0]"].1, "of a[0].b.y[0]");
}

/// An element with very many attributes is read in time that grows with their
/// number, not with its square.
#[test]
fn test_very_many_attributes_are_read_once() {
    let many: String = (0..60_000).map(|i| format!(" a{i}=\"\"")).collect();
    let started = crate::test_clock::thread_cpu();
    let template = format!(
        "<template><subform name=\"form\"><field{many} name=\"last\"/></subform></template>"
    );
    let mut parser = XfaParser::new();
    parser.parse_template(&template).expect("template");
    let names: Vec<&str> = parser.form.fields.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["last"]);
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}

/// A field or a choice of a few bytes is a hundred times that in memory, and more once it
/// is converted: a form has as many as it can hold, and no more.
#[test]
fn test_a_form_has_no_more_fields_and_choices_than_it_can_hold() {
    let fields = MAX_FORM_BYTES / BYTES_OF_A_FIELD;
    let choices = MAX_FORM_BYTES / BYTES_OF_A_CHOICE;
    let read = |template: String| match XfaParser::new().parse(template.as_bytes()) {
        Ok(form) => Ok((form.fields.len(), form.fields.iter().map(|f| f.options.len()).sum())),
        Err(error) => Err(error.to_string()),
    };
    let too_many = "Invalid PDF: the XFA form has too many fields and choices".to_string();
    for field in ["<field/>", "<exclGroup/>"] {
        let form = |count| format!("<template>{}</template>", field.repeat(count));
        assert_eq!(read(form(fields)), Ok((fields, 0)));
        assert_eq!(read(form(fields + 1)), Err(too_many.clone()));
    }
    let list = |count| {
        let items = "<text/>".repeat(count);
        format!("<template><field><items>{items}</items></field></template>")
    };
    let beside_the_field = choices - BYTES_OF_A_FIELD / BYTES_OF_A_CHOICE;
    assert_eq!(read(list(beside_the_field)), Ok((1, beside_the_field)));
    assert_eq!(read(list(beside_the_field + 1)), Err(too_many.clone()));

    // Those of several template packets together, and anew for the next form.
    let packet = |count| {
        let fields = "<field/>".repeat(count);
        ("template".to_string(), format!("<template>{fields}</template>").into_bytes())
    };
    let mut parser = XfaParser::new();
    let mut read = |packets: &[(String, Vec<u8>)]| match parser.parse_packets(packets) {
        Ok(form) => Ok(form.fields.len()),
        Err(error) => Err(error.to_string()),
    };
    assert_eq!(read(&[packet(fields - 1), packet(1)]), Ok(fields));
    assert_eq!(read(&[packet(fields)]), Ok(fields));
    assert_eq!(read(&[packet(fields), packet(1)]), Err(too_many));
}

/// The packets are bounded together, as they are held: a byte that is no UTF-8 takes three.
#[test]
fn test_packets_are_bounded_together() {
    let too_large = "Invalid PDF: the packets of the XFA form have more than 64 MB";
    let packet = |bytes: usize| ("config".to_string(), vec![b' '; bytes]);
    let read = |packets: &[(String, Vec<u8>)]| XfaParser::new().parse_packets(packets);
    assert!(read(&[packet(MAX_PACKET_BYTES / 2), packet(MAX_PACKET_BYTES / 2)]).is_ok());
    let refused = read(&[
        packet(MAX_PACKET_BYTES / 2),
        packet(MAX_PACKET_BYTES / 2 + 1),
    ]);
    assert_eq!(refused.unwrap_err().to_string(), too_large);
    let refused = XfaParser::new().parse(&vec![0xFF; MAX_PACKET_BYTES / 3 + 1]);
    assert_eq!(refused.unwrap_err().to_string(), too_large);
    let whole = XfaParser::new().parse(&vec![b' '; MAX_PACKET_BYTES]);
    assert_eq!(whole.unwrap().template_xml.map(|xml| xml.len()), Some(MAX_PACKET_BYTES));
}
