//! What an XFA form holds is read and converted without losses: the fields of each page, text
//! with references in it, the values behind the items of a choice, and fields without a place.

use std::collections::BTreeMap;

use pdf_oxide::xfa::{ConvertedField, ConvertedPage, XfaConverter, XfaForm, XfaParser};

fn parsed(xml: &str) -> XfaForm {
    XfaParser::new()
        .parse(xml.as_bytes())
        .expect("the form is read")
}

fn pages_of(form: &XfaForm) -> Vec<(&str, Vec<&str>)> {
    let pages = form.pages.iter();
    pages
        .map(|page| {
            let fields = page.fields.iter().map(|field| field.name.as_str());
            (page.name.as_str(), fields.collect())
        })
        .collect()
}

#[test]
fn test_the_fields_of_each_page_are_kept() {
    let form = parsed(
        r#"<template><subform name="form1">
<subform name="Page1"><field name="a"/><subform name="PageHeader"><field name="b"/></subform>
<field name="c"/></subform>
<subform name="Page2"><field name="d"/></subform>
</subform></template>"#,
    );
    assert_eq!(pages_of(&form), [("Page1", vec!["a", "b", "c"]), ("Page2", vec!["d"])]);
    let converted = XfaConverter::new().convert(&form).unwrap();
    assert_eq!(converted.field_count, 4);
}

/// A page can be the outermost subform. What is in it belongs to it.
#[test]
fn test_a_header_in_the_outermost_page_is_a_part_of_it() {
    let form = parsed(
        r#"<template><subform name="Page1"><field name="a"/>
<subform name="PageHeader"><field name="b"/></subform><field name="c"/></subform></template>"#,
    );
    assert_eq!(pages_of(&form), [("Page1", vec!["a", "b", "c"])]);
}

/// Each field of a name gets a copy of the value of that name.
#[test]
fn test_the_copies_of_a_value_are_bounded() {
    let form = |fields: usize| {
        let value = "v".repeat(1 << 20);
        format!(
            "<xdp><template><subform name=\"form\">{}</subform></template>\
             <datasets><data><form><a>{value}</a></form></data></datasets></xdp>",
            "<field name=\"a\"/>".repeat(fields)
        )
    };
    let read = |xml: String| XfaParser::new().parse(xml.as_bytes());
    let filled = read(form(30)).unwrap();
    assert!(filled
        .fields
        .iter()
        .all(|field| field.value.as_ref().map(String::len) == Some(1 << 20)));
    let refused = read(form(40)).unwrap_err().to_string();
    assert_eq!(refused, "Invalid PDF: the form data's fields are larger than its size allows");
}

/// One with a number in its name is a page only if the number ends it.
#[test]
fn test_a_form_with_a_number_in_its_name_is_not_a_page() {
    let form = parsed(
        r#"<template><subform name="Page2027Form"><subform name="Page1"><field name="a"/></subform>
<subform name="Page2"><field name="b"/></subform></subform></template>"#,
    );
    assert_eq!(pages_of(&form), [("Page1", vec!["a"]), ("Page2", vec!["b"])]);
}

/// A form read before with the same parser, and a packet before this one, leave a field empty.
/// The value that is there counts.
#[test]
fn test_a_value_counts_after_an_empty_one_was_read() {
    let template = r#"<template><subform name="form"><field name="a"/></subform></template>"#;
    let data = |field: &str| format!("<datasets><data><form>{field}</form></data></datasets>");
    let value = |form: XfaForm| form.fields[0].value.clone();
    let mut parser = XfaParser::new();
    let empty = format!("<xdp>{template}{}</xdp>", data("<a/>"));
    assert_eq!(value(parser.parse(empty.as_bytes()).unwrap()).as_deref(), Some(""));
    let filled = format!("<xdp>{template}{}</xdp>", data("<a>x</a>"));
    assert_eq!(value(parser.parse(filled.as_bytes()).unwrap()).as_deref(), Some("x"));
    let packets = [
        ("template".to_string(), template.as_bytes().to_vec()),
        ("datasets".to_string(), data("<a/>").into_bytes()),
        ("datasets".to_string(), data("<a>x</a>").into_bytes()),
    ];
    assert_eq!(value(parser.parse_packets(&packets).unwrap()).as_deref(), Some("x"));
}

/// A parser that is used again keeps nothing of the form before, also not of a broken one.
#[test]
fn test_a_parser_used_again_starts_anew() {
    let mut parser = XfaParser::new();
    let first = r#"<template><subform name="Page1"><field name="a"/></subform></template>"#;
    let broken = r#"<template><subform name="Page9"><field name="x"/></template>"#;
    let second = r#"<template><subform name="Page2"><field name="b"/></subform></template>"#;
    assert_eq!(pages_of(&parser.parse(first.as_bytes()).unwrap()), [("Page1", vec!["a"])]);
    let _ = parser.parse(broken.as_bytes());
    assert_eq!(pages_of(&parser.parse(second.as_bytes()).unwrap()), [("Page2", vec!["b"])]);
    let packets = [("template".to_string(), second.as_bytes().to_vec())];
    assert_eq!(pages_of(&parser.parse_packets(&packets).unwrap()), [("Page2", vec!["b"])]);
}

/// The outermost subform is the form, also where its name has the word in it.
#[test]
fn test_the_pages_of_a_form_named_after_them_are_told_apart() {
    let form = parsed(
        r#"<template><subform name="TwoPageForm"><field name="z"/>
<subform name="Page1"><field name="a"/></subform><subform><field name="b"/></subform>
<subform name="Page2"/><subform name="Page3"><field name="c"/></subform>
</subform></template>"#,
    );
    assert_eq!(
        pages_of(&form),
        [
            ("TwoPageForm", vec!["z"]),
            ("Page1", vec!["a", "b"]),
            ("Page3", vec!["c"])
        ]
    );
    let bindings: Vec<_> = form
        .fields
        .iter()
        .map(|field| field.binding.as_str())
        .collect();
    let expected = [
        "TwoPageForm[0].z[0]",
        "TwoPageForm[0].Page1[0].a[0]",
        "TwoPageForm[0].b[0]",
        "TwoPageForm[0].Page3[0].c[0]",
    ];
    assert_eq!(bindings, expected, "a subform without a name is no part of a binding");
}

#[test]
fn test_text_is_read_with_its_references() {
    let form = parsed(
        r#"<xdp><template><subform name="form1"><field name="firm">
<caption><value><text>Name &amp; place</text></value></caption>
<toolTip>1 &lt; 2 &#8211; 3</toolTip>
<value><text>none</text></value>
</field></subform></template>
<datasets><data><form1><firm> Smith &amp; Sons <![CDATA[<Ltd>]]> &unknown; </firm></form1></data></datasets></xdp>"#,
    );
    let firm = form.get_field("firm").unwrap();
    assert_eq!(firm.caption.as_deref(), Some("Name & place"));
    assert_eq!(firm.tooltip.as_deref(), Some("1 < 2 \u{2013} 3"));
    assert_eq!(firm.value.as_deref(), Some("Smith & Sons <Ltd> &unknown;"));
}

#[test]
fn test_each_element_of_the_data_has_its_own_text() {
    let form = parsed(
        "<datasets><data><form><data>7</data><a>x<b>y</b></a><c>z<d></d></c></form></data></datasets>",
    );
    let values: BTreeMap<_, _> = form.dataset_values.iter().collect();
    let values: Vec<_> = values
        .into_iter()
        .map(|(binding, value)| (binding.as_str(), value.as_str()))
        .collect();
    let expected = [
        ("form[0].a[0]", "x"),
        ("form[0].a[0].b[0]", "y"),
        ("form[0].c[0]", "z"),
        ("form[0].data[0]", "7"),
    ];
    assert_eq!(values, expected);
}

#[test]
fn test_the_saved_items_are_the_values_of_those_shown() {
    let form = parsed(
        r#"<template><subform name="form1"><field name="country"><ui><choiceList/></ui>
<items><text>Austria</text><text>Belgium</text></items>
<items save="1"><text>AT</text><text>BE</text></items>
</field></subform></template>"#,
    );
    let options: Vec<_> = form.fields[0]
        .options
        .iter()
        .map(|option| (option.text.as_str(), option.value.as_str()))
        .collect();
    assert_eq!(options, [("Austria", "AT"), ("Belgium", "BE")]);
}

#[test]
fn test_fields_without_a_place_do_not_cover_each_other() {
    let fields: String = (0..40).map(|n| format!("<field name=\"f{n}\"/>")).collect();
    for form in [
        format!("<template><subform name=\"form1\">{fields}</subform></template>"),
        format!("<template>{fields}</template>"),
    ] {
        let converted = XfaConverter::new().convert(&parsed(&form)).unwrap();
        assert_eq!(converted.field_count, 40);
        let heights = |page: &ConvertedPage| -> Vec<f32> {
            page.fields.iter().map(|field| field.rect().y).collect()
        };
        // 648 points between the margins, and 44 for a field with the space after it.
        let first: Vec<f32> = (0..15).map(|n| 700.0 - 44.0 * n as f32).collect();
        let pages: Vec<_> = converted.pages.iter().map(heights).collect();
        assert_eq!(pages, [first.clone(), first.clone(), first[..10].to_vec()]);
        let indices: Vec<_> = converted.pages.iter().map(|page| page.index).collect();
        assert_eq!(indices, [0, 1, 2]);
    }
}

/// The buttons of a group stand below each other, and the next field below them.
#[test]
fn test_a_field_without_a_place_stands_below_the_buttons_before_it() {
    let button = |name: &str| format!("<field name=\"{name}\"><ui><checkButton/></ui></field>");
    let form = parsed(&format!(
        "<template><subform name=\"form1\"><exclGroup name=\"g\">{}{}{}</exclGroup>\
         <field name=\"next\"/></subform></template>",
        button("a"),
        button("b"),
        button("c"),
    ));
    let converted = XfaConverter::new().convert(&form).unwrap();
    let fields = &converted.pages[0].fields;
    let ConvertedField::RadioGroup(group) = &fields[0] else {
        panic!("a group of buttons");
    };
    let buttons: Vec<f32> = group.buttons().iter().map(|b| b.rect().y).collect();
    assert_eq!(buttons, [700.0, 676.0, 652.0]);
    assert_eq!(fields[1].rect().y, 608.0);
}

#[test]
fn test_data_can_be_called_data_from_the_outermost_element_on() {
    let form = parsed(
        "<xfa:datasets><xfa:data><data>v<data>w</data></data><data>x</data></xfa:data></xfa:datasets>",
    );
    let values: BTreeMap<_, _> = form.dataset_values.iter().collect();
    let values: Vec<_> = values
        .into_iter()
        .map(|(binding, value)| (binding.as_str(), value.as_str()))
        .collect();
    assert_eq!(values, [("data[0]", "v"), ("data[0].data[0]", "w"), ("data[1]", "x")]);
}

#[test]
fn test_the_default_of_a_field_is_the_text_in_its_value() {
    let form = parsed(
        r#"<template><subform name="form1">
<field name="a"><caption><value><text>A</text></value></caption><value><text>one</text></value></field>
<field name="b"><value><integer>2</integer></value></field>
<field name="c"><caption><value><text>C</text><text>c</text></value></caption></field>
<field name="d"><value><decimal>1.5</decimal></value></field>
<field name="e"><value><date>2027-01-01</date></value></field>
</subform></template>"#,
    );
    let defaults: Vec<_> = form
        .fields
        .iter()
        .map(|field| (field.caption.as_deref(), field.default_value.as_deref()))
        .collect();
    assert_eq!(
        defaults,
        [
            (Some("A"), Some("one")),
            (None, Some("2")),
            (Some("C"), None),
            (None, Some("1.5")),
            (None, Some("2027-01-01"))
        ]
    );
}

/// The data says that the field is empty; the default is for a field the data does not know.
#[test]
fn test_a_field_the_data_leaves_empty_does_not_take_its_default() {
    let field =
        |name: &str| format!("<field name=\"{name}\"><value><text>default</text></value></field>");
    let form = parsed(&format!(
        "<xdp><template><subform name=\"form\">{}{}{}{}</subform></template>\
         <datasets><data><form><a></a><b/><c>c</c></form></data></datasets></xdp>",
        field("a"),
        field("b"),
        field("c"),
        field("d"),
    ));
    let values: Vec<_> = form
        .fields
        .iter()
        .map(|field| field.value.as_deref())
        .collect();
    assert_eq!(values, [Some(""), Some(""), Some("c"), None]);
    let converted = XfaConverter::new().convert(&form).unwrap();
    let page = pdf_oxide::object::ObjectRef::new(1, 0);
    let shown: Vec<_> = converted.pages[0]
        .fields
        .iter()
        .map(|field| match field {
            ConvertedField::Text(text) => text.build_entry(page).field_dict.get("V").cloned(),
            _ => panic!("four text fields"),
        })
        .collect();
    let text = |value: &str| Some(pdf_oxide::object::Object::String(value.into()));
    assert_eq!(shown, [None, None, text("c"), text("default")]);
}
