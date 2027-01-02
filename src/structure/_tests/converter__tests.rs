use super::*;

#[test]
fn test_converter_creation() {
    let mcid_map = HashMap::new();
    let _converter = StructureConverter::new(mcid_map);
}

#[test]
fn test_calculate_bbox_empty() {
    let bbox = StructureConverter::calculate_bbox(&[]);
    assert_eq!(bbox.x, 0.0);
    assert_eq!(bbox.y, 0.0);
    assert_eq!(bbox.width, 0.0);
    assert_eq!(bbox.height, 0.0);
}

#[test]
fn test_extract_alt_text() {
    let mut attrs = HashMap::new();
    attrs.insert("Alt".to_string(), Object::String(b"Alt text".to_vec()));

    let alt_text = StructureConverter::extract_alt_text(&attrs);
    assert_eq!(alt_text, Some("Alt text".to_string()));
}

#[test]
fn test_extract_language() {
    let mut attrs = HashMap::new();
    attrs.insert("Lang".to_string(), Object::String(b"en-US".to_vec()));

    let lang = StructureConverter::extract_language(&attrs);
    assert_eq!(lang, Some("en-US".to_string()));
}

#[test]
fn test_format_struct_type() {
    assert_eq!(StructureConverter::format_struct_type(&StructType::Document), "Document");
    assert_eq!(StructureConverter::format_struct_type(&StructType::H1), "H1");
    assert_eq!(StructureConverter::format_struct_type(&StructType::P), "P");
    assert_eq!(StructureConverter::format_struct_type(&StructType::Table), "Table");
}

#[test]
fn test_format_struct_type_all_variants() {
    // Test all standard structure types
    let cases = vec![
        (StructType::Document, "Document"),
        (StructType::Part, "Part"),
        (StructType::Art, "Article"),
        (StructType::Sect, "Section"),
        (StructType::Div, "Division"),
        (StructType::P, "P"),
        (StructType::H, "H"),
        (StructType::H1, "H1"),
        (StructType::H2, "H2"),
        (StructType::H3, "H3"),
        (StructType::H4, "H4"),
        (StructType::H5, "H5"),
        (StructType::H6, "H6"),
        (StructType::L, "List"),
        (StructType::LI, "ListItem"),
        (StructType::Lbl, "Label"),
        (StructType::LBody, "ListBody"),
        (StructType::Table, "Table"),
        (StructType::THead, "TableHead"),
        (StructType::TBody, "TableBody"),
        (StructType::TFoot, "TableFoot"),
        (StructType::TR, "TableRow"),
        (StructType::TH, "TableHeader"),
        (StructType::TD, "TableData"),
        (StructType::Span, "Span"),
        (StructType::Quote, "Quote"),
        (StructType::Note, "Note"),
        (StructType::Reference, "Reference"),
        (StructType::BibEntry, "BibEntry"),
        (StructType::Code, "Code"),
        (StructType::Link, "Link"),
        (StructType::Annot, "Annotation"),
        (StructType::Figure, "Figure"),
        (StructType::Formula, "Formula"),
        (StructType::Form, "Form"),
        (StructType::WB, "WordBreak"),
        (StructType::Custom("MyType".to_string()), "MyType"),
    ];
    for (st, expected) in cases {
        assert_eq!(StructureConverter::format_struct_type(&st), expected);
    }
}

#[test]
fn test_extract_alt_text_missing() {
    let attrs = HashMap::new();
    assert_eq!(StructureConverter::extract_alt_text(&attrs), None);
}

#[test]
fn test_extract_alt_text_wrong_type() {
    let mut attrs = HashMap::new();
    attrs.insert("Alt".to_string(), Object::Integer(42));
    assert_eq!(StructureConverter::extract_alt_text(&attrs), None);
}

#[test]
fn test_extract_language_missing() {
    let attrs = HashMap::new();
    assert_eq!(StructureConverter::extract_language(&attrs), None);
}

#[test]
fn test_extract_language_wrong_type() {
    let mut attrs = HashMap::new();
    attrs.insert("Lang".to_string(), Object::Integer(1));
    assert_eq!(StructureConverter::extract_language(&attrs), None);
}

#[test]
fn test_convert_simple_struct_elem() {
    use crate::elements::{FontSpec, TextContent, TextStyle};
    use crate::geometry::Rect;

    let mut mcid_map: HashMap<u32, Vec<ContentElement>> = HashMap::new();
    mcid_map.insert(
        0,
        vec![ContentElement::Text(TextContent::new(
            "Hello",
            Rect::new(10.0, 20.0, 100.0, 12.0),
            FontSpec::default(),
            TextStyle::default(),
        ))],
    );

    let converter = StructureConverter::new(mcid_map);

    let mut elem = StructElem::new(StructType::P);
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let result = converter.convert_struct_elem(&elem).unwrap();
    assert_eq!(result.structure_type, "P");
    assert_eq!(result.children.len(), 1);
}

#[test]
fn test_convert_nested_struct_elem() {
    let mcid_map: HashMap<u32, Vec<ContentElement>> = HashMap::new();
    let converter = StructureConverter::new(mcid_map);

    let mut root = StructElem::new(StructType::Document);
    let child_p = StructElem::new(StructType::P);
    root.add_child(StructChild::StructElem(Box::new(child_p)));

    let result = converter.convert_struct_elem(&root).unwrap();
    assert_eq!(result.structure_type, "Document");
    assert_eq!(result.children.len(), 1);
}

#[test]
fn test_convert_with_object_ref() {
    let mcid_map: HashMap<u32, Vec<ContentElement>> = HashMap::new();
    let converter = StructureConverter::new(mcid_map);

    let mut elem = StructElem::new(StructType::Div);
    elem.add_child(StructChild::ObjectRef(42, 0));

    let result = converter.convert_struct_elem(&elem).unwrap();
    assert_eq!(result.structure_type, "Division");
    // ObjectRef is silently skipped
    assert_eq!(result.children.len(), 0);
}

#[test]
fn test_convert_missing_mcid() {
    let mcid_map: HashMap<u32, Vec<ContentElement>> = HashMap::new();
    let converter = StructureConverter::new(mcid_map);

    let mut elem = StructElem::new(StructType::Span);
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 999,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let result = converter.convert_struct_elem(&elem).unwrap();
    // Missing MCIDs are silently skipped
    assert_eq!(result.children.len(), 0);
}

#[test]
fn test_convert_with_alt_text_and_language() {
    let mcid_map: HashMap<u32, Vec<ContentElement>> = HashMap::new();
    let converter = StructureConverter::new(mcid_map);

    let mut elem = StructElem::new(StructType::Figure);
    elem.attributes
        .insert("Alt".to_string(), Object::String(b"A photo".to_vec()));
    elem.attributes
        .insert("Lang".to_string(), Object::String(b"en".to_vec()));

    let result = converter.convert_struct_elem(&elem).unwrap();
    assert_eq!(result.alt_text, Some("A photo".to_string()));
    assert_eq!(result.language, Some("en".to_string()));
}

/// §14.9.3: the element's own `/Alt` (decoded as a text string when the
/// element is parsed) is the alternate description, ahead of any
/// attribute-dictionary `Alt`.
#[test]
fn test_element_alt_comes_before_an_attribute_alt() {
    let converter = StructureConverter::new(HashMap::new());
    let mut elem = StructElem::new(StructType::Figure);
    elem.alt_text = Some("Ünïcode description".to_string());
    elem.attributes
        .insert("Alt".to_string(), Object::String(b"attribute".to_vec()));
    let result = converter.convert_struct_elem(&elem).unwrap();
    assert_eq!(result.alt_text.as_deref(), Some("Ünïcode description"));
}

#[test]
fn test_calculate_bbox_with_children() {
    use crate::elements::{FontSpec, TextContent, TextStyle};
    use crate::geometry::Rect;

    let children = vec![
        ContentElement::Text(TextContent::new(
            "A",
            Rect::new(10.0, 20.0, 50.0, 12.0),
            FontSpec::default(),
            TextStyle::default(),
        )),
        ContentElement::Text(TextContent::new(
            "B",
            Rect::new(100.0, 50.0, 80.0, 14.0),
            FontSpec::default(),
            TextStyle::default(),
        )),
    ];

    let bbox = StructureConverter::calculate_bbox(&children);
    assert!(bbox.x <= 10.0);
    assert!(bbox.y <= 20.0);
    assert!(bbox.x + bbox.width >= 180.0); // 100 + 80
    assert!(bbox.y + bbox.height >= 64.0); // 50 + 14
}

/// Marked content that several elements name is that of the first: repeated in each, a
/// small tree of many references made a page of any size.
#[test]
fn test_marked_content_is_that_of_the_first_element_that_names_it() {
    let text = || {
        ContentElement::Text(crate::elements::TextContent {
            text: "once".to_string(),
            ..Default::default()
        })
    };
    let converter = StructureConverter::new(HashMap::from([(7, vec![text()])]));
    let mut root = StructElem::new(StructType::Document);
    for _ in 0..3 {
        let mut paragraph = StructElem::new(StructType::P);
        for _ in 0..2 {
            paragraph.add_child(StructChild::MarkedContentRef {
                mcid: 7,
                page: 0,
                scope: crate::structure::McidScope::Page(0),
            });
        }
        root.add_child(StructChild::StructElem(Box::new(paragraph)));
    }
    let converted = converter.convert_struct_elem(&root).expect("convert");
    let held: Vec<usize> = converted
        .children
        .iter()
        .map(|child| match child {
            ContentElement::Structure(paragraph) => paragraph.children.len(),
            _ => usize::MAX,
        })
        .collect();
    assert_eq!(held, [1, 0, 0]);
}

/// A marked-content number is of one page (§14.7.4.2): the element that has it on a page
/// takes nothing from one that has the same number on another.
#[test]
fn test_one_number_on_two_pages_is_two_sequences() {
    let text = ContentElement::Text(crate::elements::TextContent {
        text: "words".to_string(),
        ..Default::default()
    });
    let converter = StructureConverter::new(HashMap::from([(7, vec![text])]));
    let mut root = StructElem::new(StructType::Document);
    for page in [0, 1, 1] {
        let mut paragraph = StructElem::new(StructType::P);
        paragraph.add_child(StructChild::MarkedContentRef {
            mcid: 7,
            page,
            scope: crate::structure::McidScope::Page(page),
        });
        root.add_child(StructChild::StructElem(Box::new(paragraph)));
    }
    let converted = converter.convert_struct_elem(&root).expect("convert");
    let held: Vec<usize> = converted
        .children
        .iter()
        .map(|child| match child {
            ContentElement::Structure(paragraph) => paragraph.children.len(),
            _ => usize::MAX,
        })
        .collect();
    assert_eq!(held, [1, 1, 0]);
}
