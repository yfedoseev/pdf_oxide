use super::*;
use crate::fdf::{FdfField, FdfWriter, XfdfWriter};

#[test]
fn test_an_fdf_written_by_the_writer_reads_back_with_its_values() {
    let mut writer = FdfWriter::new();
    writer.add_field(FdfField::new("name", FdfValue::Text("Ada (Lovelace)".into())));
    writer.add_field(FdfField::new("agree", FdfValue::Name("Yes".into())));
    writer.add_field(FdfField::new("colors", FdfValue::Array(vec!["red".into(), "blue".into()])));
    writer.add_field(FdfField::new("empty", FdfValue::None));
    let entries = read_fdf(&writer.to_bytes().unwrap()).unwrap();
    assert_eq!(
        entries,
        vec![
            FdfEntry {
                name: "name".into(),
                value: FdfValue::Text("Ada (Lovelace)".into())
            },
            FdfEntry {
                name: "agree".into(),
                value: FdfValue::Name("Yes".into())
            },
            FdfEntry {
                name: "colors".into(),
                value: FdfValue::Array(vec!["red".into(), "blue".into()])
            },
        ],
        "a null value assigns nothing, so it is not an entry"
    );
}

#[test]
fn test_fdf_kids_are_named_under_their_parent() {
    let mut parent = FdfField::new("address", FdfValue::None);
    parent = parent.with_kid(FdfField::new("city", FdfValue::Text("Oslo".into())));
    let mut writer = FdfWriter::new();
    writer.add_field(parent);
    let entries = read_fdf(&writer.to_bytes().unwrap()).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "address.city");
}

#[test]
fn test_a_utf16_fdf_string_is_decoded() {
    let mut writer = FdfWriter::new();
    writer.add_field(FdfField::new("greeting", FdfValue::Text("Привет".into())));
    let entries = read_fdf(&writer.to_bytes().unwrap()).unwrap();
    assert_eq!(entries[0].value, FdfValue::Text("Привет".into()));
}

#[test]
fn test_a_file_that_is_not_an_fdf_is_an_error() {
    assert!(read_fdf(b"%PDF-1.7 hello").is_err());
    assert!(read_fdf(b"/FDF << /NoFields 1 >>").is_err());
    assert!(read_fdf(b"/FDF << /Fields [ << /V (x) >> ] >>").is_err());
}

#[test]
fn test_an_xfdf_written_by_the_writer_reads_back_with_its_values() {
    let mut writer = XfdfWriter::new();
    writer.add_field("name", "Ada & <Lovelace>");
    writer.add_field("city", "Oslo");
    let entries = read_xfdf(&writer.to_bytes()).unwrap();
    assert_eq!(
        entries,
        vec![
            FdfEntry {
                name: "name".into(),
                value: FdfValue::Text("Ada & <Lovelace>".into())
            },
            FdfEntry {
                name: "city".into(),
                value: FdfValue::Text("Oslo".into())
            },
        ]
    );
}

#[test]
fn test_xfdf_nested_fields_and_several_values() {
    let xml = br#"<?xml version="1.0"?>
            <xfdf xmlns="http://ns.adobe.com/xfdf/"><fields>
              <field name="address"><field name="city"><value>Oslo</value></field></field>
              <field name="colors"><value>red</value><value>blue</value></field>
              <field name="blank"/>
            </fields></xfdf>"#;
    let entries = read_xfdf(xml).unwrap();
    assert_eq!(entries[0].name, "address.city");
    assert_eq!(entries[1].value, FdfValue::Array(vec!["red".into(), "blue".into()]));
    assert_eq!(entries.len(), 2, "a field with no value assigns nothing");
}

#[test]
fn test_a_file_that_is_not_an_xfdf_is_an_error() {
    assert!(read_xfdf(b"hello").is_err());
    assert!(read_xfdf(b"<html><body/></html>").is_err());
    assert!(read_xfdf(b"<xfdf><fields><field><value>x</value></field></fields></xfdf>").is_err());
    assert!(read_xfdf(b"<xfdf><fields><field name=\"a\"><value>x</fields>").is_err());
}

#[test]
fn test_fdf_names_that_repeat_a_long_parent_path_are_refused() {
    // Sixty chains of parents with long names, then many one-letter children:
    // every child would carry the whole path, so the names outgrow the file.
    let long = "p".repeat(2000);
    let mut field = String::from("<< /T (k) /V (x) >>");
    for _ in 0..40 {
        field = format!("<< /T ({long}) /Kids [ {field} {field} ] >>");
        if field.len() > 3_000_000 {
            break;
        }
    }
    let fdf = format!("%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [ {field} ] >> >>\nendobj\n");
    assert!(read_fdf(fdf.as_bytes()).is_err());
}

#[test]
fn test_xfdf_names_that_repeat_a_long_parent_path_are_refused() {
    let long = "p".repeat(2000);
    let mut xml = String::from("<field name=\"k\"><value>x</value></field>");
    for _ in 0..40 {
        xml = format!("<field name=\"{long}\">{xml}{xml}</field>");
        if xml.len() > 3_000_000 {
            break;
        }
    }
    let xfdf = format!("<xfdf><fields>{xml}</fields></xfdf>");
    assert!(read_xfdf(xfdf.as_bytes()).is_err());
}

#[test]
fn test_an_fdf_with_fields_in_indirect_objects_is_read() {
    let fdf = b"%FDF-1.2\n\
            1 0 obj\n<< /FDF 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Fields [3 0 R 4 0 R] >>\nendobj\n\
            3 0 obj\n<< /T (name) /V 5 0 R >>\nendobj\n\
            4 0 obj\n<< /T (address) /Kids [6 0 R] >>\nendobj\n\
            5 0 obj\n(Ada)\nendobj\n\
            6 0 obj\n<< /T (city) /V (Oslo) >>\nendobj\n\
            trailer\n<< /Root 1 0 R >>\n%%EOF\n";
    let entries = read_fdf(fdf).unwrap();
    assert_eq!(
        entries,
        vec![
            FdfEntry {
                name: "name".into(),
                value: FdfValue::Text("Ada".into())
            },
            FdfEntry {
                name: "address.city".into(),
                value: FdfValue::Text("Oslo".into())
            },
        ]
    );
}

#[test]
fn test_a_reference_to_an_undefined_object_or_a_loop_is_an_error() {
    let missing = b"1 0 obj\n<< /FDF << /Fields [9 0 R] >> >>\nendobj\n";
    assert!(read_fdf(missing).is_err());
    let looped = b"1 0 obj\n<< /FDF << /Fields [2 0 R] >> >>\nendobj\n\
            2 0 obj\n3 0 R\nendobj\n3 0 obj\n2 0 R\nendobj\n";
    assert!(read_fdf(looped).is_err());
    let kids_loop = b"1 0 obj\n<< /FDF << /Fields [2 0 R] >> >>\nendobj\n\
            2 0 obj\n<< /T (a) /Kids [2 0 R] >>\nendobj\n";
    assert!(read_fdf(kids_loop).is_err());
}

#[test]
fn test_a_longer_key_that_begins_with_fdf_is_not_the_dictionary() {
    let fdf = b"%FDF-1.2\n1 0 obj\n<< /FDFVersion (x) /FDF << /Fields [ << /T (a) /V (1) >> ] >> >>\nendobj\n";
    assert_eq!(read_fdf(fdf).unwrap().len(), 1);
}

#[test]
fn test_an_xfdf_value_in_a_cdata_section_is_read() {
    let xml = br#"<xfdf><fields><field name="a"><value><![CDATA[A & B <c>]]></value></field></fields></xfdf>"#;
    let entries = read_xfdf(xml).unwrap();
    assert_eq!(entries[0].value, FdfValue::Text("A & B <c>".into()));
}

#[test]
fn test_a_chain_of_objects_each_referenced_twice_is_refused_not_expanded() {
    // Object n has two kids, both object n+1: 2^40 visits if each is read.
    let mut fdf = String::from("1 0 obj\n<< /FDF << /Fields [2 0 R] >> >>\nendobj\n");
    for n in 2..42 {
        fdf.push_str(&format!(
            "{n} 0 obj\n<< /T () /Kids [{m} 0 R {m} 0 R] >>\nendobj\n",
            m = n + 1
        ));
    }
    fdf.push_str("42 0 obj\n<< /T () /V (leaf) >>\nendobj\n");
    assert!(read_fdf(fdf.as_bytes()).is_err());
}

#[test]
fn test_an_object_header_inside_a_string_defines_nothing() {
    let fdf =
        b"1 0 obj\n<< /FDF << /Fields [5 0 R] >> /Junk (5 0 obj << /T (x) /V (y) >> ) >>\nendobj\n";
    assert!(read_fdf(fdf).is_err(), "object 5 is not defined, only mentioned in a string");
}

#[test]
fn test_many_object_headers_inside_one_body_are_read_once() {
    let filler = "1 0 obj ".repeat(50_000);
    let fdf = format!(
        "1 0 obj\n<< /FDF << /Fields [ << /T (a) /V (1) >> ] >> /Junk ({filler}) >>\nendobj\n"
    );
    let started = crate::test_clock::thread_cpu();
    assert_eq!(read_fdf(fdf.as_bytes()).unwrap().len(), 1);
    assert!(
        crate::test_clock::thread_cpu()
            .saturating_sub(started)
            .as_secs()
            < 5,
        "scanning the headers took {:?}",
        crate::test_clock::thread_cpu().saturating_sub(started)
    );
}

#[test]
fn test_an_array_of_empty_strings_referenced_many_times_is_refused() {
    // One array of 20,000 empty strings, referenced by a doubling chain of fields.
    let items = "() ".repeat(20_000);
    let mut fdf = String::from("1 0 obj\n<< /FDF << /Fields [2 0 R] >> >>\nendobj\n");
    fdf.push_str(&format!("100 0 obj\n[ {items} ]\nendobj\n"));
    for n in 2..30 {
        fdf.push_str(&format!(
            "{n} 0 obj\n<< /T () /V 100 0 R /Kids [{m} 0 R {m} 0 R] >>\nendobj\n",
            m = n + 1
        ));
    }
    fdf.push_str("30 0 obj\n<< /T () /V 100 0 R >>\nendobj\n");
    assert!(read_fdf(fdf.as_bytes()).is_err());
}

#[test]
fn test_a_string_that_holds_endobj_does_not_truncate_or_fake_an_object() {
    let fdf = b"1 0 obj\n<< /FDF << /Fields [2 0 R 5 0 R] >> >>\nendobj\n\
            2 0 obj\n<< /T (a) /V (send endobj here) >>\nendobj\n\
            3 0 obj\n<< /Junk (endobj 5 0 obj << /T (fake) /V (no) >>) >>\nendobj\n\
            5 0 obj\n<< /T (real) /V (yes) >>\nendobj\n";
    let entries = read_fdf(fdf).unwrap();
    assert_eq!(
        entries,
        vec![
            FdfEntry {
                name: "a".into(),
                value: FdfValue::Text("send endobj here".into())
            },
            FdfEntry {
                name: "real".into(),
                value: FdfValue::Text("yes".into())
            },
        ]
    );
}

#[test]
fn test_an_object_without_endobj_does_not_hide_the_next_one() {
    let fdf =
        b"1 0 obj\n<< /FDF 2 0 R >>\n2 0 obj\n<< /Fields [ << /T (a) /V (1) >> ] >>\nendobj\n";
    assert_eq!(read_fdf(fdf).unwrap().len(), 1);
}

#[test]
fn test_objects_inside_a_stream_are_not_defined() {
    let fdf = b"1 0 obj\n<< /FDF << /Fields [5 0 R] >> >>\nendobj\n\
            9 0 obj\n<< /Length 60 >>\nstream\n5 0 obj << /T (fake) /V (no) >> endobj\nendstream\nendobj\n\
            5 0 obj\n<< /T (real) /V (yes) >>\nendobj\n";
    let entries = read_fdf(fdf).unwrap();
    assert_eq!(entries[0].name, "real");
}

#[test]
fn test_many_headers_inside_an_unterminated_string_are_read_once() {
    let filler = "1 0 obj ".repeat(60_000);
    // The string never closes: every header inside it is inside the string.
    let fdf = format!("1 0 obj\n<< /FDF << /Fields [] >> /Junk ({filler}\n");
    let started = crate::test_clock::thread_cpu();
    let _ = read_fdf(fdf.as_bytes());
    assert!(
        crate::test_clock::thread_cpu()
            .saturating_sub(started)
            .as_secs()
            < 5,
        "scanning the headers took {:?}",
        crate::test_clock::thread_cpu().saturating_sub(started)
    );
}

/// An element with very many attributes is read in time that grows with their
/// number, not with its square.
#[test]
fn test_very_many_attributes_are_read_once() {
    let many: String = (0..60_000).map(|i| format!(" a{i}=\"\"")).collect();
    let started = crate::test_clock::thread_cpu();
    let xfdf = format!(
        "<xfdf><fields><field{many} name=\"last\"><value>x</value></field></fields></xfdf>"
    );
    assert_eq!(
        read_xfdf(xfdf.as_bytes()).expect("xfdf"),
        [FdfEntry {
            name: "last".into(),
            value: FdfValue::Text("x".into())
        }]
    );
    let taken = crate::test_clock::thread_cpu().saturating_sub(started);
    assert!(taken < std::time::Duration::from_secs(5), "{taken:?}");
}
