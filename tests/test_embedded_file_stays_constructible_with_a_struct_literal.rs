//! `EmbeddedFile` has the same public fields as in the previous release, so code
//! that builds it with a struct literal keeps compiling: the type is not
//! `#[non_exhaustive]` (that would break every such caller for no new field).

use pdf_oxide::writer::EmbeddedFile;

#[test]
fn test_an_embedded_file_can_be_built_with_a_struct_literal() {
    let file = EmbeddedFile {
        name: "data.csv".to_string(),
        data: b"a,b\n1,2\n".to_vec(),
        description: Some("sample".to_string()),
        mime_type: Some("text/csv".to_string()),
        creation_date: None,
        modification_date: None,
        af_relationship: None,
    };
    assert_eq!(file.name, "data.csv");
}
