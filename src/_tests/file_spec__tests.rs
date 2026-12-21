use super::*;

/// §7.11.2.1: `(in\\/out)` is the one-component file name `in/out`, and
/// §7.11.2.4: `<89 5C 5C>` is the two-byte code `<89 5C>`.
#[test]
fn test_reverse_solidus_escapes_the_next_byte() {
    let spec = FileSpecString::parse(b"in\\/out");
    assert_eq!(spec.components(), [b"in/out".to_vec()]);
    let spec = FileSpecString::parse(&[0x89, 0x5C, 0x5C]);
    assert_eq!(spec.components(), [vec![0x89, 0x5C]]);
}

/// §7.11.2.2 EXAMPLE 1 and 2: a relative specification replaces the
/// container's file name, and each `..` cancels the component before it.
#[test]
fn test_relative_specifications_resolve_against_the_container() {
    let container = FileSpecString::parse(b"/HardDisk/PDFDocuments/AnnualReport/Summary.pdf");
    let resolved = FileSpecString::parse(b"ArtFiles/Figure1.pdf").resolve_against(&container);
    assert_eq!(resolved.to_unix(), b"/HardDisk/PDFDocuments/AnnualReport/ArtFiles/Figure1.pdf");
    let up = FileSpecString::parse(b"../../ArtFiles/Figure1.pdf").resolve_against(&container);
    assert_eq!(up.to_unix(), b"/HardDisk/ArtFiles/Figure1.pdf");
    assert!(up.is_absolute());
    assert_eq!(up.file_name(), b"Figure1.pdf");
}

/// §7.11.2.3 and Table 43: the platform file names of a specification.
#[test]
fn test_platform_file_names_follow_table_43() {
    assert_eq!(FileSpecString::parse(b"//pdfdocs/spec.pdf").to_dos(), b"\\pdfdocs\\spec.pdf");
    assert_eq!(FileSpecString::parse(b"/r/pdfdocs/spec.pdf").to_dos(), b"r:\\pdfdocs\\spec.pdf");
    assert_eq!(
        FileSpecString::parse(b"/pclib/eng/pdfdocs/spec.pdf").to_dos(),
        b"pclib/eng:\\pdfdocs\\spec.pdf"
    );
    assert_eq!(FileSpecString::parse(b"pdfdocs/spec.pdf").to_dos(), b"pdfdocs\\spec.pdf");
    assert_eq!(
        FileSpecString::parse(b"/Mac HD/PDFDocs/spec.pdf").to_mac(),
        b"Mac HD:PDFDocs:spec.pdf"
    );
    assert_eq!(FileSpecString::parse(b"pdfdocs/spec.pdf").to_mac(), b":pdfdocs:spec.pdf");
    assert_eq!(
        FileSpecString::parse(b"/user/fred/pdfdocs/spec.pdf").to_unix(),
        b"/user/fred/pdfdocs/spec.pdf"
    );
}
