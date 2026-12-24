//! PDF date strings are parsed, and the writer emits them with their zone.
//!
//! §7.9.4: `D:YYYYMMDDHHmmSSOHH'mm'`, every field after the year optional.
//! Dates were only ever returned as raw strings, and the embedded-file writer
//! dropped the `Z` of a UTC date and wrote `+02:00` as `+0200` with no
//! apostrophes.

use pdf_oxide::date::PdfDate;

#[test]
fn test_a_pdf_date_is_parsed() {
    let d = PdfDate::parse("D:20240115103045+02'00'").unwrap();
    assert_eq!((d.year, d.month, d.day, d.hour, d.minute, d.second), (2024, 1, 15, 10, 30, 45));
    assert_eq!(d.offset_minutes, Some(120));
    assert_eq!(d.unix_timestamp(), 1_705_307_445); // 2024-01-15T08:30:45Z
    assert_eq!(d.to_string(), "D:20240115103045+02'00'");

    let short = PdfDate::parse("D:1998").unwrap();
    assert_eq!((short.month, short.day, short.hour), (1, 1, 0));
    assert_eq!(short.offset_minutes, None);

    assert_eq!(PdfDate::parse("D:2024011500Z").unwrap().to_string(), "D:20240115000000Z");
    assert!(PdfDate::parse("D:20240115Z").is_none(), "a zone without an hour");
    assert!(PdfDate::parse("yesterday").is_none());
    assert!(PdfDate::parse("D:20241315").is_none(), "month 13");
}

#[test]
fn test_document_info_dates_are_parsed() {
    let info = pdf_oxide::editor::DocumentInfo {
        creation_date: Some("D:20240101120000Z".to_string()),
        ..Default::default()
    };
    assert_eq!(info.parsed_creation_date().unwrap().unix_timestamp(), 1_704_110_400);
    assert!(info.parsed_mod_date().is_none());
}

#[test]
fn test_an_embedded_files_dates_keep_their_zone() {
    use pdf_oxide::writer::EmbeddedFile;
    let file = EmbeddedFile::new("a.txt", b"x".to_vec())
        .with_creation_date("2024-01-15T10:30:00Z")
        .with_modification_date("2024-01-15T10:30:00+02:00");
    let dict = file.build_stream_dict();
    let params = dict
        .get("Params")
        .and_then(|p| p.as_dict())
        .expect("/Params");
    let date = |k: &str| String::from_utf8(params.get(k).unwrap().as_string().unwrap().to_vec());
    assert_eq!(date("CreationDate").unwrap(), "D:20240115103000Z");
    assert_eq!(date("ModDate").unwrap(), "D:20240115103000+02'00'");
}
