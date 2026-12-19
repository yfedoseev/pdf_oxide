//! Every date the library writes keeps its exact format: the PDF date of a
//! modification stamp (ISO 32000-1 §7.9.4), the XMP dates derived from it
//! (ISO 8601 in UTC), the RFC 3339 time of the cryptographic inventory, the
//! date and time a page template draws, and the public ISO timestamp. And
//! the dependency tree carries no unmaintained date crate.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// `/Info` and an XMP packet, both dated 2020.
fn pdf() -> Vec<u8> {
    let xmp = r#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"
  xmlns:xmp="http://ns.adobe.com/xap/1.0/"
  xmp:ModifyDate="2020-01-01T00:00:00Z" xmp:MetadataDate="2020-01-01T00:00:00Z">
<dc:title><rdf:Alt><rdf:li xml:lang="x-default">Old</rdf:li></rdf:Alt></dc:title>
</rdf:Description>
</rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"#;
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /Metadata 4 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        ),
        "<< /Title (Old) /ModDate (D:20200101000000Z) >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    pdf
}

/// The document saved after a title edit, with `/ModDate` set to `mod_date`
/// when given (otherwise the save stamps it).
fn saved(mod_date: Option<&str>) -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(pdf()).unwrap();
    editor.set_title("New");
    if let Some(d) = mod_date {
        let mut info = editor.get_info().unwrap();
        info.mod_date = Some(d.to_string());
        editor.set_info(info).unwrap();
    }
    PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap()
}

/// The value of the XMP attribute or element `name` in the saved packet.
fn xmp_value(doc: &PdfDocument, name: &str) -> String {
    let catalog = doc.catalog().unwrap();
    let r = catalog
        .as_dict()
        .unwrap()
        .get("Metadata")
        .unwrap()
        .as_reference()
        .unwrap();
    let xml = String::from_utf8(doc.load_object(r).unwrap().decode_stream_data().unwrap()).unwrap();
    for open in [format!("{name}=\""), format!("<{name}>")] {
        if let Some(i) = xml.find(&open) {
            let rest = &xml[i + open.len()..];
            let end = rest.find(['"', '<']).unwrap();
            return rest[..end].to_string();
        }
    }
    panic!("no {name} in {xml}");
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// `YYYY-MM-DDTHH:MM:SSZ`.
fn is_iso_utc(s: &str) -> bool {
    let b = s.as_bytes();
    s.len() == 20
        && [4, 7].iter().all(|&i| b[i] == b'-')
        && b[10] == b'T'
        && [13, 16].iter().all(|&i| b[i] == b':')
        && b[19] == b'Z'
        && [
            &s[0..4],
            &s[5..7],
            &s[8..10],
            &s[11..13],
            &s[14..16],
            &s[17..19],
        ]
        .iter()
        .all(|p| is_digits(p))
}

#[test]
fn test_a_set_modification_date_with_an_offset_reaches_xmp_in_utc() {
    let doc = saved(Some("D:20240115103000+02'00'"));
    assert_eq!(xmp_value(&doc, "xmp:ModifyDate"), "2024-01-15T08:30:00Z");
    assert_eq!(xmp_value(&doc, "xmp:MetadataDate"), "2024-01-15T08:30:00Z");
}

#[test]
fn test_a_modification_date_before_1970_reaches_xmp_unchanged() {
    let doc = saved(Some("D:19650301120000Z"));
    assert_eq!(xmp_value(&doc, "xmp:ModifyDate"), "1965-03-01T12:00:00Z");
}

#[test]
fn test_a_save_stamps_the_modification_date_as_a_utc_pdf_date() {
    let before = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let doc = saved(None);
    let after = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    let stamp = doc.document_info().unwrap().mod_date.unwrap();
    assert!(
        stamp.len() == 17
            && stamp.starts_with("D:")
            && stamp.ends_with('Z')
            && is_digits(&stamp[2..16]),
        "{stamp}"
    );
    let xmp = xmp_value(&doc, "xmp:ModifyDate");
    assert!(is_iso_utc(&xmp), "{xmp}");
    // The XMP date is the stamp, written the XMP way.
    let s = &stamp[2..16];
    assert_eq!(
        xmp,
        format!(
            "{}-{}-{}T{}:{}:{}Z",
            &s[0..4],
            &s[4..6],
            &s[6..8],
            &s[8..10],
            &s[10..12],
            &s[12..14]
        )
    );
    let read = parse(&stamp);
    assert!(
        before - 1 <= read && read <= after + 1,
        "{stamp} not between {before} and {after}"
    );
}

/// Unix seconds of a `D:YYYYMMDDHHmmSSZ` date.
fn parse(stamp: &str) -> i64 {
    let n = |a: usize, b: usize| stamp[a..b].parse::<i64>().unwrap();
    let (y, m, d) = (n(2, 6), n(6, 8), n(8, 10));
    // Days from civil (proleptic Gregorian).
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    days * 86_400 + n(10, 12) * 3600 + n(12, 14) * 60 + n(14, 16)
}

#[test]
fn test_the_public_iso_timestamp_is_utc_to_the_second() {
    let t = pdf_oxide::writer::iso_timestamp();
    assert!(is_iso_utc(&t), "{t}");
}

#[test]
fn test_the_cryptographic_inventory_time_is_rfc3339_at_utc() {
    let json: serde_json::Value = serde_json::from_str(&pdf_oxide::crypto::cbom_json()).unwrap();
    let t = json["metadata"]["timestamp"].as_str().unwrap().to_string();
    // `YYYY-MM-DDTHH:MM:SS`, then an optional fraction of 3, 6 or 9 digits,
    // then `+00:00`.
    let (head, tail) = t.split_at(19);
    assert!(is_iso_utc(&format!("{head}Z")), "{t}");
    let fraction = tail.strip_suffix("+00:00").unwrap_or_else(|| panic!("{t}"));
    assert!(
        fraction.is_empty()
            || (fraction.starts_with('.')
                && [4, 7, 10].contains(&fraction.len())
                && is_digits(&fraction[1..])),
        "{t}"
    );
}

#[test]
fn test_a_page_template_draws_the_date_and_time_in_their_formats() {
    let c = pdf_oxide::writer::PlaceholderContext::new(1, 1);
    let d = c.date.as_bytes();
    assert!(
        c.date.len() == 10 && d[4] == b'-' && d[7] == b'-' && is_digits(&c.date[0..4]),
        "{}",
        c.date
    );
    assert!(
        c.time.len() == 5 && c.time.as_bytes()[2] == b':' && is_digits(&c.time[0..2]),
        "{}",
        c.time
    );
}

#[test]
fn test_no_lockfile_carries_the_unmaintained_date_crate() {
    let root = env!("CARGO_MANIFEST_DIR");
    for lock in ["Cargo.lock", "fuzz/Cargo.lock"] {
        let text = std::fs::read_to_string(format!("{root}/{lock}")).unwrap();
        assert!(!text.contains("name = \"chrono\""), "{lock} still locks chrono");
    }
}
