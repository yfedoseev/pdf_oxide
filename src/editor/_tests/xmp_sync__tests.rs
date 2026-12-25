use super::*;

fn update<'a>(title: Option<&'a str>, producer: Option<&'a str>) -> XmpUpdate<'a> {
    XmpUpdate {
        title,
        author: None,
        subject: None,
        keywords: None,
        creator: None,
        producer,
        date: "2026-10-08T00:00:00Z",
    }
}

const PACKET: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:ModifyDate="2020-01-01T00:00:00Z">
<dc:title><rdf:Alt><rdf:li xml:lang="x-default">Old</rdf:li></rdf:Alt></dc:title>
<xmp:MetadataDate>2020-01-01T00:00:00Z</xmp:MetadataDate>
<custom:keep xmlns:custom="urn:x">yes</custom:keep>
</rdf:Description></rdf:RDF></x:xmpmeta>"#;

#[test]
fn test_existing_properties_are_edited_in_place() {
    let out = sync_xmp(PACKET, &update(Some("A <b> & 'c'"), None));
    assert!(out.contains("A &lt;b&gt; &amp; &apos;c&apos;"), "{out}");
    assert!(!out.contains(">Old<"));
    // Attribute form and element form of the dates.
    assert!(out.contains(r#"xmp:ModifyDate="2026-10-08T00:00:00Z""#), "{out}");
    assert!(out.contains("<xmp:MetadataDate>2026-10-08T00:00:00Z</xmp:MetadataDate>"));
    assert!(out.contains("<custom:keep xmlns:custom=\"urn:x\">yes</custom:keep>"));
    assert!(!out.contains(
        "<rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:pdf"
    ));
}

#[test]
fn test_missing_properties_get_a_description_of_their_own() {
    let out = sync_xmp(PACKET, &update(None, Some("Maker $1 \\0")));
    let added = out.find("xmlns:pdf=").expect("a new description");
    assert!(added < out.find("</rdf:RDF>").unwrap());
    // The value is taken literally, not as a replacement pattern.
    assert!(out.contains("<pdf:Producer>Maker $1 \\0</pdf:Producer>"), "{out}");
}

#[test]
fn test_attribute_values_are_literal() {
    let out = sync_xmp(
        PACKET,
        &XmpUpdate {
            date: "$1 $0",
            ..update(None, None)
        },
    );
    assert!(out.contains(r#"xmp:ModifyDate="$1 $0""#), "{out}");
}

/// ISO 16684-1: a property is its namespace and local name, whatever
/// prefix the packet binds; an empty element is an element.
#[test]
fn test_properties_are_matched_by_namespace_and_in_empty_form() {
    let packet = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:d="http://purl.org/dc/elements/1.1/" xmlns:xmp="http://ns.adobe.com/xap/1.0/">
<d:title><rdf:Alt><rdf:li xml:lang="x-default">Old</rdf:li></rdf:Alt></d:title>
<xmp:ModifyDate/>
<xmp:MetadataDate />
</rdf:Description></rdf:RDF></x:xmpmeta>"#;
    let out = sync_xmp(packet, &update(Some("New title"), None));
    assert!(!out.contains("Old"), "{out}");
    assert_eq!(out.matches(":title>").count(), 2, "one title element: {out}");
    assert!(out.contains("<d:title><rdf:Alt>"), "edited under its own prefix: {out}");
    assert_eq!(out.matches("ModifyDate").count(), 2, "one ModifyDate element: {out}");
    assert!(out.contains("<xmp:ModifyDate>2026-10-08T00:00:00Z</xmp:ModifyDate>"));
    assert!(out.contains("<xmp:MetadataDate>2026-10-08T00:00:00Z</xmp:MetadataDate>"));
    assert!(!out.contains("xmlns:pdf="), "nothing was missing: {out}");
}

/// A `dc` prefix bound to another namespace is not Dublin Core.
#[test]
fn test_usual_prefix_bound_elsewhere_is_not_matched() {
    let packet = r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:dc="urn:other"><dc:title>Other</dc:title></rdf:Description></rdf:RDF>"#;
    let out = sync_xmp(packet, &update(Some("T"), None));
    assert!(out.contains("<dc:title>Other</dc:title>"), "{out}");
    assert!(out.contains(">T</rdf:li>"), "{out}");
}

/// Unreadable markup is reported to the caller, not only left alone.
#[test]
fn test_unreadable_packet_is_reported_as_unread() {
    assert!(try_sync_xmp("<rdf:RDF><dc:title", &update(Some("T"), None)).is_none());
    assert!(try_sync_xmp("<x/>", &update(Some("T"), None)).is_some());
}

#[test]
fn test_a_packet_without_rdf_is_left_alone() {
    let out = sync_xmp("<x/>", &update(Some("T"), None));
    assert_eq!(out, "<x/>");
}

/// Multi-byte characters next to every tag boundary the scanner reads
/// at: before and after each `<` and `>`, in attribute values and in
/// text. The properties are found and everything else is kept.
#[test]
fn test_multibyte_text_next_to_tag_boundaries_is_kept() {
    let packet = "é<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">é\
<rdf:Description rdf:about=\"é\" xmlns:d=\"http://purl.org/dc/elements/1.1/\" \
xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" note='ж>ж'>中\
<d:title>é<rdf:Alt>é<rdf:li xml:lang=\"x-default\">Old中</rdf:li>é</rdf:Alt>é</d:title>中\
<xmp:ModifyDate/>é<!--中<d:title>中-->é<![CDATA[中<x>]]>é\
</rdf:Description>é</rdf:RDF>é";
    let out = sync_xmp(packet, &update(Some("Новый"), None));
    assert!(!out.contains("Old"), "{out}");
    assert!(out.contains("<d:title><rdf:Alt><rdf:li xml:lang=\"x-default\">Новый"), "{out}");
    assert!(out.contains("<xmp:ModifyDate>2026-10-08T00:00:00Z</xmp:ModifyDate>é"));
    assert!(out.contains("note='ж>ж'>中"), "{out}");
    assert!(out.contains("<!--中<d:title>中-->"), "a comment is not markup: {out}");
    assert!(out.starts_with("é<rdf:RDF") && out.ends_with("</rdf:RDF>é"), "{out}");
}

/// Markup that cannot be read leaves the packet unchanged, and nothing
/// panics: unterminated tags, attribute values, comments and CDATA, a
/// property element with no end tag, and packets cut at every byte.
#[test]
fn test_unreadable_markup_leaves_the_packet_unchanged() {
    for packet in [
        "<rdf:RDF><rdf:Description xmlns:dc=\"http://purl.org/dc/elements/1.1/",
        "<rdf:RDF><dc:title>Old</rdf:RDF>",
        "<rdf:RDF><!-- no end </rdf:RDF>",
        "<rdf:RDF><![CDATA[ no end </rdf:RDF>",
        "<rdf:RDF><rdf:Description a b='1'></rdf:RDF>",
        "<rdf:RDF><rdf:Description a=1></rdf:RDF>",
        "<rdf:RDF><dc:title / ></rdf:RDF>",
        "<rdf:RDF><dc:title",
        "<",
        "<é",
        "</",
    ] {
        assert_eq!(sync_xmp(packet, &update(Some("T"), None)), packet);
    }
    let whole = r#"<rdf:RDF xmlns:rdf="r"><rdf:Description xmlns:d="http://purl.org/dc/elements/1.1/"><d:title>é中</d:title></rdf:Description></rdf:RDF>"#;
    for cut in 0..=whole.len() {
        if let Some(part) = whole.get(..cut) {
            let _ = sync_xmp(part, &update(Some("T"), Some("P")));
        }
    }
}

/// A prefix bound to Dublin Core with no element under it: the title is
/// added in a description of its own.
#[test]
fn test_prefix_declared_without_an_element_gets_the_property_added() {
    let packet = r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:d="http://purl.org/dc/elements/1.1/"/></rdf:RDF>"#;
    let out = sync_xmp(packet, &update(Some("T"), None));
    assert_eq!(out.matches(":title>").count(), 2, "{out}");
    assert!(out.contains("<dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">T"), "{out}");
}

/// A packet of 100 000 custom properties and 100 000 prefixes bound to
/// Dublin Core (several MB) is read in one pass; the title, which comes
/// last, is still found and edited once.
#[test]
fn test_large_packet_with_many_properties_and_prefixes_completes() {
    let mut packet = String::from(
        r#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="""#,
    );
    for i in 0..100_000 {
        packet.push_str(&format!(" xmlns:p{i}=\"http://purl.org/dc/elements/1.1/\""));
    }
    packet.push('>');
    for i in 0..100_000 {
        packet.push_str(&format!("<c:k{i} xmlns:c=\"urn:c\">v</c:k{i}>"));
    }
    packet.push_str("<p99999:title>Old</p99999:title></rdf:Description></rdf:RDF>");
    assert!(packet.len() > 4_000_000);
    let out = sync_xmp(&packet, &update(Some("New"), None));
    assert!(!out.contains(">Old<"));
    assert_eq!(out.matches(":title>").count(), 2);
}

/// XML 1.0 §2.2 has no form for most control characters, so one in a value
/// made the packet unreadable.
#[test]
fn test_a_control_character_in_a_value_leaves_the_packet_well_formed() {
    let out = sync_xmp(PACKET, &update(Some("A\u{1}B\tC"), Some("P\u{0}\u{FFFE}")));
    // The same packet as for the values with U+FFFD in their place.
    let values = update(Some("A\u{FFFD}B\tC"), Some("P\u{FFFD}\u{FFFD}"));
    assert_eq!(out, sync_xmp(PACKET, &values));
    let title = "<dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">\
                 A\u{FFFD}B\tC</rdf:li></rdf:Alt></dc:title>";
    assert_eq!(out.lines().filter(|line| *line == title).count(), 1, "{out}");
}
