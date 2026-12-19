//! Bring a document's XMP packet in line with an edited document information
//! dictionary (ISO 32000-1 §14.3.2), editing the packet in place so every
//! property the edit does not touch — a PDF/A identification, a custom
//! schema — is kept.
//!
//! The packet is read by one scan of its tags, linear in its length, and the
//! edits are applied in one rebuild. A packet whose markup cannot be read (an
//! unterminated tag, comment or attribute value; a property element with no
//! end tag) is returned unchanged: the scanner works on bytes and never
//! panics on what it is given. [`try_sync_xmp`] says so, so the caller can
//! report it.
//!
//! Two simplifications: namespace bindings are read for the whole packet
//! (a prefix bound to a namespace anywhere counts everywhere, rather than
//! only within the element that binds it), and a property written in a
//! default namespace with no prefix (`<title xmlns="…dc…">`) is not matched;
//! such a property is added again in a description of its own.

use std::collections::HashSet;

/// The `/Info` values a save carries into the XMP packet, each `None` when
/// the document has none, and the time of the save (ISO 8601).
pub(crate) struct XmpUpdate<'a> {
    pub title: Option<&'a str>,
    pub author: Option<&'a str>,
    pub subject: Option<&'a str>,
    pub keywords: Option<&'a str>,
    pub creator: Option<&'a str>,
    pub producer: Option<&'a str>,
    pub date: &'a str,
}

/// XML-escape a property value.
fn escape(v: &str) -> String {
    v.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

const DC: &str = "http://purl.org/dc/elements/1.1/";
const PDF: &str = "http://ns.adobe.com/pdf/1.3/";
const XMP: &str = "http://ns.adobe.com/xap/1.0/";

/// A start tag or empty-element tag of the packet.
struct Tag<'a> {
    /// Byte offset of its `<`.
    start: usize,
    /// Byte offset one past its `>`.
    end: usize,
    /// Its qualified name.
    name: &'a str,
    /// Whether it is an empty-element tag (`<name …/>`).
    empty: bool,
    /// Its attributes: qualified name and the byte range of the value,
    /// quotes included.
    attrs: Vec<(&'a str, usize, usize)>,
}

fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// The first position at or after `from` where `pat` occurs in `hay`.
fn find_from(hay: &[u8], from: usize, pat: &[u8]) -> Option<usize> {
    if pat.is_empty() || from > hay.len() {
        return None;
    }
    hay.get(from..)?
        .windows(pat.len())
        .position(|w| w == pat)
        .map(|p| from + p)
}

/// Every start and empty-element tag of `xml`, in order, in one pass.
/// Comments and CDATA sections are skipped whole; end tags, processing
/// instructions and declarations are passed over. `None` when the markup
/// cannot be read.
fn scan_tags(xml: &str) -> Option<Vec<Tag<'_>>> {
    let b = xml.as_bytes();
    let n = b.len();
    let mut tags = Vec::new();
    let mut i = 0;
    while let Some(lt) = find_from(b, i, b"<") {
        let rest = b.get(lt + 1..)?;
        if rest.starts_with(b"!--") {
            i = find_from(b, lt + 4, b"-->")? + 3;
            continue;
        }
        if rest.starts_with(b"![CDATA[") {
            i = find_from(b, lt + 9, b"]]>")? + 3;
            continue;
        }
        if matches!(rest.first().copied(), Some(b'/' | b'?' | b'!') | None) {
            i = lt + 1;
            continue;
        }
        let mut k = lt + 1;
        while k < n && !is_space(b[k]) && !matches!(b[k], b'>' | b'/' | b'<') {
            k += 1;
        }
        let name = xml.get(lt + 1..k)?;
        if name.is_empty() {
            return None;
        }
        let mut attrs = Vec::new();
        let (end, empty) = loop {
            while k < n && is_space(b[k]) {
                k += 1;
            }
            match *b.get(k)? {
                b'>' => break (k + 1, false),
                b'/' if b.get(k + 1) == Some(&b'>') => break (k + 2, true),
                b'/' | b'<' => return None,
                _ => {},
            }
            let a = k;
            while k < n && !is_space(b[k]) && !matches!(b[k], b'=' | b'>' | b'/' | b'<') {
                k += 1;
            }
            let attr = xml.get(a..k)?;
            while k < n && is_space(b[k]) {
                k += 1;
            }
            if attr.is_empty() || b.get(k) != Some(&b'=') {
                return None;
            }
            k += 1;
            while k < n && is_space(b[k]) {
                k += 1;
            }
            let quote = *b.get(k)?;
            if quote != b'"' && quote != b'\'' {
                return None;
            }
            let close = find_from(b, k + 1, &[quote])?;
            attrs.push((attr, k, close + 1));
            k = close + 1;
        };
        tags.push(Tag {
            start: lt,
            end,
            name,
            empty,
            attrs,
        });
        i = end;
    }
    Some(tags)
}

/// The namespace bindings of the packet (`xmlns:p="uri"`), every scope
/// together: which prefixes are bound to which URIs, and which prefixes are
/// bound at all.
struct Bindings<'a> {
    pairs: HashSet<(&'a str, &'a str)>,
    bound: HashSet<&'a str>,
}

impl<'a> Bindings<'a> {
    fn of(xml: &'a str, tags: &[Tag<'a>]) -> Self {
        let mut pairs = HashSet::new();
        let mut bound = HashSet::new();
        for tag in tags {
            for &(attr, vs, ve) in &tag.attrs {
                let Some(prefix) = attr.strip_prefix("xmlns:") else {
                    continue;
                };
                let Some(uri) = xml.get(vs + 1..ve.saturating_sub(1)) else {
                    continue;
                };
                pairs.insert((prefix, uri));
                bound.insert(prefix);
            }
        }
        Self { pairs, bound }
    }

    /// Whether the qualified name `qname` is `local` in namespace `uri`.
    /// ISO 16684-1 identifies a property by its namespace URI and local
    /// name; the prefix is the packet's own choice. `usual` (`dc`, `xmp`)
    /// counts as bound to `uri` when the packet binds it to nothing.
    fn names(&self, qname: &str, uri: &str, usual: &str, local: &str) -> bool {
        let Some((prefix, name)) = qname.split_once(':') else {
            return false;
        };
        name == local
            && (self.pairs.contains(&(prefix, uri))
                || (prefix == usual && !self.bound.contains(prefix)))
    }
}

/// One property `sync_xmp` sets.
struct Property {
    uri: &'static str,
    usual: &'static str,
    local: &'static str,
    /// The escaped value.
    value: String,
    /// The rdf container of a language alternative or list; `None` for a
    /// simple text property, which may also be written as an attribute.
    container: Option<(&'static str, bool)>,
}

impl Property {
    /// The property as an element under `prefix`.
    fn element(&self, prefix: &str) -> String {
        let (local, value) = (self.local, &self.value);
        match self.container {
            Some((container, true)) => format!(
                "<{prefix}:{local}><{container}><rdf:li xml:lang=\"x-default\">{value}</rdf:li>\
                 </{container}></{prefix}:{local}>"
            ),
            Some((container, false)) => format!(
                "<{prefix}:{local}><{container}><rdf:li>{value}</rdf:li></{container}>\
                 </{prefix}:{local}>"
            ),
            None => format!("<{prefix}:{local}>{value}</{prefix}:{local}>"),
        }
    }
}

/// The byte offset one past the end tag `</name>` of the element whose
/// start tag ends at `from`. Each search starts past the last, so the whole
/// is one pass over the rest of the packet.
fn end_of_element(xml: &str, from: usize, name: &str) -> Option<usize> {
    let b = xml.as_bytes();
    let pat = format!("</{name}");
    let mut at = from;
    loop {
        let pos = find_from(b, at, pat.as_bytes())?;
        let mut k = pos + pat.len();
        while k < b.len() && is_space(b[k]) {
            k += 1;
        }
        if b.get(k) == Some(&b'>') {
            return Some(k + 1);
        }
        at = pos + 1;
    }
}

/// The packet as `try_sync_xmp` edits it, or unchanged when its markup
/// cannot be read.
#[cfg(test)]
pub(crate) fn sync_xmp(xml: &str, update: &XmpUpdate) -> String {
    try_sync_xmp(xml, update).unwrap_or_else(|| xml.to_string())
}

/// `xml` with each property of `update` set: an existing property is edited
/// where it is (as an element, an empty element or an attribute), under
/// whatever prefix the packet binds its namespace to; a missing one is added
/// in a description of its own before `</rdf:RDF>`. `None` when the packet's
/// markup cannot be read; it is then left as it was, for the caller to
/// report. When it has no `</rdf:RDF>` to add to and a property is missing,
/// only the properties that could be placed are set.
pub(crate) fn try_sync_xmp(xml: &str, update: &XmpUpdate) -> Option<String> {
    let property = |uri, usual, local, value: Option<&str>, container| {
        value.map(|v| Property {
            uri,
            usual,
            local,
            value: escape(v),
            container,
        })
    };
    // Language alternatives (dc:title, dc:description) and the ordered
    // dc:creator list are always elements; the rest are simple text.
    let properties: Vec<Property> = [
        property(DC, "dc", "title", update.title, Some(("rdf:Alt", true))),
        property(DC, "dc", "description", update.subject, Some(("rdf:Alt", true))),
        property(DC, "dc", "creator", update.author, Some(("rdf:Seq", false))),
        property(PDF, "pdf", "Keywords", update.keywords, None),
        property(PDF, "pdf", "Producer", update.producer, None),
        property(XMP, "xmp", "CreatorTool", update.creator, None),
        property(XMP, "xmp", "ModifyDate", Some(update.date), None),
        property(XMP, "xmp", "MetadataDate", Some(update.date), None),
    ]
    .into_iter()
    .flatten()
    .collect();

    let tags = scan_tags(xml)?;
    let bindings = Bindings::of(xml, &tags);

    // The first element of each property, then, for a simple property with
    // none, the first attribute: (start, end, replacement) byte ranges.
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut placed = vec![false; properties.len()];
    for tag in &tags {
        for (i, p) in properties.iter().enumerate() {
            if placed[i] || !bindings.names(tag.name, p.uri, p.usual, p.local) {
                continue;
            }
            let end = if tag.empty {
                tag.end
            } else {
                end_of_element(xml, tag.end, tag.name)?
            };
            let prefix = tag
                .name
                .split_once(':')
                .map_or(p.usual, |(prefix, _)| prefix);
            edits.push((tag.start, end, p.element(prefix)));
            placed[i] = true;
        }
    }
    for tag in &tags {
        for &(attr, vs, ve) in &tag.attrs {
            for (i, p) in properties.iter().enumerate() {
                if placed[i] || p.container.is_some() {
                    continue;
                }
                if bindings.names(attr, p.uri, p.usual, p.local) {
                    edits.push((vs, ve, format!("\"{}\"", p.value)));
                    placed[i] = true;
                }
            }
        }
    }

    // One rebuild; an edit inside another one's range (a property nested in
    // a property being replaced) goes with it.
    edits.sort_by_key(|e| e.0);
    let mut out = String::with_capacity(xml.len() + 256);
    let mut last = 0;
    for (start, end, replacement) in edits {
        if start < last {
            continue;
        }
        out.push_str(xml.get(last..start)?);
        out.push_str(&replacement);
        last = end;
    }
    out.push_str(xml.get(last..)?);

    let missing: Vec<String> = properties
        .iter()
        .zip(&placed)
        .filter(|(_, placed)| !**placed)
        .map(|(p, _)| p.element(p.usual))
        .collect();
    if !missing.is_empty() {
        if let Some(at) = out.rfind("</rdf:RDF>") {
            let block = format!(
                "<rdf:Description rdf:about=\"\" \
                 xmlns:dc=\"{DC}\" \
                 xmlns:pdf=\"{PDF}\" \
                 xmlns:xmp=\"{XMP}\">\n{}\n</rdf:Description>\n",
                missing.join("\n")
            );
            out.insert_str(at, &block);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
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
        assert!(!out.contains("<rdf:Description rdf:about=\"\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:pdf"));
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
}
