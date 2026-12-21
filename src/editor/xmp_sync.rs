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
#[path = "_tests/xmp_sync__tests.rs"]
mod tests;
