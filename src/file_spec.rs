//! File specifications (ISO 32000-1:2008 §7.11).
//!
//! A file specification is either a string (§7.11.2) or a dictionary
//! (§7.11.3, Table 44). The string form is a sequence of components
//! separated by SOLIDUS, where a REVERSE SOLIDUS escapes the byte after it;
//! [`FileSpecString`](crate::file_spec::FileSpecString) parses it, resolves `..` and relative specifications,
//! and converts it to DOS, Mac OS and UNIX file names (§7.11.2.3).
//! [`FileSpecification`](crate::file_spec::FileSpecification) reads the dictionary form, honouring `/FS /URL`
//! (§7.11.5) and preferring `/UF` over `/F` and the obsolescent platform
//! entries.

use crate::object::Object;
use std::collections::HashMap;

/// A parsed file specification string (§7.11.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileSpecString {
    absolute: bool,
    components: Vec<Vec<u8>>,
}

impl FileSpecString {
    /// Parse the bytes of a file specification string.
    ///
    /// A leading SOLIDUS makes the specification absolute (§7.11.2.2); every
    /// other SOLIDUS separates components, and a REVERSE SOLIDUS makes the
    /// byte after it part of the component. That one rule covers a literal
    /// SOLIDUS in a component (§7.11.2.1) and a doubled REVERSE SOLIDUS
    /// inside a multiple-byte character (§7.11.2.4, whose example writes
    /// `<89 5C>` as `<89 5C 5C>`).
    pub fn parse(bytes: &[u8]) -> Self {
        let (absolute, body) = match bytes.split_first() {
            Some((b'/', rest)) => (true, rest),
            _ => (false, bytes),
        };
        let mut components = Vec::new();
        let mut current = Vec::new();
        let mut iter = body.iter();
        while let Some(&byte) = iter.next() {
            match byte {
                b'\\' => {
                    if let Some(&escaped) = iter.next() {
                        current.push(escaped);
                    }
                },
                b'/' => components.push(std::mem::take(&mut current)),
                _ => current.push(byte),
            }
        }
        components.push(current);
        Self {
            absolute,
            components,
        }
    }

    /// Whether the specification begins with a SOLIDUS (§7.11.2.2).
    pub fn is_absolute(&self) -> bool {
        self.absolute
    }

    /// The components, with their escapes removed.
    pub fn components(&self) -> &[Vec<u8>] {
        &self.components
    }

    /// The last component: the file name, which may be empty (§7.11.2.2).
    pub fn file_name(&self) -> &[u8] {
        self.components
            .last()
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// The absolute specification of a relative one found in the file
    /// `container`: the container's file name is replaced by this
    /// specification, then each `..` cancels the component before it
    /// (§7.11.2.2). An absolute specification is returned as it is, apart
    /// from the `..` cancelling.
    pub fn resolve_against(&self, container: &FileSpecString) -> FileSpecString {
        let mut components = Vec::new();
        let absolute = if self.absolute {
            true
        } else {
            let dir = container.components.len().saturating_sub(1);
            components.extend_from_slice(&container.components[..dir]);
            container.absolute
        };
        for component in &self.components {
            let cancels = component.as_slice() == b".."
                && components
                    .last()
                    .is_some_and(|prev: &Vec<u8>| prev.as_slice() != b"..");
            if cancels {
                components.pop();
            } else {
                components.push(component.clone());
            }
        }
        FileSpecString {
            absolute,
            components,
        }
    }

    /// The UNIX file name: components joined by SOLIDUS, keeping an initial
    /// SOLIDUS (§7.11.2.3).
    pub fn to_unix(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if self.absolute {
            out.push(b'/');
        }
        out.extend(self.components.join(&b'/'));
        out
    }

    /// The Mac OS file name: components joined by COLON (§7.11.2.3). An
    /// absolute specification starts with its volume name; a relative one
    /// starts with a COLON, as Mac OS writes a relative path.
    pub fn to_mac(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if !self.absolute {
            out.push(b':');
        }
        out.extend(self.components.join(&b':'));
        out
    }

    /// The DOS file name (§7.11.2.3): components joined by REVERSE SOLIDUS.
    /// An absolute specification starts with a drive followed by a COLON;
    /// an empty first component means a path without a drive. A first
    /// component that is not a drive letter is a network server, and the
    /// second its share: `/pclib/eng/x.pdf` is `pclib/eng:\x.pdf`.
    pub fn to_dos(&self) -> Vec<u8> {
        if !self.absolute {
            return self.components.join(&b'\\');
        }
        let mut out = Vec::new();
        let rest = match self.components.as_slice() {
            [first, rest @ ..] if first.is_empty() => rest,
            [drive, rest @ ..] if drive.len() == 1 && drive[0].is_ascii_alphabetic() => {
                out.extend_from_slice(drive);
                out.push(b':');
                rest
            },
            [server, share, rest @ ..] => {
                out.extend_from_slice(server);
                out.push(b'/');
                out.extend_from_slice(share);
                out.push(b':');
                rest
            },
            all => all,
        };
        out.push(b'\\');
        out.extend(rest.join(&b'\\'));
        out
    }
}

/// What a file specification names (§7.11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileSpecification {
    /// A file named by a file specification string. `name` is the text the
    /// specification gives (`/UF` decoded as a text string, else `/F`,
    /// else a platform entry), and `path` its parsed form.
    File {
        /// The specification as text
        name: String,
        /// The parsed specification string
        path: FileSpecString,
    },
    /// A URL: the file system is `/URL` (§7.11.5), so `/F` is not a file
    /// specification string and is not split into components.
    Url(String),
}

impl FileSpecification {
    /// Read a file specification string or dictionary. `resolve` turns an
    /// indirect entry into its object. `None` when it names nothing.
    pub fn from_object(
        object: &Object,
        resolve: impl Fn(&Object) -> Option<Object>,
    ) -> Option<Self> {
        match object {
            Object::String(bytes) => Some(Self::from_string(bytes)),
            Object::Dictionary(dict) => Self::from_dict(dict, resolve),
            _ => None,
        }
    }

    fn from_string(bytes: &[u8]) -> Self {
        FileSpecification::File {
            name: crate::text_string::decode_text_string(bytes),
            path: FileSpecString::parse(bytes),
        }
    }

    fn from_dict(
        dict: &HashMap<String, Object>,
        resolve: impl Fn(&Object) -> Option<Object>,
    ) -> Option<Self> {
        let bytes_of = |key: &str| -> Option<Vec<u8>> {
            match dict.get(key)? {
                value @ Object::Reference(_) => resolve(value)?.as_string().map(<[u8]>::to_vec),
                value => value.as_string().map(<[u8]>::to_vec),
            }
        };
        if dict.get("FS").and_then(Object::as_name) == Some("URL") {
            let url = bytes_of("F")?;
            return Some(FileSpecification::Url(String::from_utf8_lossy(&url).into_owned()));
        }
        // §7.11.3: /UF is a text string; /F and the platform entries are
        // byte strings, which the obsolescent /Unix, /Mac and /DOS stand in
        // for only when both are absent.
        if let Some(uf) = bytes_of("UF") {
            let name = crate::text_string::decode_text_string(&uf);
            let path = FileSpecString::parse(name.as_bytes());
            return Some(FileSpecification::File { name, path });
        }
        ["F", "Unix", "Mac", "DOS"]
            .into_iter()
            .find_map(bytes_of)
            .map(|bytes| Self::from_string(&bytes))
    }

    /// The specification as text: the file name text or the URL.
    pub fn name(&self) -> &str {
        match self {
            FileSpecification::File { name, .. } => name,
            FileSpecification::Url(url) => url,
        }
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(
            FileSpecString::parse(b"/r/pdfdocs/spec.pdf").to_dos(),
            b"r:\\pdfdocs\\spec.pdf"
        );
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
}
