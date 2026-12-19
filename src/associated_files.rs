//! Associated files (PDF 2.0 §14.13; PDF/A-3, ZUGFeRD, Factur-X): the files an
//! object's /AF array lists, each with the relationship it bears to that
//! object.

/// The object whose /AF array is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AfOwner {
    /// The document: the catalog's /AF.
    Document,
    /// A page, by 0-based index.
    Page(usize),
    /// Any other object that carries an /AF array, by reference: a form
    /// XObject, an image, an annotation, a structure element or a
    /// marked-content property list.
    Object(crate::object::ObjectRef),
}

/// One associated file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct AssociatedFile {
    /// The file name (/UF, else /F), made safe to join to a directory.
    pub name: String,
    /// `/AFRelationship`: Source, Data, Alternative, Supplement,
    /// EncryptedPayload, FormData, Schema, or Unspecified (the default), kept
    /// as written for any other name.
    pub relationship: String,
    /// The embedded file stream's /Subtype, a MIME type (`text/xml`).
    pub mime_type: Option<String>,
    /// `/Desc`: the file's description.
    pub description: Option<String>,
    /// The file's bytes, decoded.
    #[serde(serialize_with = "crate::read_json::base64_bytes")]
    pub data: Vec<u8>,
}
