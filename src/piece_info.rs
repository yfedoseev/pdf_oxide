//! Page-piece dictionaries (§14.5): private data an application keeps on the
//! document, a page or a form, with the time it last changed.

use crate::date::PdfDate;
use crate::object::Object;

/// The object whose /PieceInfo is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PieceOwner {
    /// The document: the catalog's /PieceInfo.
    Document,
    /// A page, by 0-based index.
    Page(usize),
}

/// One application's data dictionary in a page-piece dictionary (Table 317).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct PieceData {
    /// The application, the key the data is stored under.
    pub application: String,
    /// `/LastModified`: when the application's data last changed.
    pub last_modified: Option<PdfDate>,
    /// `/Private`: the application's own data, as written.
    #[serde(serialize_with = "crate::read_json::object_opt")]
    pub private: Option<Object>,
}
