//! The text model every layer passes around — runs of text and their glyphs,
//! their styling, the marked-content scope a run belongs to, the artifact
//! kind, how a code was mapped to Unicode. It depends on no layer that reads
//! or lays out a page; the layers that do re-export it at their old paths.

mod artifact;
mod mcid;
pub(crate) mod page_labels;
pub mod provenance;
pub(crate) mod text;
pub(crate) mod xmp;

pub use artifact::{ArtifactType, PaginationSubtype};
pub use mcid::McidScope;
pub use page_labels::{PageLabelRange, PageLabelStyle};
pub use provenance::MappingProvenance;
pub use text::{Color, DrawnPart, FontCaps, FontWeight, TextChar, TextSpan};
pub use xmp::XmpMetadata;
