//! RichMedia annotations (PDF 1.7 Adobe Extension Level 3, ISO 32000-2
//! §13.7): where one sits on the page, the configurations it offers, and the
//! files its `/RichMediaContent` `/Assets` name tree embeds.

/// One RichMedia annotation.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct RichMedia {
    /// The annotation's `/Rect`, `[llx lly urx ury]` in default user space.
    pub rect: [f32; 4],
    /// Each `/Configurations` entry's `/Subtype` (`3D`, `Flash`, `Sound`,
    /// `Video`), in order; a configuration without one is left out.
    pub configurations: Vec<String>,
    /// The files the content embeds, in name-tree order.
    pub assets: Vec<RichMediaAsset>,
}

/// One file a RichMedia annotation embeds.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct RichMediaAsset {
    /// The asset's name: its key in the `/Assets` name tree.
    pub name: String,
    /// The embedded file's bytes, decoded.
    #[serde(serialize_with = "crate::read_json::base64_bytes")]
    pub data: Vec<u8>,
}
