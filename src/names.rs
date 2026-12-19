//! The document's name dictionary (ISO 32000-1 §7.7.4, Table 31): the name
//! trees that map names to destinations, appearance streams, scripts, page
//! and template objects, web-capture content and more.

/// One of the name dictionary's trees (Table 31).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NameTree {
    /// `/Dests`: named destinations.
    Dests,
    /// `/AP`: named appearance streams.
    AP,
    /// `/JavaScript`: document-level JavaScript actions.
    JavaScript,
    /// `/Pages`: named visible pages.
    Pages,
    /// `/Templates`: named invisible template pages.
    Templates,
    /// `/IDS`: web-capture content sets by digital identifier.
    Ids,
    /// `/URLS`: web-capture content sets by URL.
    Urls,
    /// `/EmbeddedFiles`: embedded file streams.
    EmbeddedFiles,
    /// `/AlternatePresentations`: alternate presentations (slide shows).
    AlternatePresentations,
    /// `/Renditions`: named rendition objects.
    Renditions,
}

impl NameTree {
    /// The tree's key in the name dictionary.
    pub fn key(self) -> &'static str {
        match self {
            Self::Dests => "Dests",
            Self::AP => "AP",
            Self::JavaScript => "JavaScript",
            Self::Pages => "Pages",
            Self::Templates => "Templates",
            Self::Ids => "IDS",
            Self::Urls => "URLS",
            Self::EmbeddedFiles => "EmbeddedFiles",
            Self::AlternatePresentations => "AlternatePresentations",
            Self::Renditions => "Renditions",
        }
    }
}
