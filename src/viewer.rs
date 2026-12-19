//! How a document asks to be displayed and what it requires of a viewer: the
//! catalog's /PageMode, /PageLayout and /ViewerPreferences (§7.7.2 Table 28,
//! §12.2 Table 150), its /URI base (§12.6.4.7), /NeedsRendering, and its
//! /Requirements (§12.10, Table 264).
//!
//! Read-only: these steer a viewer and do not change what a page shows.

use crate::object::Object;
use std::collections::HashMap;

/// How the document is shown when opened (Table 28 `/PageMode`).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
#[non_exhaustive]
pub enum PageMode {
    /// `UseNone` (the default): neither outline nor thumbnails visible.
    #[default]
    UseNone,
    /// `UseOutlines`: the outline is visible.
    UseOutlines,
    /// `UseThumbs`: thumbnail images are visible.
    UseThumbs,
    /// `FullScreen`: full-screen mode, no menu bar, window controls or other
    /// windows.
    FullScreen,
    /// `UseOC` (PDF 1.5): the optional content group panel is visible.
    UseOC,
    /// `UseAttachments` (PDF 1.6): the attachments panel is visible.
    UseAttachments,
    /// A name the standard does not define, kept as written.
    Other(String),
}

impl PageMode {
    fn from_name(name: &str) -> Self {
        match name {
            "UseNone" => Self::UseNone,
            "UseOutlines" => Self::UseOutlines,
            "UseThumbs" => Self::UseThumbs,
            "FullScreen" => Self::FullScreen,
            "UseOC" => Self::UseOC,
            "UseAttachments" => Self::UseAttachments,
            other => Self::Other(other.to_string()),
        }
    }
}

/// The page layout used when the document is opened (Table 28 `/PageLayout`).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
#[non_exhaustive]
pub enum PageLayout {
    /// `SinglePage` (the default): one page at a time.
    #[default]
    SinglePage,
    /// `OneColumn`: pages in one column.
    OneColumn,
    /// `TwoColumnLeft`: two columns, odd pages on the left.
    TwoColumnLeft,
    /// `TwoColumnRight`: two columns, odd pages on the right.
    TwoColumnRight,
    /// `TwoPageLeft` (PDF 1.5): two pages at a time, odd pages on the left.
    TwoPageLeft,
    /// `TwoPageRight` (PDF 1.5): two pages at a time, odd pages on the right.
    TwoPageRight,
    /// A name the standard does not define, kept as written.
    Other(String),
}

impl PageLayout {
    fn from_name(name: &str) -> Self {
        match name {
            "SinglePage" => Self::SinglePage,
            "OneColumn" => Self::OneColumn,
            "TwoColumnLeft" => Self::TwoColumnLeft,
            "TwoColumnRight" => Self::TwoColumnRight,
            "TwoPageLeft" => Self::TwoPageLeft,
            "TwoPageRight" => Self::TwoPageRight,
            other => Self::Other(other.to_string()),
        }
    }
}

/// The viewer preferences dictionary (Table 150), with its defaults applied.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct ViewerPreferences {
    /// `HideToolbar`.
    pub hide_toolbar: bool,
    /// `HideMenubar`.
    pub hide_menubar: bool,
    /// `HideWindowUI`.
    pub hide_window_ui: bool,
    /// `FitWindow`: resize the window to the first page.
    pub fit_window: bool,
    /// `CenterWindow`.
    pub center_window: bool,
    /// `DisplayDocTitle` (PDF 1.4): show the document title, not the file name.
    pub display_doc_title: bool,
    /// `NonFullScreenPageMode`: the page mode on leaving full-screen mode.
    pub non_full_screen_page_mode: PageMode,
    /// `Direction` (PDF 1.3): true for right-to-left (`R2L`), false for
    /// left-to-right (`L2R`, the default).
    pub right_to_left: bool,
    /// `ViewArea`, `ViewClip`, `PrintArea`, `PrintClip` (PDF 1.4): page
    /// boundary names, each `None` when absent (CropBox).
    pub view_area: Option<String>,
    /// `ViewClip`.
    pub view_clip: Option<String>,
    /// `PrintArea`.
    pub print_area: Option<String>,
    /// `PrintClip`.
    pub print_clip: Option<String>,
    /// `PrintScaling` (PDF 1.6): `None` or `AppDefault`.
    pub print_scaling: Option<String>,
    /// `Duplex` (PDF 1.7): `Simplex`, `DuplexFlipShortEdge` or
    /// `DuplexFlipLongEdge`.
    pub duplex: Option<String>,
    /// `PickTrayByPDFSize` (PDF 1.7).
    pub pick_tray_by_pdf_size: Option<bool>,
    /// `PrintPageRange` (PDF 1.7): 1-based inclusive page ranges.
    pub print_page_range: Vec<(i64, i64)>,
    /// `NumCopies` (PDF 1.7).
    pub num_copies: Option<i64>,
}

/// One document requirement (§12.10, Table 264).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct Requirement {
    /// `/S`: the feature required, e.g. `EnableJavaScripts`.
    pub kind: String,
}

/// The catalog's viewer-level settings.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct ViewerSettings {
    /// `/PageMode`.
    pub page_mode: PageMode,
    /// `/PageLayout`.
    pub page_layout: PageLayout,
    /// `/ViewerPreferences`, defaults applied when absent.
    pub preferences: ViewerPreferences,
    /// `/URI /Base` (§12.6.4.7): the base for relative URIs.
    pub uri_base: Option<String>,
    /// `/NeedsRendering` (PDF 1.7): the document must be regenerated (XFA).
    pub needs_rendering: bool,
    /// `/Requirements` (§12.10).
    pub requirements: Vec<Requirement>,
    /// `/Perms` (§12.8.4, Table 258): the signatures that grant permissions.
    pub permissions: DocumentPermissions,
    /// `/Legal` (§12.8.5, Table 259): the content a certification signature
    /// attests to.
    pub legal: Option<LegalAttestation>,
    /// `/Collection` (§12.3.5, Table 155): the document is a portable
    /// collection of its embedded files.
    pub collection: Option<Collection>,
}

/// The catalog's permissions dictionary (§12.8.4, Table 258).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct DocumentPermissions {
    /// `/DocMDP`: the certification signature's dictionary.
    pub doc_mdp: Option<crate::object::ObjectRef>,
    /// `/UR3`: the usage rights signature's dictionary.
    pub ur3: Option<crate::object::ObjectRef>,
}

/// A legal attestation dictionary (§12.8.5, Table 259).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct LegalAttestation {
    /// Each counted entry (`JavaScriptActions`, `NonEmbeddedFonts`,
    /// `DevDepGS_OP`, ...) with its count, by entry name.
    pub counts: Vec<(String, i64)>,
    /// `/Attestation`: the author's explanation of the content.
    pub attestation: Option<String>,
}

/// A portable collection (§12.3.5, Tables 155-158).
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct Collection {
    /// The schema's fields (`/Schema`), in their `/O` order, then by key.
    pub schema: Vec<CollectionField>,
    /// `/D`: the `/EmbeddedFiles` name of the document shown first.
    pub initial_document: Option<String>,
    /// `/View`: `D` (details, the default), `T` (tiles) or `H` (hidden).
    pub view: String,
    /// `/Sort`: the fields sorted on, each with whether it is ascending.
    pub sort: Vec<(String, bool)>,
}

/// A file's values for a portable collection's schema fields: its file
/// specification's `/CI` collection item dictionary (§7.11.6, Table 48).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct CollectionItem {
    /// The file's name in the `/EmbeddedFiles` tree.
    pub name: String,
    /// Each schema key the file gives a value for, sorted by key.
    pub values: Vec<(String, CollectionItemValue)>,
}

/// One value of a collection item (Tables 48 and 49).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct CollectionItemValue {
    /// The value.
    pub value: CollectionValue,
    /// `/P` of a collection subitem: text shown before the value, not
    /// sorted on.
    pub prefix: Option<String>,
}

/// A collection item value, typed by its schema field's `/Subtype`
/// (`S` text, `D` date, `N` number), or by the value itself when the schema
/// has no such field.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum CollectionValue {
    /// A text string.
    Text(String),
    /// A date, as the PDF date string it is given in (§7.9.4).
    Date(String),
    /// A number.
    Number(f64),
}

impl CollectionValue {
    /// The value `o` (resolved), typed by the schema subtype `subtype`.
    pub(crate) fn from_object(o: &Object, subtype: Option<&str>) -> Option<Self> {
        let number = match o {
            Object::Integer(i) => Some(*i as f64),
            Object::Real(r) => Some(*r),
            _ => None,
        };
        let text = o.as_string().map(crate::text_string::decode_text_string);
        match (subtype, number, text) {
            (Some("N"), Some(n), _) | (None, Some(n), _) => Some(Self::Number(n)),
            (Some("D"), _, Some(t)) => Some(Self::Date(t)),
            (_, _, Some(t)) => Some(Self::Text(t)),
            (_, Some(n), None) => Some(Self::Number(n)),
            _ => None,
        }
    }
}

/// One field of a collection schema (Table 157).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct CollectionField {
    /// The schema key, which file specifications' `/CI` entries use.
    pub key: String,
    /// `/Subtype`: `S`, `D`, `N` (text, date, number) or a file-related
    /// field (`F`, `Desc`, `ModDate`, `CreationDate`, `Size`).
    pub subtype: String,
    /// `/N`: the name shown to the user.
    pub name: String,
    /// `/O`: the relative order.
    pub order: Option<i64>,
    /// `/V`: initially visible (default true).
    pub visible: bool,
    /// `/E`: editable (default false).
    pub editable: bool,
}

impl ViewerSettings {
    /// Read the settings from a catalog dictionary; `resolve` loads an
    /// indirect value.
    pub(crate) fn from_catalog(
        catalog: &HashMap<String, Object>,
        resolve: impl Fn(&Object) -> Object,
    ) -> Self {
        let get = |d: &HashMap<String, Object>, k: &str| d.get(k).map(&resolve);
        let name = |o: Option<Object>| o.and_then(|o| o.as_name().map(str::to_string));
        let text = |o: Option<Object>| {
            o.and_then(|o| o.as_string().map(crate::text_string::decode_text_string))
        };
        let flag =
            |d: &HashMap<String, Object>, k: &str| matches!(get(d, k), Some(Object::Boolean(true)));

        let preferences = match get(catalog, "ViewerPreferences") {
            Some(Object::Dictionary(vp)) => ViewerPreferences {
                hide_toolbar: flag(&vp, "HideToolbar"),
                hide_menubar: flag(&vp, "HideMenubar"),
                hide_window_ui: flag(&vp, "HideWindowUI"),
                fit_window: flag(&vp, "FitWindow"),
                center_window: flag(&vp, "CenterWindow"),
                display_doc_title: flag(&vp, "DisplayDocTitle"),
                non_full_screen_page_mode: name(get(&vp, "NonFullScreenPageMode"))
                    .map(|n| PageMode::from_name(&n))
                    .unwrap_or_default(),
                right_to_left: name(get(&vp, "Direction")).as_deref() == Some("R2L"),
                view_area: name(get(&vp, "ViewArea")),
                view_clip: name(get(&vp, "ViewClip")),
                print_area: name(get(&vp, "PrintArea")),
                print_clip: name(get(&vp, "PrintClip")),
                print_scaling: name(get(&vp, "PrintScaling")),
                duplex: name(get(&vp, "Duplex")),
                pick_tray_by_pdf_size: match get(&vp, "PickTrayByPDFSize") {
                    Some(Object::Boolean(b)) => Some(b),
                    _ => None,
                },
                print_page_range: match get(&vp, "PrintPageRange") {
                    Some(Object::Array(a)) => a
                        .chunks(2)
                        .filter_map(|p| match p {
                            [Object::Integer(a), Object::Integer(b)] => Some((*a, *b)),
                            _ => None,
                        })
                        .collect(),
                    _ => Vec::new(),
                },
                num_copies: get(&vp, "NumCopies").and_then(|o| o.as_integer()),
            },
            _ => ViewerPreferences::default(),
        };

        let uri_base = match get(catalog, "URI") {
            Some(Object::Dictionary(uri)) => text(get(&uri, "Base")),
            _ => None,
        };

        let requirements = match get(catalog, "Requirements") {
            Some(Object::Array(reqs)) => reqs
                .iter()
                .filter_map(|r| match resolve(r) {
                    Object::Dictionary(d) => name(get(&d, "S")).map(|kind| Requirement { kind }),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };

        let permissions = match get(catalog, "Perms") {
            Some(Object::Dictionary(perms)) => DocumentPermissions {
                doc_mdp: perms.get("DocMDP").and_then(Object::as_reference),
                ur3: perms.get("UR3").and_then(Object::as_reference),
            },
            _ => DocumentPermissions::default(),
        };

        let legal = match get(catalog, "Legal") {
            Some(Object::Dictionary(legal)) => {
                let mut counts: Vec<(String, i64)> = legal
                    .keys()
                    .filter_map(|k| Some((k.clone(), get(&legal, k)?.as_integer()?)))
                    .collect();
                counts.sort();
                Some(LegalAttestation {
                    counts,
                    attestation: text(get(&legal, "Attestation")),
                })
            },
            _ => None,
        };

        let collection = match get(catalog, "Collection") {
            Some(Object::Dictionary(c)) => {
                let mut schema: Vec<CollectionField> = match get(&c, "Schema") {
                    Some(Object::Dictionary(schema)) => schema
                        .keys()
                        .filter_map(|key| match get(&schema, key) {
                            Some(Object::Dictionary(f)) => Some(CollectionField {
                                key: key.clone(),
                                subtype: name(get(&f, "Subtype"))?,
                                name: text(get(&f, "N")).unwrap_or_default(),
                                order: get(&f, "O").and_then(|o| o.as_integer()),
                                visible: !matches!(get(&f, "V"), Some(Object::Boolean(false))),
                                editable: flag(&f, "E"),
                            }),
                            _ => None,
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                schema.sort_by(|a, b| {
                    (a.order.unwrap_or(i64::MAX), &a.key)
                        .cmp(&(b.order.unwrap_or(i64::MAX), &b.key))
                });
                // Table 158: /S and /A are each a single value or an array;
                // a missing /A entry is ascending.
                let sort = match get(&c, "Sort") {
                    Some(Object::Dictionary(sort)) => {
                        let fields: Vec<String> = match get(&sort, "S") {
                            Some(Object::Name(n)) => vec![n],
                            Some(Object::Array(a)) => a
                                .iter()
                                .filter_map(|n| n.as_name().map(str::to_string))
                                .collect(),
                            _ => Vec::new(),
                        };
                        let ascending: Vec<bool> = match get(&sort, "A") {
                            Some(Object::Boolean(b)) => vec![b],
                            Some(Object::Array(a)) => a
                                .iter()
                                .map(|b| !matches!(b, Object::Boolean(false)))
                                .collect(),
                            _ => Vec::new(),
                        };
                        fields
                            .into_iter()
                            .enumerate()
                            .map(|(i, f)| (f, ascending.get(i).copied().unwrap_or(true)))
                            .collect()
                    },
                    _ => Vec::new(),
                };
                Some(Collection {
                    schema,
                    initial_document: text(get(&c, "D")),
                    view: name(get(&c, "View")).unwrap_or_else(|| "D".to_string()),
                    sort,
                })
            },
            _ => None,
        };

        Self {
            page_mode: name(get(catalog, "PageMode"))
                .map(|n| PageMode::from_name(&n))
                .unwrap_or_default(),
            page_layout: name(get(catalog, "PageLayout"))
                .map(|n| PageLayout::from_name(&n))
                .unwrap_or_default(),
            preferences,
            uri_base,
            needs_rendering: flag(catalog, "NeedsRendering"),
            requirements,
            permissions,
            legal,
            collection,
        }
    }
}

/// One developer extension the document declares (§7.12, Table 49).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct Extension {
    /// The developer prefix the extension is registered under (`ADBE`).
    pub prefix: String,
    /// `/BaseVersion`: the PDF version the extension is to.
    pub base_version: Option<String>,
    /// `/ExtensionLevel`.
    pub extension_level: Option<i64>,
    /// `/URL` (ISO 32000-2): where the extension is documented.
    pub url: Option<String>,
    /// `/ExtensionRevision` (ISO 32000-2).
    pub extension_revision: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collection_value_typing() {
        let st = |v: &str| Object::String(v.as_bytes().to_vec());
        assert_eq!(
            CollectionValue::from_object(&st("x"), Some("S")),
            Some(CollectionValue::Text("x".into()))
        );
        assert_eq!(
            CollectionValue::from_object(&st("D:2026"), Some("D")),
            Some(CollectionValue::Date("D:2026".into()))
        );
        assert_eq!(
            CollectionValue::from_object(&Object::Integer(3), Some("N")),
            Some(CollectionValue::Number(3.0))
        );
        // With no schema field the value types itself.
        assert_eq!(
            CollectionValue::from_object(&Object::Real(1.5), None),
            Some(CollectionValue::Number(1.5))
        );
        assert_eq!(CollectionValue::from_object(&Object::Null, Some("S")), None);
    }
}
