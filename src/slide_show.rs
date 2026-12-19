//! Alternate presentations (ISO 32000-1 §13.5): slide shows a document
//! carries alongside its pages.

/// One slide show from the name dictionary's `/AlternatePresentations`
/// tree (Table 297).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct SlideShow {
    /// The name the tree gives the slide show.
    pub name: String,
    /// The names in its `/Resources` name tree, in tree order.
    pub resources: Vec<String>,
    /// `/StartResource`: the name of the resource the show starts from.
    pub start_resource: String,
    /// The start resource's file name, when it is a file specification,
    /// made safe to use as a local file name (no directory components).
    pub start_file_name: Option<String>,
    /// The start resource's embedded file, decoded; `None` when it embeds
    /// no readable file.
    #[serde(serialize_with = "crate::read_json::base64_opt")]
    pub start_data: Option<Vec<u8>>,
}

/// Whether `dict` is a slide show this reader presents: Table 297's
/// `/Type /SlideShow` with `/Subtype /Embedded`, the one subtype defined.
pub(crate) fn is_embedded_slide_show(
    dict: &std::collections::HashMap<String, crate::object::Object>,
) -> bool {
    dict.get("Type").and_then(|t| t.as_name()) == Some("SlideShow")
        && dict.get("Subtype").and_then(|t| t.as_name()) == Some("Embedded")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    fn dict(entries: &[(&str, &str)]) -> HashMap<String, Object> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), Object::Name(v.to_string())))
            .collect()
    }

    #[test]
    fn test_only_embedded_slide_shows_are_presented() {
        assert!(is_embedded_slide_show(&dict(&[("Type", "SlideShow"), ("Subtype", "Embedded")])));
        assert!(!is_embedded_slide_show(&dict(&[("Type", "SlideShow"), ("Subtype", "Other")])));
        assert!(!is_embedded_slide_show(&dict(&[("Type", "Filespec")])));
        assert!(!is_embedded_slide_show(&dict(&[("Subtype", "Embedded")])));
    }
}
