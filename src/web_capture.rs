//! Web Capture (ISO 32000-1 §14.10): the information a document built by
//! capturing web pages keeps about where its pages and images came from.

/// A document's web-capture information.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct WebCapture {
    /// The Web Capture version, `/SpiderInfo` `/V`.
    pub version: Option<f32>,
    /// The content sets the `/URLS` and `/IDS` name trees reach, each once.
    pub content_sets: Vec<ContentSet>,
    /// The pages that carry a capture `/ID` or a preferred zoom `/PZ`.
    pub pages: Vec<CapturedPage>,
}

/// A page's own web-capture entries (§14.10.6).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct CapturedPage {
    /// The page's 0-based index.
    pub index: usize,
    /// `/ID`: the digital identifier of the page's parent content set.
    #[serde(serialize_with = "crate::read_json::base64_opt")]
    pub id: Option<Vec<u8>>,
    /// `/PZ`: the factor by which the page is scaled to undo the
    /// downscaling applied when it was captured.
    pub preferred_zoom: Option<f32>,
}

/// What a content set holds (Table 357, `/S`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum ContentSetKind {
    /// `/SPS`: a page set, the pages one capture produced.
    Pages,
    /// `/SIS`: an image set, the image XObjects one capture produced.
    Images,
}

/// One content set: what a single capture added to the document.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct ContentSet {
    /// Page set or image set.
    pub kind: ContentSetKind,
    /// `/ID`: the digital identifier of the captured content.
    #[serde(serialize_with = "crate::read_json::base64_bytes")]
    pub id: Vec<u8>,
    /// The source URLs, `/SI` `/AU` (one source-information dictionary or
    /// an array of them); for a URL alias dictionary, its destination `/U`.
    pub urls: Vec<String>,
    /// The URL alias dictionaries' `/C`: each chain of URLs that led to a
    /// source URL.
    pub url_chains: Vec<Vec<String>>,
    /// For a page set, the 0-based indices of its pages (`/O`).
    pub pages: Vec<usize>,
    /// For an image set, its image XObjects (`/O`).
    pub images: Vec<crate::object::ObjectRef>,
}

/// How much one `web_capture` call copies out, in bytes: each string's
/// bytes plus [`ITEM_COST`] for every element (string, array entry, page)
/// it copies. Indirect strings and arrays can be shared by any number of
/// entries, so a small file could otherwise make the reader copy the same
/// objects without bound.
pub(crate) const MAX_COPIED_BYTES: usize = 4 << 20;

/// What copying one element is charged, empty or not.
pub(crate) const ITEM_COST: usize = 32;

/// Charge `cost` to `budget`. When it does not fit, the budget is spent and
/// `false` is returned; nothing more is copied after that.
pub(crate) fn charge(cost: usize, budget: &std::cell::Cell<usize>) -> bool {
    match budget.get().checked_sub(cost) {
        Some(left) => {
            budget.set(left);
            true
        },
        None => {
            budget.set(0);
            false
        },
    }
}

/// A byte string, if it and [`ITEM_COST`] fit in what is left of `budget`.
pub(crate) fn take_bytes(bytes: &[u8], budget: &std::cell::Cell<usize>) -> Option<Vec<u8>> {
    charge(bytes.len().saturating_add(ITEM_COST), budget).then(|| bytes.to_vec())
}

/// An array's elements, if [`ITEM_COST`] for each fits in `budget`.
pub(crate) fn take_array(
    array: &crate::object::Object,
    budget: &std::cell::Cell<usize>,
) -> Option<Vec<crate::object::Object>> {
    let items = array.as_array()?;
    charge(items.len().saturating_mul(ITEM_COST), budget).then(|| items.clone())
}

/// A source's URL and the chains that led to it, from a resolved `/AU`:
/// an ASCII string (Table 355) or a URL alias dictionary's `/U` and `/C`
/// (Table 356). `resolve` resolves the dictionary's indirect entries;
/// every string copied is charged to `budget` (see [`take_bytes`]).
pub(crate) fn source_url(
    au: &crate::object::Object,
    resolve: &dyn Fn(&crate::object::Object) -> Option<crate::object::Object>,
    budget: &std::cell::Cell<usize>,
) -> Option<(String, Vec<Vec<String>>)> {
    use crate::object::Object;
    let text = |b: &[u8]| take_bytes(b, budget).map(|b| String::from_utf8_lossy(&b).into_owned());
    let ascii = |o: &Object| text(resolve(o)?.as_string()?);
    match au {
        Object::String(b) => Some((text(b)?, Vec::new())),
        Object::Dictionary(d) => {
            let url = ascii(d.get("U")?)?;
            let mut chains = Vec::new();
            let listed = d
                .get("C")
                .and_then(resolve)
                .and_then(|c| take_array(&c, budget))
                .unwrap_or_default();
            for chain in &listed {
                if budget.get() == 0 {
                    break;
                }
                if let Some(chain) = resolve(chain).and_then(|c| take_array(&c, budget)) {
                    chains.push(chain.iter().map_while(ascii).collect());
                }
            }
            Some((url, chains))
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    fn s(v: &str) -> Object {
        Object::String(v.as_bytes().to_vec())
    }

    fn budget() -> std::cell::Cell<usize> {
        std::cell::Cell::new(MAX_COPIED_BYTES)
    }

    #[test]
    fn test_source_url_from_string_and_alias() {
        let direct = |o: &Object| Some(o.clone());
        assert_eq!(
            source_url(&s("http://a/"), &direct, &budget()),
            Some(("http://a/".into(), vec![]))
        );
        let mut alias = HashMap::new();
        alias.insert("U".to_string(), s("http://a/"));
        alias.insert(
            "C".to_string(),
            Object::Array(vec![Object::Array(vec![s("http://r/"), s("http://a/")])]),
        );
        assert_eq!(
            source_url(&Object::Dictionary(alias), &direct, &budget()),
            Some(("http://a/".into(), vec![vec!["http://r/".into(), "http://a/".into()]]))
        );
    }

    #[test]
    fn test_alias_without_destination_gives_none() {
        let direct = |o: &Object| Some(o.clone());
        assert_eq!(source_url(&Object::Dictionary(HashMap::new()), &direct, &budget()), None);
        assert_eq!(source_url(&Object::Integer(3), &direct, &budget()), None);
    }

    #[test]
    fn test_shared_chains_stop_at_the_byte_budget() {
        // One chain object listed many times: each copy is charged.
        let direct = |o: &Object| Some(o.clone());
        let chain = Object::Array(vec![s("http://r/"); 4]);
        let mut alias = HashMap::new();
        alias.insert("U".to_string(), s("http://a/"));
        alias.insert("C".to_string(), Object::Array(vec![chain; 1000]));
        let per_chain = 4 * ITEM_COST + 4 * (9 + ITEM_COST);
        let budget = std::cell::Cell::new((9 + ITEM_COST) + 1000 * ITEM_COST + 10 * per_chain);
        let (_, chains) = source_url(&Object::Dictionary(alias), &direct, &budget).unwrap();
        assert!(chains.len() <= 11, "{} chains copied", chains.len());
        assert_eq!(budget.get(), 0);
    }

    #[test]
    fn test_take_bytes_spends_the_budget() {
        let budget = std::cell::Cell::new(2 * ITEM_COST + 5);
        assert_eq!(take_bytes(b"abc", &budget), Some(b"abc".to_vec()));
        assert_eq!(budget.get(), ITEM_COST + 2);
        assert_eq!(take_bytes(b"abc", &budget), None);
        assert_eq!(budget.get(), 0);
        // An empty string still costs an element.
        assert_eq!(take_bytes(b"", &budget), None);
    }

    #[test]
    fn test_shared_chain_of_empty_strings_is_charged() {
        let direct = |o: &Object| Some(o.clone());
        let chain = Object::Array(vec![s(""); 1000]);
        let mut alias = HashMap::new();
        alias.insert("U".to_string(), s(""));
        alias.insert("C".to_string(), Object::Array(vec![chain; 1000]));
        let budget = std::cell::Cell::new(MAX_COPIED_BYTES);
        let (_, chains) = source_url(&Object::Dictionary(alias), &direct, &budget).unwrap();
        let copied: usize = chains.iter().map(Vec::len).sum();
        assert!(copied * ITEM_COST <= MAX_COPIED_BYTES, "{copied} strings copied");
        assert_eq!(budget.get(), 0);
    }
}
