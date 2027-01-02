//! Reverse lookup through the parent tree: content to its structure element.
//!
//! A structure tree maps forward from elements to their marked content; the
//! parent tree (ISO 32000-1:2008 §14.7.4.4, a number tree) maps the other way.
//! A page's `/StructParents` key leads to an array indexed by MCID, and an
//! object that is content on its own (an annotation, an XObject) names its
//! element by its `/StructParent` key. The lookups are by key and visit a
//! bounded number of nodes, so a large or hostile tree costs nothing the
//! forward parse does not.

use crate::compliance::pdf_ua::{number_tree_lookup, NUMBER_TREE_NODE_BUDGET};
use crate::document::PdfDocument;
use crate::error::Result;
use crate::object::{Object, ObjectRef};

/// A structure element found through the parent tree.
#[derive(Debug, Clone, PartialEq)]
pub struct ParentElement {
    /// The element's indirect object, when the parent tree names it by
    /// reference.
    pub object: Option<ObjectRef>,
    /// The type as the element states it (`/S`).
    pub raw_type: String,
    /// The standard type after following the role map (§14.8.4.2).
    pub struct_type: String,
    /// `/Alt`: the element's alternate description.
    pub alt: Option<String>,
    /// `/ActualText`: the text the element stands for.
    pub actual_text: Option<String>,
}

/// The most hops through the role map from a custom type to a standard one.
pub(super) const ROLE_MAP_HOPS: usize = 16;

impl PdfDocument {
    /// The structure element a `/StructParent` key leads to through the parent
    /// tree. `None` when the document has no structure tree or parent tree, or
    /// the tree does not map the key.
    pub fn structure_element_for_parent_key(&self, key: i64) -> Result<Option<ParentElement>> {
        let Some((tree, role_map)) = self.parent_tree_object()? else {
            return Ok(None);
        };
        let mut budget = NUMBER_TREE_NODE_BUDGET;
        let Some(value) = number_tree_lookup(self, &tree, key, 0, &mut budget) else {
            return Ok(None);
        };
        self.parent_element_of(&value, &role_map)
    }

    /// The structure element that owns the marked-content sequence `mcid` of
    /// page `page_index`: the page's `/StructParents` key leads to an array
    /// indexed by MCID. `None` when the page has no such key or the array has
    /// no element at that index.
    pub fn structure_element_for_content(
        &self,
        page_index: usize,
        mcid: i64,
    ) -> Result<Option<ParentElement>> {
        let Some((tree, role_map)) = self.parent_tree_object()? else {
            return Ok(None);
        };
        let page = self.page_object(page_index)?;
        let Some(key) = page
            .as_dict()
            .and_then(|d| d.get("StructParents"))
            .and_then(|k| self.resolve_object(k).ok())
            .and_then(|k| k.as_integer())
        else {
            return Ok(None);
        };
        let mut budget = NUMBER_TREE_NODE_BUDGET;
        let Some(array) = number_tree_lookup(self, &tree, key, 0, &mut budget) else {
            return Ok(None);
        };
        let array = self.resolve_object(&array)?;
        let Some(entry) = usize::try_from(mcid)
            .ok()
            .and_then(|i| array.as_array().and_then(|a| a.get(i)))
        else {
            return Ok(None);
        };
        self.parent_element_of(entry, &role_map)
    }

    /// The parent tree's root node and the role map, `None` without a
    /// structure tree or a parent tree.
    fn parent_tree_object(
        &self,
    ) -> Result<Option<(Object, std::collections::HashMap<String, String>)>> {
        let catalog = self.catalog()?;
        let Some(root) = catalog
            .as_dict()
            .and_then(|c| c.get("StructTreeRoot"))
            .and_then(|r| self.resolve_object(r).ok())
        else {
            return Ok(None);
        };
        let Some(root) = root.as_dict() else {
            return Ok(None);
        };
        let Some(tree) = root
            .get("ParentTree")
            .and_then(|t| self.resolve_object(t).ok())
        else {
            return Ok(None);
        };
        let role_map = root
            .get("RoleMap")
            .and_then(|r| self.resolve_object(r).ok())
            .and_then(|r| r.as_dict().cloned())
            .map(|d| {
                d.into_iter()
                    .filter_map(|(k, v)| v.as_name().map(|n| (k, n.to_string())))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Some((tree, role_map)))
    }

    /// The element a parent-tree value names: a dictionary, or a reference to
    /// one. A null entry (a sequence with no element) is `None`.
    fn parent_element_of(
        &self,
        value: &Object,
        role_map: &std::collections::HashMap<String, String>,
    ) -> Result<Option<ParentElement>> {
        let object = match value {
            Object::Reference(r) => Some(*r),
            _ => None,
        };
        let element = self.resolve_object(value)?;
        let Some(dict) = element.as_dict() else {
            return Ok(None);
        };
        let Some(raw_type) = dict
            .get("S")
            .and_then(|s| self.resolve_object(s).ok())
            .and_then(|s| s.as_name().map(str::to_string))
        else {
            return Ok(None);
        };
        let mut struct_type = raw_type.clone();
        for _ in 0..ROLE_MAP_HOPS {
            match role_map.get(&struct_type) {
                Some(mapped) if *mapped != struct_type => struct_type = mapped.clone(),
                _ => break,
            }
        }
        let text = |name: &str| {
            dict.get(name)
                .and_then(|v| self.resolve_object(v).ok())
                .and_then(|v| v.as_string().map(crate::text_string::decode_text_string))
        };
        Ok(Some(ParentElement {
            object,
            raw_type,
            struct_type,
            alt: text("Alt"),
            actual_text: text("ActualText"),
        }))
    }
}
