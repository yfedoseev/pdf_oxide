//! Extract stylesheet sources from a parsed [`Dom`].
//!
//! Three sources of CSS in an HTML document:
//!
//! 1. `<style>` blocks — body served as-is.
//! 2. `<link rel="stylesheet" href="...">` — URL or path the caller
//!    fetches and feeds back as a `StylesheetSource::Inline`.
//! 3. Per-element `style="..."` attributes — applied as inline
//!    declarations during cascade
//!    (`apply_inline_declarations`).
//!
//! This module surfaces all three so the API layer can decide
//! how to fetch link references — local file when `href` looks like
//! a path, network fetch when it's an HTTP(S) URL and the optional
//! `net` feature is enabled.

use super::dom::{Dom, NodeId, NodeKind};

/// One CSS source extracted from the document.
#[derive(Debug, Clone, PartialEq)]
pub enum StylesheetSource {
    /// `<style>...</style>` body, ready for `parse_stylesheet`.
    Inline(String),
    /// `<link rel="stylesheet" href="...">` — caller fetches.
    External {
        /// `href` value, exactly as it appeared in the attribute.
        href: String,
        /// `media="..."` value if present (for the @media-equivalent
        /// gating). Defaults to `"all"` when absent.
        media: String,
    },
}

/// Inline `style="..."` declaration source for a single element.
#[derive(Debug, Clone, PartialEq)]
pub struct InlineStyle {
    /// Element this inline style applies to.
    pub element: NodeId,
    /// Raw CSS source from the `style` attribute (declaration list,
    /// no rule braces).
    pub source: String,
}

/// All stylesheet sources extracted from `dom`, in document order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedStyles {
    /// `<style>` and `<link>` sources, in document order.
    pub sheets: Vec<StylesheetSource>,
    /// Per-element inline-style declarations, in document order.
    pub inline_styles: Vec<InlineStyle>,
}

/// Walk `dom` collecting every CSS source.
pub fn extract_stylesheets(dom: &Dom) -> ExtractedStyles {
    let mut out = ExtractedStyles::default();
    for id in dom.iter_elements() {
        let node = dom.node(id);
        let NodeKind::Element { tag, attrs } = &node.kind else {
            continue;
        };
        match tag.as_str() {
            "style" => {
                // The tokenizer stashed the body as a single RawText
                // child of the synthetic <style> element.
                if let Some(&kid) = node.children.first() {
                    if let NodeKind::RawText { body, .. } = &dom.node(kid).kind {
                        out.sheets.push(StylesheetSource::Inline(body.clone()));
                    }
                }
            },
            "link" => {
                let rel = attrs
                    .iter()
                    .find(|(k, _)| k == "rel")
                    .map(|(_, v)| v.as_str())
                    .unwrap_or("");
                if !rel
                    .split_ascii_whitespace()
                    .any(|t| t.eq_ignore_ascii_case("stylesheet"))
                {
                    continue;
                }
                let Some(href) = attrs
                    .iter()
                    .find(|(k, _)| k == "href")
                    .map(|(_, v)| v.clone())
                else {
                    continue;
                };
                let media = attrs
                    .iter()
                    .find(|(k, _)| k == "media")
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| "all".into());
                out.sheets.push(StylesheetSource::External { href, media });
            },
            _ => {},
        }
        // Inline style attribute on any element.
        if let Some((_, value)) = attrs.iter().find(|(k, _)| k == "style") {
            if !value.trim().is_empty() {
                out.inline_styles.push(InlineStyle {
                    element: id,
                    source: value.clone(),
                });
            }
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "_tests/stylesheets__tests.rs"]
mod tests;
