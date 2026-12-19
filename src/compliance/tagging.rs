//! Whether a page's content is tagged, for PDF/A level A (ISO 19005-2 §6.8)
//! and PDF/UA (ISO 14289-1 §7.1).
//!
//! Tagged PDF puts every piece of real content in a structure element: its
//! content is a marked-content sequence whose properties carry an `/MCID`
//! (ISO 32000-1 §14.7.4.2), and everything that is not real content —
//! headers, decoration, layout marks — is marked `/Artifact` (§14.8.2.2). A
//! document with `/MarkInfo /Marked true` and a structure tree over content
//! that is neither is a tagged-PDF shell, not tagged PDF.

use std::collections::HashMap;

use crate::content::operators::Operator;
use crate::document::PdfDocument;
use crate::object::Object;

/// One page whose content is not all tagged: where, and the first operator
/// found outside any MCID sequence or artifact.
#[derive(Debug, Clone)]
pub(crate) struct Untagged {
    pub page: usize,
    pub operator: &'static str,
}

/// The pages with content outside any MCID sequence or artifact, and every
/// page whose content could not be read.
pub(crate) fn untagged_content(doc: &PdfDocument) -> (Vec<Untagged>, Vec<String>) {
    let mut untagged = Vec::new();
    let mut unreadable = Vec::new();
    let pages = match doc.page_count() {
        Ok(n) => n,
        Err(e) => return (untagged, vec![format!("the page tree ({e})")]),
    };
    for page in 0..pages {
        let data = match doc.cached_page_content(page) {
            Ok(d) => d,
            Err(e) => {
                unreadable.push(format!("page {} content ({e})", page + 1));
                continue;
            },
        };
        let ops = match crate::content::parser::parse_content_stream(&data) {
            Ok(ops) => ops,
            Err(e) => {
                unreadable.push(format!("page {} content ({e})", page + 1));
                continue;
            },
        };
        let properties = page_properties(doc, page);
        if let Some(operator) = first_untagged(&ops, &properties) {
            untagged.push(Untagged {
                page: page + 1,
                operator,
            });
        }
    }
    (untagged, unreadable)
}

/// The page's `/Resources /Properties`, which a `BDC` may name instead of
/// writing its properties inline.
fn page_properties(doc: &PdfDocument, page: usize) -> HashMap<String, Object> {
    let resolve = |o: &Object| match o {
        Object::Reference(r) => doc.load_object(*r).ok(),
        other => Some(other.clone()),
    };
    doc.get_page(page)
        .ok()
        .and_then(|p| p.as_dict().and_then(|d| d.get("Resources").cloned()))
        .and_then(|r| resolve(&r))
        .and_then(|r| r.as_dict().and_then(|d| d.get("Properties").cloned()))
        .and_then(|p| resolve(&p))
        .and_then(|p| p.as_dict().cloned())
        .unwrap_or_default()
}

/// The first content-producing operator outside every MCID sequence and
/// artifact, if any.
fn first_untagged(ops: &[Operator], properties: &HashMap<String, Object>) -> Option<&'static str> {
    // One entry per open marked-content sequence: whether it tags what is
    // inside it.
    let mut open: Vec<bool> = Vec::new();
    for op in ops {
        let producing = match op {
            Operator::BeginMarkedContent { tag } => {
                open.push(tag == "Artifact");
                continue;
            },
            Operator::BeginMarkedContentDict {
                tag,
                properties: props,
            } => {
                let has_mcid = match props.as_ref() {
                    Object::Dictionary(d) => d.contains_key("MCID"),
                    Object::Name(n) => properties
                        .get(n)
                        .and_then(Object::as_dict)
                        .is_some_and(|d| d.contains_key("MCID")),
                    _ => false,
                };
                open.push(tag == "Artifact" || has_mcid);
                continue;
            },
            Operator::EndMarkedContent => {
                open.pop();
                continue;
            },
            Operator::Tj { .. } | Operator::TJ { .. } => "text",
            Operator::Quote { .. } | Operator::DoubleQuote { .. } => "text",
            Operator::Stroke
            | Operator::CloseAndStroke
            | Operator::Fill
            | Operator::FillEvenOdd
            | Operator::FillStroke
            | Operator::FillStrokeEvenOdd
            | Operator::CloseFillStroke
            | Operator::CloseFillStrokeEvenOdd => "path",
            Operator::Do { .. } => "XObject",
            Operator::InlineImage { .. } => "inline image",
            Operator::PaintShading { .. } => "shading",
            _ => continue,
        };
        if !open.iter().any(|tagged| *tagged) {
            return Some(producing);
        }
    }
    None
}
