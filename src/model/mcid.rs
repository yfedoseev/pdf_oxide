//! The marked-content scope a run belongs to (ISO 32000-1 §14.7.4).

use crate::object::ObjectRef;

/// Source of a Marked Content Identifier (MCID).
///
/// Per ISO 32000-1:2008 §14.7.4.3, MCIDs are NOT page-global. Each
/// content stream that can carry `/StructParents` defines its own MCID
/// namespace:
///
/// - A **page** content stream (`Page::StructParents`).
/// - A **Form XObject** content stream (`/Subtype /Form`,
///   `Form::StructParents`).
/// - A **Tiling Pattern** content stream (`/PatternType 1`,
///   `Pattern::StructParents`).
///
/// Two Form XObjects rendered on the same page may both emit MCID `0`
/// inside their respective streams; they refer to different structure
/// elements and must NOT collapse onto a single key. The same applies
/// to two Tiling Patterns. This enum is the namespace-discriminator that
/// keeps them apart.
///
/// `ActualTextIndex` and `TextSpan::mcid_scope` use this enum as the
/// scope half of their `(scope, mcid)` lookup key.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize)]
pub enum McidScope {
    /// MCID drawn directly by the page content stream. The `u32` is the
    /// 0-based page index.
    Page(u32),
    /// MCID drawn by a Form XObject content stream. The `ObjectRef`
    /// identifies the form (so two distinct forms on one page stay
    /// distinct).
    Form(ObjectRef),
    /// MCID drawn by a Tiling Pattern content stream. The `ObjectRef`
    /// identifies the pattern (so two distinct patterns on one page
    /// stay distinct).
    Pattern(ObjectRef),
}

impl McidScope {
    /// Returns the page index when the scope is `Page(p)`, otherwise
    /// `None`. Useful for assemblers that want a fast-path on the
    /// common case.
    pub fn page(&self) -> Option<u32> {
        match self {
            McidScope::Page(p) => Some(*p),
            _ => None,
        }
    }
}
