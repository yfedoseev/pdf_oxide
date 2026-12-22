//! CSS Selectors L3/L4-subset matcher.
//!
//! Walks a [`SelectorList`] / [`ComplexSelector`] against a
//! DOM element implementing the [`Element`] trait. The matcher is
//! intentionally generic — the DOM supplies the trait implementation
//! over its concrete arena DOM, and downstream tests can implement
//! the trait on whatever mock graph they want (this module's own
//! tests use a tiny `Vec<Node>`-backed mock).
//!
//! Algorithm: standard right-to-left walk per CSS Selectors §15.
//! `compounds[0]` (the subject) must match the candidate element.
//! Then for each `(combinator, compound)` pair leftward, traverse the
//! DOM in the combinator's direction and require a match somewhere
//! along that path. Descendant / subsequent-sibling combinators take
//! a "match anywhere" flavour; child / next-sibling take a single
//! step.
//!
//! UA-state pseudo-classes (`:hover`, `:focus`, `:visited`, `:checked`,
//! …) always return false. Document-level state doesn't exist in a
//! paged-PDF pipeline.

use super::selectors::{
    AnPlusB, AttributeCase, AttributeOp, AttributeSelector, Combinator, ComplexSelector,
    CompoundSelector, ElementSelector, PseudoClass, SelectorList, SubclassSelector,
};

// ─────────────────────────────────────────────────────────────────────
// Element trait — the contract the DOM implements
// ─────────────────────────────────────────────────────────────────────

/// Read-only DOM element view consumed by the matcher.
///
/// Implementors provide:
/// - **Identity**: tag name, id, classes, arbitrary attribute lookup.
/// - **Tree navigation**: parent, prev/next sibling.
/// - **Position info**: the various sibling-position counts that
///   `:nth-*` and `:first-child` etc. need.
///
/// All "Self" return types use `Self` rather than a borrow so
/// implementors backed by an arena (DOM-1's planned shape) can return
/// cheap `Copy` element handles instead of borrowed references.
pub trait Element: Sized + Copy {
    /// Lowercase HTML tag name (`"div"`, `"p"`, …).
    fn local_name(&self) -> &str;
    /// `id="..."` attribute value, if present.
    fn id(&self) -> Option<&str>;
    /// True if the `class` attribute contains `class_name` as a
    /// whitespace-separated token.
    fn has_class(&self, class_name: &str) -> bool;
    /// Get an attribute value by name (case-insensitive in HTML; the
    /// matcher passes the selector's exact casing — implementor
    /// normalises).
    fn attribute(&self, name: &str) -> Option<&str>;
    /// True if the named attribute is present (regardless of value).
    fn has_attribute(&self, name: &str) -> bool;

    /// Parent element, if any. `None` for the root.
    fn parent(&self) -> Option<Self>;
    /// Previous element sibling (skip text/comment nodes).
    fn prev_element_sibling(&self) -> Option<Self>;
    /// Next element sibling.
    fn next_element_sibling(&self) -> Option<Self>;

    /// True iff this is the document root (no parent).
    fn is_root(&self) -> bool {
        self.parent().is_none()
    }
    /// True iff the element has no element children and no
    /// non-whitespace text content. CSS `:empty`.
    fn is_empty(&self) -> bool;

    /// 1-indexed sibling position among **element** siblings.
    /// Used by `:nth-child` and `:first-child`/`:last-child`.
    fn sibling_index(&self) -> usize {
        let mut count = 1usize;
        let mut cur = self.prev_element_sibling();
        while let Some(s) = cur {
            count += 1;
            cur = s.prev_element_sibling();
        }
        count
    }
    /// Total number of **element** siblings including this one.
    /// Used by `:nth-last-child` and `:last-child`.
    fn sibling_count(&self) -> usize {
        let forward = {
            let mut count = 0usize;
            let mut cur = self.next_element_sibling();
            while let Some(s) = cur {
                count += 1;
                cur = s.next_element_sibling();
            }
            count
        };
        self.sibling_index() + forward
    }
    /// 1-indexed position among siblings sharing the same `local_name`.
    fn sibling_index_of_type(&self) -> usize {
        let me = self.local_name();
        let mut count = 1usize;
        let mut cur = self.prev_element_sibling();
        while let Some(s) = cur {
            if s.local_name() == me {
                count += 1;
            }
            cur = s.prev_element_sibling();
        }
        count
    }
    /// Total number of siblings sharing the same `local_name` (incl. self).
    fn sibling_count_of_type(&self) -> usize {
        let me = self.local_name();
        let forward = {
            let mut count = 0usize;
            let mut cur = self.next_element_sibling();
            while let Some(s) = cur {
                if s.local_name() == me {
                    count += 1;
                }
                cur = s.next_element_sibling();
            }
            count
        };
        self.sibling_index_of_type() + forward
    }

    /// True iff some descendant matches `pred`. Default: depth-first
    /// walk via an explicit stack so generics don't blow up
    /// instantiation depth on `:has()` calls. Implementors with an
    /// arena can override for speed.
    fn any_descendant<F: FnMut(Self) -> bool>(&self, mut pred: F) -> bool {
        let mut stack: Vec<Self> = Vec::new();
        for c in self.element_children() {
            stack.push(c);
        }
        while let Some(node) = stack.pop() {
            if pred(node) {
                return true;
            }
            for c in node.element_children() {
                stack.push(c);
            }
        }
        false
    }

    /// Iterator over direct element children. Default walks via
    /// `next_element_sibling()` from `first_element_child()`.
    fn element_children(&self) -> ElementChildren<Self> {
        ElementChildren {
            current: self.first_element_child(),
        }
    }
    /// First element child, if any.
    fn first_element_child(&self) -> Option<Self>;
}

/// Iterator returned by [`Element::element_children`].
pub struct ElementChildren<E> {
    current: Option<E>,
}
impl<E: Element> Iterator for ElementChildren<E> {
    type Item = E;
    fn next(&mut self) -> Option<E> {
        let c = self.current?;
        self.current = c.next_element_sibling();
        Some(c)
    }
}

// ─────────────────────────────────────────────────────────────────────
// Matching
// ─────────────────────────────────────────────────────────────────────

/// True if any selector in the list matches `element`.
pub fn match_selector_list<E: Element>(list: &SelectorList, element: E) -> bool {
    list.selectors
        .iter()
        .any(|sel| match_complex_selector(sel, element))
}

/// True if `selector` matches `element`.
pub fn match_complex_selector<E: Element>(selector: &ComplexSelector, element: E) -> bool {
    matches!(match_from(selector, 0, element), Outcome::Matched)
}

/// How a match attempt failed, and so where trying again can still help.
///
/// Without this, every failure retried every other candidate: a selector
/// of `k` descendant combinators against an element `d` levels deep tried
/// every combination of ancestors, `O(d^k)`. Telling the caller how far a
/// failure reaches is how browser engines keep matching linear (the
/// `SelectorMatchingResult` of the `selectors` crate used by Servo and
/// Firefox).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Matched,
    /// The compound did not match this element: a sibling further back may.
    RestartFromClosestLaterSibling,
    /// A sibling step ran out of candidates: only another ancestor, tried
    /// by an enclosing descendant combinator, may help.
    RestartFromClosestDescendant,
    /// An ancestor step ran out of ancestors: no higher ancestor can match
    /// either, so every enclosing combinator fails too.
    NotMatchedGlobally,
}

/// Match `selector.compounds[idx..]`, with `compounds[idx]` against `element`.
fn match_from<E: Element>(selector: &ComplexSelector, idx: usize, element: E) -> Outcome {
    if !match_compound(&selector.compounds[idx], element) {
        return Outcome::RestartFromClosestLaterSibling;
    }
    if idx + 1 >= selector.compounds.len() {
        // Hit the leftmost compound — full match.
        return Outcome::Matched;
    }
    let combinator = selector.combinators[idx];
    let candidate_not_found = match combinator {
        Combinator::NextSibling | Combinator::SubsequentSibling => {
            Outcome::RestartFromClosestDescendant
        },
        Combinator::Child | Combinator::Descendant => Outcome::NotMatchedGlobally,
    };
    let step = |e: E| match combinator {
        Combinator::Child | Combinator::Descendant => e.parent(),
        Combinator::NextSibling | Combinator::SubsequentSibling => e.prev_element_sibling(),
    };
    let mut next = step(element);
    loop {
        let Some(candidate) = next else {
            return candidate_not_found;
        };
        let outcome = match_from(selector, idx + 1, candidate);
        match (outcome, combinator) {
            // Settled, or a single-step combinator with nothing else to try.
            (Outcome::Matched, _)
            | (Outcome::NotMatchedGlobally, _)
            | (_, Combinator::NextSibling) => return outcome,
            // A parent step failed: only an enclosing descendant combinator,
            // trying a higher ancestor, may still succeed.
            (_, Combinator::Child) => return Outcome::RestartFromClosestDescendant,
            // A sibling run that needs another ancestor gives up here.
            (Outcome::RestartFromClosestDescendant, Combinator::SubsequentSibling) => {
                return outcome
            },
            // Otherwise the next candidate — the next ancestor or earlier
            // sibling — may match.
            _ => {},
        }
        next = step(candidate);
    }
}

fn match_compound<E: Element>(compound: &CompoundSelector, element: E) -> bool {
    if let Some(elt_sel) = &compound.element {
        if !match_element_selector(elt_sel, element) {
            return false;
        }
    }
    for sub in &compound.subclasses {
        if !match_subclass(sub, element) {
            return false;
        }
    }
    true
}

fn match_element_selector<E: Element>(sel: &ElementSelector, element: E) -> bool {
    match sel {
        ElementSelector::Universal => true,
        ElementSelector::Type(name) => element.local_name().eq_ignore_ascii_case(name),
    }
}

fn match_subclass<E: Element>(sub: &SubclassSelector, element: E) -> bool {
    match sub {
        SubclassSelector::Class(c) => element.has_class(c),
        SubclassSelector::Id(id) => element.id().map(|s| s == id).unwrap_or(false),
        SubclassSelector::Attribute(a) => match_attribute(a, element),
        SubclassSelector::PseudoClass(pc) => match_pseudo_class(pc, element),
        // Pseudo-elements are *generated content boxes*, not real
        // elements. The cascade asks "does this element have a ::before
        // box?" by collecting matching ::before/::after/::first-line/
        // ::first-letter rules separately. From the matcher's POV we
        // just say "yes the host element matches" — the selector with
        // ::after applies to the element, and the cascade plumbing
        // routes the resulting style to the generated box. The current implementation ships
        // ::before/::after content; ::first-line/::first-letter wire in
        // during inline formatting.
        SubclassSelector::PseudoElement(_) => true,
    }
}

fn match_attribute<E: Element>(a: &AttributeSelector, element: E) -> bool {
    let Some(actual) = element.attribute(&a.name) else {
        return a.op.is_none() && element.has_attribute(&a.name);
    };
    let Some(op) = a.op else {
        // Presence-only — already true since attribute() returned Some.
        return true;
    };
    let Some(expected) = a.value.as_deref() else {
        return false;
    };
    let case_insensitive = match a.case {
        AttributeCase::Sensitive => false,
        AttributeCase::Insensitive => true,
        // CSS Selectors L4 §6.3.6: HTML attributes are case-insensitive
        // by default for a known list (type, lang, dir, …) but case-
        // sensitive otherwise. The current implementation takes the simple-and-correct path
        // of case-sensitive default; the `i` flag overrides to insensitive.
        AttributeCase::Default => false,
    };
    let cmp = |a: &str, b: &str| {
        if case_insensitive {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
    };
    match op {
        AttributeOp::Equals => cmp(actual, expected),
        AttributeOp::Includes => actual.split_whitespace().any(|tok| cmp(tok, expected)),
        AttributeOp::DashMatch => {
            cmp(actual, expected)
                || actual
                    .strip_prefix(expected)
                    .map(|rest| rest.starts_with('-'))
                    .unwrap_or(false)
        },
        AttributeOp::Prefix => {
            !expected.is_empty()
                && (if case_insensitive {
                    actual
                        .to_ascii_lowercase()
                        .starts_with(&expected.to_ascii_lowercase())
                } else {
                    actual.starts_with(expected)
                })
        },
        AttributeOp::Suffix => {
            !expected.is_empty()
                && (if case_insensitive {
                    actual
                        .to_ascii_lowercase()
                        .ends_with(&expected.to_ascii_lowercase())
                } else {
                    actual.ends_with(expected)
                })
        },
        AttributeOp::Substring => {
            !expected.is_empty()
                && (if case_insensitive {
                    actual
                        .to_ascii_lowercase()
                        .contains(&expected.to_ascii_lowercase())
                } else {
                    actual.contains(expected)
                })
        },
    }
}

fn match_pseudo_class<E: Element>(pc: &PseudoClass, element: E) -> bool {
    match pc {
        PseudoClass::Root => element.is_root(),
        PseudoClass::Empty => element.is_empty(),
        PseudoClass::FirstChild => element.sibling_index() == 1,
        PseudoClass::LastChild => element.sibling_index() == element.sibling_count(),
        PseudoClass::OnlyChild => element.sibling_count() == 1,
        PseudoClass::FirstOfType => element.sibling_index_of_type() == 1,
        PseudoClass::LastOfType => {
            element.sibling_index_of_type() == element.sibling_count_of_type()
        },
        PseudoClass::OnlyOfType => element.sibling_count_of_type() == 1,
        PseudoClass::NthChild(an_b) => an_plus_b_matches(*an_b, element.sibling_index()),
        PseudoClass::NthLastChild(an_b) => {
            an_plus_b_matches(*an_b, element.sibling_count() - element.sibling_index() + 1)
        },
        PseudoClass::NthOfType(an_b) => an_plus_b_matches(*an_b, element.sibling_index_of_type()),
        PseudoClass::NthLastOfType(an_b) => an_plus_b_matches(
            *an_b,
            element.sibling_count_of_type() - element.sibling_index_of_type() + 1,
        ),
        PseudoClass::Is(list) | PseudoClass::Where(list) => match_selector_list(list, element),
        PseudoClass::Not(list) => !match_selector_list(list, element),
        PseudoClass::Has(list) => element.any_descendant(|d| match_selector_list(list, d)),
        // No UA state in PDF rendering.
        PseudoClass::UaState(_) | PseudoClass::Functional { .. } => false,
    }
}

/// True if `index` (1-based) satisfies `An+B` for some integer n ≥ 0.
fn an_plus_b_matches(an_b: AnPlusB, index: usize) -> bool {
    let i = index as i64;
    let a = an_b.a as i64;
    let b = an_b.b as i64;
    if a == 0 {
        return i == b;
    }
    // i = a*n + b ⇒ n = (i - b) / a, must be a non-negative integer.
    let diff = i - b;
    if diff == 0 {
        return true;
    }
    if a.signum() != diff.signum() {
        return false;
    }
    diff % a == 0
}

// ─────────────────────────────────────────────────────────────────────
// Tests — uses a small Vec<Node>-backed mock DOM
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "_tests/matcher__tests.rs"]
mod tests;
