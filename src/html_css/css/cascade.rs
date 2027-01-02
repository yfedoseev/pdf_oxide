//! CSS cascade — walks a [`Stylesheet`] against a DOM element and
//! produces [`ComputedStyles`]: the property values that should apply
//! to that element after origin/importance/specificity/source-order
//! sorting and inheritance from the parent.
//!
//! This is the layer that turns "we have rules" into "this element's
//! `color` is `red`". The property parsers consume the resulting
//! `Vec<ComponentValue>` per property to produce typed values; the
//! layout engine consumes those.
//!
//! The cascade order matches CSS Cascading and Inheritance L4 §6.4
//! reduced to a single origin (Author):
//!
//!   1. !important Author declarations
//!   2. Normal Author declarations (later source order overrides earlier)
//!
//! User-Agent and User origins are not yet sourced separately —
//! UA defaults will arrive as a hard-coded baseline stylesheet in
//! a user-agent stylesheet (`@page` plus a small UA reset). Until then, properties
//! that aren't declared anywhere fall back to the static [`initial_value`]
//! lookup.
//!
//! Inheritance: hard-coded list of inherited properties matching the
//! CSS Cascade L4 spec for the supported surface. When a
//! property is inherited and the element doesn't declare it, the
//! parent's computed value flows down.

use std::collections::hash_map::Entry;
use std::collections::HashMap;

use super::counters::{evaluate_content, parse_content, CounterState};
use super::matcher::{match_complex_selector, Element};
use super::parser::{ComponentValue, Declaration, Rule, Stylesheet};
use super::selectors::{PseudoElement, Specificity, SubclassSelector};
use super::tokenizer::Token;

// ─────────────────────────────────────────────────────────────────────
// Output type
// ─────────────────────────────────────────────────────────────────────

/// Per-element computed styles — the cascade output.
///
/// Indexed by lowercase property name. Values are kept as the raw
/// component-value sequence so the property parsers can re-walk them
/// without a second tokenisation pass.
#[derive(Debug, Clone, Default)]
pub struct ComputedStyles<'i> {
    properties: HashMap<String, ResolvedValue<'i>>,
    /// Whether only the properties the conversion reads are here.
    is_for_conversion: bool,
}

/// One winning declaration after the cascade picked it.
#[derive(Debug, Clone)]
pub struct ResolvedValue<'i> {
    /// Component values from the declaration's RHS.
    pub value: Vec<ComponentValue<'i>>,
    /// Whether the source declaration carried `!important`.
    pub important: bool,
    /// Specificity of the matching selector — kept so layered cascades
    /// (UA + Author) can re-sort once UA stylesheets land.
    pub specificity: Specificity,
    /// Source order across the whole stylesheet — kept for the same
    /// reason.
    pub source_order: usize,
    /// True if this value was inherited from the parent rather than
    /// declared on the element itself. Layout sometimes wants to know.
    pub inherited: bool,
}

impl<'i> ComputedStyles<'i> {
    /// Look up a property by name (lowercase).
    pub fn get(&self, name: &str) -> Option<&ResolvedValue<'i>> {
        debug_assert!(
            !self.is_for_conversion || is_read_by_conversion(name),
            "`{name}` is missing in `READ_BY_CONVERSION`"
        );
        self.properties.get(name)
    }

    /// Iterate all (name, value) pairs.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &ResolvedValue<'i>)> {
        self.properties.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Number of resolved properties.
    pub fn len(&self) -> usize {
        self.properties.len()
    }

    /// Empty?
    pub fn is_empty(&self) -> bool {
        self.properties.is_empty()
    }
}

// ─────────────────────────────────────────────────────────────────────
// Public entry points
// ─────────────────────────────────────────────────────────────────────

/// Compute styles for `element` against `stylesheet`, taking
/// inheritance from `parent_styles` (pass `None` for the root).
///
/// Inline styles (parsed from the `style="..."` attribute via
/// [`super::parser::parse_declaration_list`]) can be merged via
/// [`apply_inline_declarations`] after this returns — they always win
/// over rule-sourced declarations of the same specificity tier (L4
/// §6.4 step 8).
pub fn cascade<'i, E: Element>(
    stylesheet: &'i Stylesheet<'i>,
    element: E,
    parent_styles: Option<&ComputedStyles<'i>>,
) -> ComputedStyles<'i> {
    cascade_of(stylesheet, element, parent_styles, false)
}

/// [`cascade`] of the properties the conversion to PDF reads alone: a rule may declare
/// thousands of others, for thousands of elements.
pub(crate) fn cascade_for_conversion<'i, E: Element>(
    stylesheet: &'i Stylesheet<'i>,
    element: E,
    parent_styles: Option<&ComputedStyles<'i>>,
) -> ComputedStyles<'i> {
    cascade_of(stylesheet, element, parent_styles, true)
}

fn cascade_of<'i, E: Element>(
    stylesheet: &'i Stylesheet<'i>,
    element: E,
    parent_styles: Option<&ComputedStyles<'i>>,
    is_for_conversion: bool,
) -> ComputedStyles<'i> {
    // Step 1: find the winner per property among the matching rules'
    // declarations.
    let mut winners: HashMap<&'i str, Candidate<'i>> = HashMap::new();
    let mut source_order: usize = 0;
    for rule in &stylesheet.rules {
        if let Rule::Qualified(qrule) = rule {
            let Some(list) = qrule.selectors() else {
                source_order += qrule.declarations.len();
                continue;
            };
            // Pick the highest specificity among the comma-separated
            // selectors that actually match (CSS L4 §6.4 step 7).
            // A selector whose subject is a pseudo-element (`h2::before`)
            // styles that pseudo-element, not the element itself.
            let best_specificity = list
                .selectors
                .iter()
                .filter(|sel| {
                    !sel.compounds.first().is_some_and(|subject| {
                        subject
                            .subclasses
                            .iter()
                            .any(|s| matches!(s, SubclassSelector::PseudoElement(_)))
                    })
                })
                .filter(|sel| match_complex_selector(sel, element))
                .map(|sel| sel.specificity)
                .max();
            if let Some(specificity) = best_specificity {
                let mut take = |position: usize| {
                    let decl = &qrule.declarations[position];
                    let candidate = Candidate {
                        decl,
                        specificity,
                        source_order: source_order + position + 1,
                    };
                    match winners.entry(decl.name.as_ref()) {
                        Entry::Vacant(free) => {
                            free.insert(candidate);
                        },
                        Entry::Occupied(mut taken) => {
                            if candidate.rank() > taken.get().rank() {
                                taken.insert(candidate);
                            }
                        },
                    }
                };
                let read = if is_for_conversion {
                    let positions = qrule.read_declarations();
                    positions.iter().copied().for_each(&mut take);
                    positions.len()
                } else {
                    (0..qrule.declarations.len()).for_each(&mut take);
                    qrule.declarations.len()
                };
                crate::work::add(crate::work::Work::CascadeDeclarations, read);
            }
            source_order += qrule.declarations.len();
        }
    }

    // Step 2: their values.
    let mut properties: HashMap<String, ResolvedValue<'i>> = winners
        .into_iter()
        .map(|(name, winner)| {
            let value = ResolvedValue {
                value: winner.decl.value.clone(),
                important: winner.decl.important,
                specificity: winner.specificity,
                source_order: winner.source_order,
                inherited: false,
            };
            (name.to_string(), value)
        })
        .collect();

    // Step 3: inheritance — for each property in the inherited list
    // that's NOT declared on this element, pull from parent.
    if let Some(parent) = parent_styles {
        for &prop in INHERITED_PROPERTIES {
            if !properties.contains_key(prop) {
                if let Some(parent_val) = parent.properties.get(prop) {
                    let mut inherited = parent_val.clone();
                    inherited.inherited = true;
                    properties.insert(prop.to_string(), inherited);
                }
            }
        }
    }

    ComputedStyles {
        properties,
        is_for_conversion,
    }
}

/// Merge a list of inline-style declarations (from an HTML
/// `style="..."` attribute) into an existing [`ComputedStyles`]. Inline
/// styles are treated as having `Specificity::new(1, 0, 0, 0)` —
/// higher than any rule-sourced selector — per CSS L4 §6.4 step 8.
pub fn apply_inline_declarations<'i>(
    styles: &mut ComputedStyles<'i>,
    declarations: &[Declaration<'i>],
) {
    let inline_specificity = Specificity::new(255, 255, 255);
    let mut order = usize::MAX / 2; // far past any rule-sourced order
    for decl in declarations {
        order += 1;
        let candidate = ResolvedValue {
            value: decl.value.clone(),
            important: decl.important,
            specificity: inline_specificity,
            source_order: order,
            inherited: false,
        };
        // Inline always wins over non-important rules; an !important
        // *rule* still beats a non-important inline style per spec L4
        // §6.4 (User and Author !important come after Author inline
        // when sorted).
        match styles.properties.get(decl.name.as_ref()) {
            Some(existing) if existing.important && !decl.important => {
                // Don't overwrite an !important rule with a normal inline.
                continue;
            },
            _ => {
                styles.properties.insert(decl.name.to_string(), candidate);
            },
        }
    }
}

// ─────────────────────────────────────────────────────────────────────
// Pseudo-element generated content (::before / ::after)
// ─────────────────────────────────────────────────────────────────────

/// Which generated-content pseudo-element to resolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PseudoKind {
    /// `::before`.
    Before,
    /// `::after`.
    After,
}

impl PseudoKind {
    fn matches(self, pe: &PseudoElement) -> bool {
        matches!(
            (self, pe),
            (PseudoKind::Before, PseudoElement::Before) | (PseudoKind::After, PseudoElement::After)
        )
    }
}

/// Resolve the generated text for `element`'s `::before` / `::after`
/// pseudo-element against an empty counter state. Returns `None` when no
/// `content:` declaration matches, when it resolves to `none` / `normal`,
/// or when the result is empty. A document's counters depend on every
/// element before this one: [`pseudo_content_with`] takes the state a walk
/// in document order has reached.
pub fn pseudo_content_for<'i, E: Element>(
    stylesheet: &'i Stylesheet<'i>,
    element: E,
    pseudo: PseudoKind,
) -> Option<String> {
    pseudo_content_with(stylesheet, element, pseudo, &CounterState::new())
}

/// [`pseudo_content_for`] with `counter()` / `counters()` read from `state`.
pub fn pseudo_content_with<'i, E: Element>(
    stylesheet: &'i Stylesheet<'i>,
    element: E,
    pseudo: PseudoKind,
    state: &CounterState,
) -> Option<String> {
    let value = pseudo_value_for(stylesheet, element, pseudo, "content")?;
    let parsed = parse_content(value)?;
    let rendered =
        evaluate_content(&parsed, state, |name| element.attribute(name).map(|s| s.to_string()));
    if rendered.is_empty() {
        None
    } else {
        Some(rendered)
    }
}

/// The winning value of `property` declared for `element`'s `::before` /
/// `::after` pseudo-element, by importance, specificity and source order.
pub fn pseudo_value_for<'i, E: Element>(
    stylesheet: &'i Stylesheet<'i>,
    element: E,
    pseudo: PseudoKind,
    property: &str,
) -> Option<&'i [ComponentValue<'i>]> {
    #[derive(Default)]
    struct Cand<'a> {
        value: &'a [ComponentValue<'a>],
        important: bool,
        specificity: Specificity,
        source_order: usize,
    }

    let mut best: Option<Cand<'_>> = None;
    let mut source_order: usize = 0;
    for rule in &stylesheet.rules {
        let Rule::Qualified(qrule) = rule else {
            continue;
        };
        let Some(list) = qrule.selectors() else {
            source_order += qrule.declarations.len();
            continue;
        };
        // Pick the highest specificity among selectors that (a) target
        // the requested pseudo-element and (b) match the host element.
        let mut sel_spec: Option<Specificity> = None;
        for sel in &list.selectors {
            if sel.compounds.is_empty() {
                continue;
            }
            let subject = &sel.compounds[0];
            let targets_pseudo = subject.subclasses.iter().any(|s| match s {
                SubclassSelector::PseudoElement(pe) => pseudo.matches(pe),
                _ => false,
            });
            if !targets_pseudo {
                continue;
            }
            if match_complex_selector(sel, element) {
                sel_spec = Some(sel_spec.map_or(sel.specificity, |s| s.max(sel.specificity)));
            }
        }
        let Some(specificity) = sel_spec else {
            source_order += qrule.declarations.len();
            continue;
        };
        let read;
        let positions = if is_read_by_conversion(property) {
            qrule.read_declarations_in_any_case()
        } else {
            read = (0..qrule.declarations.len()).collect::<Vec<_>>();
            &read
        };
        for &position in positions {
            let decl = &qrule.declarations[position];
            let source_order = source_order + position + 1;
            if !decl.name.eq_ignore_ascii_case(property) {
                continue;
            }
            let replace = match &best {
                None => true,
                Some(cur) => {
                    (cur.important, cur.specificity, cur.source_order)
                        < (decl.important, specificity, source_order)
                },
            };
            if replace {
                best = Some(Cand {
                    value: decl.value.as_slice(),
                    important: decl.important,
                    specificity,
                    source_order,
                });
            }
        }
        source_order += qrule.declarations.len();
    }

    best.map(|cand| cand.value)
}

// ─────────────────────────────────────────────────────────────────────
// Inherited property list — from CSS Cascade L4 + the property specs
// for the supported surface
// ─────────────────────────────────────────────────────────────────────

/// The properties the conversion to PDF reads, sorted.
const READ_BY_CONVERSION: &[&str] = &[
    "align-content",
    "align-items",
    "align-self",
    "background-color",
    "border",
    "border-bottom",
    "border-bottom-color",
    "border-bottom-style",
    "border-bottom-width",
    "border-collapse",
    "border-color",
    "border-left",
    "border-left-color",
    "border-left-style",
    "border-left-width",
    "border-right",
    "border-right-color",
    "border-right-style",
    "border-right-width",
    "border-spacing",
    "border-style",
    "border-top",
    "border-top-color",
    "border-top-style",
    "border-top-width",
    "border-width",
    "bottom",
    "box-sizing",
    "caption-side",
    "clear",
    "color",
    "column-count",
    "column-gap",
    "column-rule",
    "column-rule-style",
    "column-span",
    "column-width",
    "columns",
    "content",
    "counter-increment",
    "counter-reset",
    "counter-set",
    "direction",
    "display",
    "flex",
    "flex-basis",
    "flex-direction",
    "flex-flow",
    "flex-grow",
    "flex-shrink",
    "flex-wrap",
    "float",
    "font",
    "font-family",
    "font-size",
    "font-style",
    "font-weight",
    "gap",
    "grid-area",
    "grid-auto-columns",
    "grid-auto-flow",
    "grid-auto-rows",
    "grid-column",
    "grid-column-end",
    "grid-column-gap",
    "grid-column-start",
    "grid-gap",
    "grid-row",
    "grid-row-end",
    "grid-row-gap",
    "grid-row-start",
    "grid-template",
    "grid-template-areas",
    "grid-template-columns",
    "grid-template-rows",
    "height",
    "justify-content",
    "justify-items",
    "justify-self",
    "left",
    "letter-spacing",
    "line-height",
    "list-style",
    "list-style-type",
    "margin",
    "margin-bottom",
    "margin-left",
    "margin-right",
    "margin-top",
    "max-height",
    "max-width",
    "min-height",
    "min-width",
    "opacity",
    "overflow",
    "overflow-x",
    "overflow-y",
    "padding",
    "padding-bottom",
    "padding-left",
    "padding-right",
    "padding-top",
    "page-break-after",
    "page-break-before",
    "position",
    "quotes",
    "right",
    "row-gap",
    "text-align",
    "text-decoration",
    "text-decoration-color",
    "text-decoration-line",
    "text-indent",
    "top",
    "transform",
    "vertical-align",
    "visibility",
    "white-space",
    "width",
    "word-spacing",
    "z-index",
];

/// Whether layout, painting or pagination asks for `property`.
pub(crate) fn is_read_by_conversion(property: &str) -> bool {
    READ_BY_CONVERSION.binary_search(&property).is_ok()
}

/// Properties that inherit by default. Inheritance can be forced for
/// any property via the `inherit` keyword (handled by the var() resolver once
/// `var()`/`inherit`/`initial`/`unset`/`revert` keywords land).
const INHERITED_PROPERTIES: &[&str] = &[
    // Typography
    "color",
    "font",
    "font-family",
    "font-feature-settings",
    "font-kerning",
    "font-language-override",
    "font-size",
    "font-size-adjust",
    "font-stretch",
    "font-style",
    "font-synthesis",
    "font-variant",
    "font-variant-alternates",
    "font-variant-caps",
    "font-variant-east-asian",
    "font-variant-ligatures",
    "font-variant-numeric",
    "font-variant-position",
    "font-weight",
    "font-optical-sizing",
    "letter-spacing",
    "line-height",
    "text-align",
    "text-align-last",
    "text-decoration-line",
    "text-decoration-style",
    "text-decoration-color",
    "text-decoration-skip-ink",
    "text-emphasis",
    "text-emphasis-color",
    "text-emphasis-position",
    "text-emphasis-style",
    "text-indent",
    "text-justify",
    "text-orientation",
    "text-rendering",
    "text-shadow",
    "text-transform",
    "text-underline-offset",
    "text-underline-position",
    "white-space",
    "word-break",
    "word-spacing",
    "overflow-wrap",
    "hyphens",
    "tab-size",
    // Direction / writing mode
    "direction",
    "unicode-bidi",
    "writing-mode",
    // Lists
    "list-style",
    "list-style-image",
    "list-style-position",
    "list-style-type",
    // Tables
    "border-collapse",
    "border-spacing",
    "caption-side",
    "empty-cells",
    // Visibility / cursor (cursor not used in PDF but inherits per spec)
    "visibility",
    "cursor",
    // Quotes & generated content
    "quotes",
    // Counter inheritance happens specially via counter-reset/increment;
    // not in this list.
];

// ─────────────────────────────────────────────────────────────────────
// Initial-value fallback (small subset for now; expanded by the property parsers)
// ─────────────────────────────────────────────────────────────────────

/// CSS initial value for a property, expressed as the source string.
/// Returns `None` for properties this lookup doesn't know — callers
/// (the typed property parsers) treat that as "use the property-specific
/// initial value defined inline".
pub fn initial_value(property: &str) -> Option<&'static str> {
    Some(match property {
        "color" => "black",
        "background-color" => "transparent",
        "display" => "inline",
        "position" => "static",
        "font-family" => "serif",
        "font-size" => "16px",
        "font-style" => "normal",
        "font-weight" => "normal",
        "line-height" => "normal",
        "text-align" => "start",
        "text-decoration" => "none",
        "white-space" => "normal",
        "margin" => "0",
        "padding" => "0",
        "border-width" => "0",
        "width" => "auto",
        "height" => "auto",
        "overflow" => "visible",
        "visibility" => "visible",
        _ => return None,
    })
}

// ─────────────────────────────────────────────────────────────────────
// Internal
// ─────────────────────────────────────────────────────────────────────

struct Candidate<'i> {
    decl: &'i Declaration<'i>,
    specificity: Specificity,
    source_order: usize,
}

impl Candidate<'_> {
    /// Importance first, then the selector's specificity, then the later one.
    fn rank(&self) -> (bool, Specificity, usize) {
        (self.decl.important, self.specificity, self.source_order)
    }
}

/// Helper: extract the first ident token from a property value, useful
/// for property lookups in tests and for trivial property-parser stubs.
pub fn first_ident<'a>(value: &'a [ComponentValue<'a>]) -> Option<&'a str> {
    value.iter().find_map(|cv| match cv {
        ComponentValue::Token(Token::Ident(s)) => Some(s.as_ref()),
        _ => None,
    })
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "_tests/cascade__tests.rs"]
mod tests;
