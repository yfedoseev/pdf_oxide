//! `::before` / `::after` text, with the document's counters.
//!
//! A counter's value at an element depends on every element before it, so
//! generated content is resolved in one walk over the DOM in document order
//! (CSS Lists 3 §4). An element instantiates, increments and sets its counters
//! in that order (§4.5) before its `::before`, children and `::after`. A
//! counter an element instantiates is seen by the element, its descendants and
//! its following siblings, so it lives in the scope of the element's parent;
//! an element's children and pseudo-elements get a scope of their own. An
//! element that generates no box (`display: none`) touches no counter (§4.5),
//! and neither does a pseudo-element without content.

use std::collections::HashMap;

use crate::html_css::css::parser::ComponentValue;
use crate::html_css::css::tokenizer::Token;
use crate::html_css::css::{
    parse_counter_ops, pseudo_content_with, pseudo_value_for, ComputedStyles, CounterState,
    PseudoKind, Stylesheet,
};
use crate::html_css::html::{Dom, NodeId, NodeKind};

/// The generated text of each element's pseudo-elements.
#[derive(Debug, Default)]
pub struct GeneratedContent {
    /// `::before` text by element.
    pub before: HashMap<NodeId, String>,
    /// `::after` text by element.
    pub after: HashMap<NodeId, String>,
}

/// Resolve every element's `::before` / `::after` text. `styles_for` gives an
/// element's computed styles, inline `style` included.
pub fn generated_content<'i, 's>(
    dom: &Dom,
    stylesheet: &'i Stylesheet<'i>,
    styles_for: impl Fn(NodeId) -> ComputedStyles<'s>,
) -> GeneratedContent {
    let mut walk = Walk {
        dom,
        stylesheet,
        styles_for,
        state: CounterState::new(),
        out: GeneratedContent::default(),
    };
    walk.visit(Dom::ROOT);
    walk.out
}

struct Walk<'d, 'i, F> {
    dom: &'d Dom,
    stylesheet: &'i Stylesheet<'i>,
    styles_for: F,
    state: CounterState,
    out: GeneratedContent,
}

impl<'s, F: Fn(NodeId) -> ComputedStyles<'s>> Walk<'_, '_, F> {
    fn visit(&mut self, id: NodeId) {
        let node = self.dom.node(id);
        if !matches!(node.kind, NodeKind::Element { .. }) {
            for &child in &node.children {
                self.visit(child);
            }
            return;
        }
        let styles = (self.styles_for)(id);
        if styles
            .get("display")
            .is_some_and(|v| first_ident_is(&v.value, "none"))
        {
            return;
        }
        let ops = |name: &str| styles.get(name).map(|v| v.value.as_slice());
        self.apply(ops("counter-reset"), ops("counter-increment"), ops("counter-set"));

        self.state.enter();
        if let Some(text) = self.pseudo(id, PseudoKind::Before) {
            self.out.before.insert(id, text);
        }
        for &child in &self.dom.node(id).children {
            self.visit(child);
        }
        if let Some(text) = self.pseudo(id, PseudoKind::After) {
            self.out.after.insert(id, text);
        }
        self.state.leave();
    }

    /// Apply a pseudo-element's own counter properties, then render its
    /// content. One without content generates no box and changes nothing.
    fn pseudo(&mut self, id: NodeId, pseudo: PseudoKind) -> Option<String> {
        let element = self.dom.element(id)?;
        let content = pseudo_value_for(self.stylesheet, element, pseudo, "content")?;
        if first_ident_is(content, "none") || first_ident_is(content, "normal") {
            return None;
        }
        let ops = |name| pseudo_value_for(self.stylesheet, element, pseudo, name);
        let (reset, increment, set) =
            (ops("counter-reset"), ops("counter-increment"), ops("counter-set"));
        self.apply(reset, increment, set);
        pseudo_content_with(self.stylesheet, element, pseudo, &self.state)
    }

    fn apply(
        &mut self,
        reset: Option<&[ComponentValue<'_>]>,
        increment: Option<&[ComponentValue<'_>]>,
        set: Option<&[ComponentValue<'_>]>,
    ) {
        for op in reset.map(|v| parse_counter_ops(v, 0)).unwrap_or_default() {
            self.state.apply_reset(&op);
        }
        for op in increment
            .map(|v| parse_counter_ops(v, 1))
            .unwrap_or_default()
        {
            self.state.apply_increment(&op);
        }
        for op in set.map(|v| parse_counter_ops(v, 0)).unwrap_or_default() {
            self.state.apply_set(&op);
        }
    }
}

fn first_ident_is(values: &[ComponentValue<'_>], want: &str) -> bool {
    values
        .iter()
        .find(|v| !matches!(v, ComponentValue::Token(Token::Whitespace)))
        .is_some_and(
            |v| matches!(v, ComponentValue::Token(Token::Ident(s)) if s.eq_ignore_ascii_case(want)),
        )
}
