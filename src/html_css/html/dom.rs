//! Flat arena DOM built from the HTML tokenizer.
//!
//! Trades expressiveness for cheap traversal: every node is an entry
//! in `Dom::nodes`; references between nodes are `NodeId` (a `u32`
//! index). Sibling iteration walks parent's `children` vector directly;
//! a node's place in that vector comes from a table kept per `Dom`,
//! not from a search of the vector.
//!
//! [`DomElement`] is a `Copy` handle pairing a `NodeId` with a
//! `&Dom`. It implements [`super::super::css::Element`] so the cascade
//! engine matches selectors against real document nodes — closing the
//! loop from the selector matcher (Element trait + matcher) through the cascade.
//!
//! Tree construction handles the common implicit-close cases that
//! showed up in the fixtures (`<p>` auto-closes when another
//! `<p>` opens; `<li>` auto-closes when another `<li>` opens). The
//! full WHATWG insertion-mode state machine is *not* implemented —
//! The current implementation documents that callers needing wild-HTML tolerance should
//! preprocess.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::html_css::css::matcher::{Element, ElementChildren};

use super::tokenizer::{tokenize, HtmlToken};

/// Index into [`Dom::nodes`].
pub type NodeId = u32;

/// What kind of node.
#[derive(Debug, Clone)]
pub enum NodeKind {
    /// The document root. Always at `NodeId(0)`.
    Document,
    /// `<tag attrs>...</tag>`.
    Element {
        /// Lowercase tag name.
        tag: String,
        /// Attribute map. Order is irrelevant for the matcher; we use
        /// a `Vec` because attribute counts are typically tiny and
        /// linear scan beats a HashMap for sub-10-attr nodes.
        attrs: Vec<(String, String)>,
    },
    /// Text content.
    Text(String),
    /// HTML comment — preserved for round-tripping but layout ignores.
    Comment(String),
    /// Raw text from a `<style>` or `<script>` element.
    RawText {
        /// `"style"` or `"script"`.
        host_tag: String,
        /// Body bytes.
        body: String,
    },
}

/// One node in the DOM.
#[derive(Debug, Clone)]
pub struct Node {
    /// What kind of node.
    pub kind: NodeKind,
    /// Parent node, or `None` for the document root.
    pub parent: Option<NodeId>,
    /// Direct children in source order.
    pub children: Vec<NodeId>,
}

/// The whole DOM.
#[derive(Debug, Clone, Default)]
pub struct Dom {
    /// All nodes, including the synthetic Document root at index 0.
    pub nodes: Vec<Node>,
    /// Sibling positions, one entry per node in `nodes`. Computed from
    /// `nodes` on the first position query and never recomputed, so
    /// `nodes` must be complete before selectors are matched.
    siblings: OnceLock<Vec<SiblingInfo>>,
}

/// A node's place among the children of its parent. The four counts
/// are 1-based, the way the `:nth-*` pseudo-classes number things, and
/// take element nodes only into account.
#[derive(Debug, Clone, Copy)]
struct SiblingInfo {
    /// Index into the parent's `children`.
    child_index: u32,
    /// Position among the element siblings.
    index: u32,
    /// Number of element siblings, counting this one.
    count: u32,
    /// Position among the element siblings that share its tag.
    index_of_type: u32,
    /// Number of element siblings that share its tag, counting this one.
    count_of_type: u32,
}

impl Dom {
    /// Construct a fresh DOM with just the document root.
    pub fn new() -> Self {
        let mut d = Self {
            nodes: Vec::with_capacity(64),
            siblings: OnceLock::new(),
        };
        d.nodes.push(Node {
            kind: NodeKind::Document,
            parent: None,
            children: Vec::new(),
        });
        d
    }

    /// Document root.
    pub const ROOT: NodeId = 0;

    /// Get a node by id.
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id as usize]
    }

    /// Iterate all element nodes in document order.
    pub fn iter_elements(&self) -> impl Iterator<Item = NodeId> + '_ {
        (0..self.nodes.len() as NodeId)
            .filter(move |&i| matches!(self.nodes[i as usize].kind, NodeKind::Element { .. }))
    }

    /// Get a [`DomElement`] handle for the given id, returning `None`
    /// if the id doesn't point to an element.
    pub fn element(&self, id: NodeId) -> Option<DomElement<'_>> {
        if matches!(self.nodes[id as usize].kind, NodeKind::Element { .. }) {
            Some(DomElement { dom: self, id })
        } else {
            None
        }
    }

    /// Find the first element matching the predicate (DFS).
    pub fn find_element(
        &self,
        mut pred: impl FnMut(&str, &[(String, String)]) -> bool,
    ) -> Option<NodeId> {
        for id in self.iter_elements() {
            if let NodeKind::Element { tag, attrs } = &self.nodes[id as usize].kind {
                if pred(tag, attrs) {
                    return Some(id);
                }
            }
        }
        None
    }

    /// Find the first element with the given lowercase tag name.
    pub fn find_by_tag(&self, name: &str) -> Option<NodeId> {
        self.find_element(|tag, _| tag == name)
    }

    /// Sibling positions of node `id`.
    ///
    /// Every rule asks for these of every element, so the first query finds
    /// those of all nodes in one pass.
    fn sibling_info(&self, id: NodeId) -> SiblingInfo {
        let table = self.siblings.get_or_init(|| index_siblings(&self.nodes));
        // A node put in after the table was made stands for itself.
        table.get(id as usize).copied().unwrap_or(ALONE)
    }
}

/// A node that appears in no `children` list is its own only sibling.
const ALONE: SiblingInfo = SiblingInfo {
    child_index: 0,
    index: 1,
    count: 1,
    index_of_type: 1,
    count_of_type: 1,
};

/// Build the table behind [`Dom::sibling_info`] in one sweep over the
/// arena, parent by parent.
fn index_siblings(nodes: &[Node]) -> Vec<SiblingInfo> {
    let mut info = vec![ALONE; nodes.len()];
    let mut of_type: HashMap<&str, u32> = HashMap::new();
    for parent in nodes {
        if parent.children.is_empty() {
            continue;
        }
        of_type.clear();
        let mut elements = 0u32;
        for (&kid, child_index) in parent.children.iter().zip(0u32..) {
            let slot = &mut info[kid as usize];
            slot.child_index = child_index;
            if let NodeKind::Element { tag, .. } = &nodes[kid as usize].kind {
                let same_tag = of_type.entry(tag.as_str()).or_insert(0);
                *same_tag += 1;
                elements += 1;
                slot.index = elements;
                slot.index_of_type = *same_tag;
            }
        }
        // Totals have to wait until the whole child list has been read.
        for &kid in &parent.children {
            if let NodeKind::Element { tag, .. } = &nodes[kid as usize].kind {
                let slot = &mut info[kid as usize];
                slot.count = elements;
                if let Some(&same_tag) = of_type.get(tag.as_str()) {
                    slot.count_of_type = same_tag;
                }
            }
        }
    }
    info
}

// ─────────────────────────────────────────────────────────────────────
// Tree construction
// ─────────────────────────────────────────────────────────────────────

/// Tags that close any currently-open `<p>` when they open. The HTML5
/// spec's full list is bigger; this covers what HTML→PDF inputs hit.
const CLOSES_P_ON_OPEN: &[&str] = &[
    "address",
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "dl",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "main",
    "menu",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "ul",
];

/// The deepest an element may be nested in a parsed [`Dom`].
///
/// Box-tree construction, layout and painting each walk the tree recursively,
/// one stack frame per level, so an unbounded depth is a stack overflow. An
/// element opened deeper than this is attached to the deepest element allowed
/// — its content is kept, one level up — as browsers' HTML parsers cap their
/// tree depth (Blink at 512).
pub const MAX_DOM_DEPTH: usize = 256;

/// Parse an HTML source string into a [`Dom`].
///
/// Nesting past [`MAX_DOM_DEPTH`] is flattened into the deepest element
/// allowed.
pub fn parse_document(input: &str) -> Dom {
    let tokens = tokenize(input);
    let mut dom = Dom::new();
    let mut stack: Vec<NodeId> = vec![Dom::ROOT];
    // Tags opened past MAX_DOM_DEPTH: never pushed on `stack`, so their end
    // tags are matched here rather than closing an ancestor.
    let mut flattened: Vec<String> = Vec::new();

    for tok in tokens {
        match tok {
            HtmlToken::Doctype(_) | HtmlToken::Eof => {
                // Doctype is ignored; Eof terminates outer loop.
                if matches!(tok, HtmlToken::Eof) {
                    break;
                }
            },
            HtmlToken::Comment(body) => {
                let parent = *stack.last().unwrap();
                push_child(
                    &mut dom,
                    parent,
                    Node {
                        kind: NodeKind::Comment(body),
                        parent: Some(parent),
                        children: Vec::new(),
                    },
                );
            },
            HtmlToken::Text(s) => {
                if s.is_empty() {
                    continue;
                }
                let parent = *stack.last().unwrap();
                push_child(
                    &mut dom,
                    parent,
                    Node {
                        kind: NodeKind::Text(s),
                        parent: Some(parent),
                        children: Vec::new(),
                    },
                );
            },
            HtmlToken::RawText { host_tag, body } => {
                // Synthesize a host element with one RawText child so
                // selectors can still match `style`, `script`,
                // and stylesheet extraction can extract the body via NodeKind::RawText
                // child.
                let parent = *stack.last().unwrap();
                let host = push_child(
                    &mut dom,
                    parent,
                    Node {
                        kind: NodeKind::Element {
                            tag: host_tag.clone(),
                            attrs: Vec::new(),
                        },
                        parent: Some(parent),
                        children: Vec::new(),
                    },
                );
                push_child(
                    &mut dom,
                    host,
                    Node {
                        kind: NodeKind::RawText { host_tag, body },
                        parent: Some(host),
                        children: Vec::new(),
                    },
                );
            },
            HtmlToken::StartTag {
                name,
                attrs,
                self_closing,
            } => {
                // Implicit-close handling.
                if CLOSES_P_ON_OPEN.contains(&name.as_str()) && stack_top_is(&dom, &stack, "p") {
                    stack.pop();
                }
                if name == "li" && stack_top_is(&dom, &stack, "li") {
                    stack.pop();
                }
                let parent = *stack.last().unwrap();
                let new_id = push_child(
                    &mut dom,
                    parent,
                    Node {
                        kind: NodeKind::Element {
                            tag: name.clone(),
                            attrs,
                        },
                        parent: Some(parent),
                        children: Vec::new(),
                    },
                );
                if !self_closing {
                    // `stack` holds the root too, so its length is the depth
                    // a child of `new_id` would have.
                    if stack.len() <= MAX_DOM_DEPTH {
                        stack.push(new_id);
                    } else {
                        flattened.push(name);
                    }
                }
            },
            HtmlToken::EndTag { name } => {
                if flattened.last() == Some(&name) {
                    flattened.pop();
                    continue;
                }
                // Pop until we find a matching open tag, or until we
                // can't (forgive over-eager closes by leaving the
                // stack alone).
                let mut found_at: Option<usize> = None;
                for (i, &nid) in stack.iter().enumerate().rev() {
                    if let NodeKind::Element { tag, .. } = &dom.nodes[nid as usize].kind {
                        if tag == &name {
                            found_at = Some(i);
                            break;
                        }
                    }
                }
                if let Some(i) = found_at {
                    while stack.len() > i {
                        stack.pop();
                    }
                }
            },
        }
    }

    imply_html_and_body(&mut dom);
    dom
}

/// HTML §13.2.6.4: a document without `html` and `body` start tags has them
/// implied — its content is body content. Without them a fragment's first
/// element stood as the root element, so `body { … }` rules matched nothing
/// and CSS 2.1 §14.2's canvas propagation read the wrong element. A document
/// that writes `html` keeps it; a `body` is implied inside an `html` that
/// lacks one, around everything but its `head`.
fn imply_html_and_body(dom: &mut Dom) {
    let is_tag = |dom: &Dom, id: NodeId, name: &str| matches!(&dom.nodes[id as usize].kind, NodeKind::Element { tag, .. } if tag == name);
    let element_node = |tag: &str, parent: NodeId| Node {
        kind: NodeKind::Element {
            tag: tag.to_string(),
            attrs: Vec::new(),
        },
        parent: Some(parent),
        children: Vec::new(),
    };
    // Move `children` under `new_parent`, keeping their order.
    fn reparent(dom: &mut Dom, children: &[NodeId], new_parent: NodeId) {
        for &c in children {
            dom.nodes[c as usize].parent = Some(new_parent);
            dom.nodes[new_parent as usize].children.push(c);
        }
    }

    let root_children = dom.nodes[Dom::ROOT as usize].children.clone();
    let html = match root_children
        .iter()
        .copied()
        .find(|&c| is_tag(dom, c, "html"))
    {
        Some(html) => html,
        None => {
            if root_children.is_empty() {
                return;
            }
            dom.nodes[Dom::ROOT as usize].children.clear();
            let html = push_child(dom, Dom::ROOT, element_node("html", Dom::ROOT));
            // A doctype or comment ahead of the content stays where it is;
            // elements and text are the document's body.
            let (kept, moved): (Vec<NodeId>, Vec<NodeId>) = root_children
                .iter()
                .copied()
                .partition(|&c| matches!(dom.nodes[c as usize].kind, NodeKind::Comment(_)));
            let mut root_kids = kept;
            root_kids.push(html);
            dom.nodes[Dom::ROOT as usize].children = root_kids;
            let body = push_child(dom, html, element_node("body", html));
            reparent(dom, &moved, body);
            return;
        },
    };
    let html_children = dom.nodes[html as usize].children.clone();
    if html_children.iter().any(|&c| is_tag(dom, c, "body")) {
        return;
    }
    let (kept, moved): (Vec<NodeId>, Vec<NodeId>) = html_children.iter().copied().partition(|&c| {
        is_tag(dom, c, "head") || matches!(dom.nodes[c as usize].kind, NodeKind::Comment(_))
    });
    if moved.is_empty() {
        return;
    }
    dom.nodes[html as usize].children = kept;
    let body = push_child(dom, html, element_node("body", html));
    reparent(dom, &moved, body);
}

fn push_child(dom: &mut Dom, parent: NodeId, mut node: Node) -> NodeId {
    let id = dom.nodes.len() as NodeId;
    node.parent = Some(parent);
    dom.nodes.push(node);
    dom.nodes[parent as usize].children.push(id);
    id
}

fn stack_top_is(dom: &Dom, stack: &[NodeId], tag_name: &str) -> bool {
    let Some(&top) = stack.last() else {
        return false;
    };
    matches!(
        &dom.nodes[top as usize].kind,
        NodeKind::Element { tag, .. } if tag == tag_name
    )
}

// ─────────────────────────────────────────────────────────────────────
// DomElement — Copy handle implementing the selector matcher's Element trait
// ─────────────────────────────────────────────────────────────────────

/// Cheap (`Copy`) handle that pairs a [`NodeId`] with the [`Dom`]
/// arena. Implements [`crate::html_css::css::matcher::Element`] so the
/// CSS cascade matches selectors against real document nodes.
#[derive(Debug, Clone, Copy)]
pub struct DomElement<'a> {
    /// Backing arena.
    pub dom: &'a Dom,
    /// Node id (must point to an Element).
    pub id: NodeId,
}

impl<'a> DomElement<'a> {
    fn node(&self) -> &Node {
        &self.dom.nodes[self.id as usize]
    }

    fn elem(&self) -> (&str, &[(String, String)]) {
        match &self.node().kind {
            NodeKind::Element { tag, attrs } => (tag, attrs),
            _ => panic!("DomElement points to non-element node"),
        }
    }

    /// All attribute (name, value) pairs.
    pub fn attrs(&self) -> &[(String, String)] {
        self.elem().1
    }

    fn siblings(&self) -> SiblingInfo {
        self.dom.sibling_info(self.id)
    }

    /// Where this node is in `kids`, the child list of its parent, or
    /// `None` when that list does not contain it.
    fn child_index(&self, kids: &[NodeId]) -> Option<usize> {
        let pos = self.siblings().child_index as usize;
        (kids.get(pos) == Some(&self.id)).then_some(pos)
    }
}

impl<'a> Element for DomElement<'a> {
    fn local_name(&self) -> &str {
        self.elem().0
    }
    fn id(&self) -> Option<&str> {
        self.elem()
            .1
            .iter()
            .find(|(k, _)| k == "id")
            .map(|(_, v)| v.as_str())
    }
    fn has_class(&self, c: &str) -> bool {
        self.elem()
            .1
            .iter()
            .find(|(k, _)| k == "class")
            .map(|(_, v)| v.split_ascii_whitespace().any(|t| t == c))
            .unwrap_or(false)
    }
    fn attribute(&self, name: &str) -> Option<&str> {
        self.elem()
            .1
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
    fn has_attribute(&self, name: &str) -> bool {
        self.attribute(name).is_some()
    }
    fn parent(&self) -> Option<Self> {
        let p = self.node().parent?;
        // Skip past the synthetic Document root — selectors expect a
        // None parent at the html element so :root matches it.
        if matches!(self.dom.nodes[p as usize].kind, NodeKind::Document) {
            None
        } else {
            Some(DomElement {
                dom: self.dom,
                id: p,
            })
        }
    }
    fn prev_element_sibling(&self) -> Option<Self> {
        let p = self.node().parent?;
        let kids = &self.dom.nodes[p as usize].children;
        let pos = self.child_index(kids)?;
        for &kid in kids[..pos].iter().rev() {
            if matches!(self.dom.nodes[kid as usize].kind, NodeKind::Element { .. }) {
                return Some(DomElement {
                    dom: self.dom,
                    id: kid,
                });
            }
        }
        None
    }
    fn next_element_sibling(&self) -> Option<Self> {
        let p = self.node().parent?;
        let kids = &self.dom.nodes[p as usize].children;
        let pos = self.child_index(kids)?;
        for &kid in &kids[pos + 1..] {
            if matches!(self.dom.nodes[kid as usize].kind, NodeKind::Element { .. }) {
                return Some(DomElement {
                    dom: self.dom,
                    id: kid,
                });
            }
        }
        None
    }
    // The four counts below default, in the trait, to a walk along the
    // sibling list on every call; here each is read from the table.
    fn sibling_index(&self) -> usize {
        self.siblings().index as usize
    }
    fn sibling_count(&self) -> usize {
        self.siblings().count as usize
    }
    fn sibling_index_of_type(&self) -> usize {
        self.siblings().index_of_type as usize
    }
    fn sibling_count_of_type(&self) -> usize {
        self.siblings().count_of_type as usize
    }
    fn is_empty(&self) -> bool {
        // No element children and no non-whitespace text.
        for &kid in &self.node().children {
            match &self.dom.nodes[kid as usize].kind {
                NodeKind::Element { .. } => return false,
                NodeKind::Text(s) if !s.trim().is_empty() => return false,
                _ => {},
            }
        }
        true
    }
    fn first_element_child(&self) -> Option<Self> {
        for &kid in &self.node().children {
            if matches!(self.dom.nodes[kid as usize].kind, NodeKind::Element { .. }) {
                return Some(DomElement {
                    dom: self.dom,
                    id: kid,
                });
            }
        }
        None
    }
}

// Manual default implementation of element_children to inherit the
// trait's blanket version — the trait method does the right thing
// already.
impl<'a> DomElement<'a> {
    /// Iterator alias matching [`Element::element_children`].
    pub fn children_iter(&self) -> ElementChildren<DomElement<'a>> {
        Element::element_children(self)
    }
}

// ─────────────────────────────────────────────────────────────────────
// Tests
// ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "_tests/dom__tests.rs"]
mod tests;
