/// The outermost container wins: a quotation inside a quotation is one
/// quotation, and a caption inside it does not start another container.
#[test]
fn test_the_outermost_container_wins() {
    let page = McidScope::Page(0);
    let mcr = |mcid| StructChild::MarkedContentRef {
        mcid,
        page: 0,
        scope: page.clone(),
    };
    let mut inner_quote = StructElem::new(StructType::BlockQuote);
    inner_quote.add_child(mcr(1));
    let mut caption = StructElem::new(StructType::Caption);
    caption.add_child(mcr(2));
    let mut outer = StructElem::new(StructType::BlockQuote);
    outer.add_child(mcr(0));
    outer.add_child(StructChild::StructElem(Box::new(inner_quote)));
    outer.add_child(StructChild::StructElem(Box::new(caption)));
    let mut after = StructElem::new(StructType::BlockQuote);
    after.add_child(mcr(3));
    let mut root = StructElem::new(StructType::Document);
    root.add_child(StructChild::StructElem(Box::new(outer)));
    root.add_child(StructChild::StructElem(Box::new(after)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(root);

    let items = traverse_structure_tree_all_pages(&tree);
    let containers: Vec<_> = items[&0].iter().map(|c| c.container).collect();
    let first = containers[0].expect("in a container");
    assert_eq!(first.0, StructContainer::BlockQuote);
    assert_eq!(containers[1], Some(first));
    assert_eq!(containers[2], Some(first), "a caption inside a quotation stays in it");
    let second = containers[3].expect("the next quotation");
    assert_ne!(second.1, first.1, "a separate quotation is a separate container");
}

/// A heading's inline children keep its level; a footnote, figure,
/// table, list or caption nested in it starts content of its own.
#[test]
fn test_blocks_nested_in_a_heading_do_not_inherit_its_level() {
    let mut counter = 0;
    let h1 = InheritedContext::default().descend(&StructType::H1, &mut counter);
    assert_eq!(h1.heading_level, Some(1));
    for inline in [StructType::Span, StructType::Link, StructType::Reference] {
        assert_eq!(h1.descend(&inline, &mut counter).heading_level, Some(1));
    }
    for block in [
        StructType::Note,
        StructType::FENote,
        StructType::Figure,
        StructType::Table,
        StructType::L,
        StructType::Caption,
    ] {
        let ctx = h1.descend(&StructType::Reference, &mut counter);
        assert_eq!(ctx.descend(&block, &mut counter).heading_level, None, "{block:?}");
    }
}

use super::*;
use crate::structure::types::{StructChild, StructElem, StructType};

/// The layout context each run of a small tagged tree takes, by MCID.
fn layouts(root: StructElem) -> std::collections::HashMap<u32, InlineLayout> {
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(root);
    traverse_structure_tree_all_pages(&tree)[&0]
        .iter()
        .filter_map(|c| Some((c.mcid?, c.layout)))
        .collect()
}

fn mcr(mcid: u32) -> StructChild {
    StructChild::MarkedContentRef {
        mcid,
        page: 0,
        scope: McidScope::Page(0),
    }
}

fn elem(t: StructType, kids: Vec<StructChild>) -> StructChild {
    let mut e = StructElem::new(t);
    for k in kids {
        e.add_child(k);
    }
    StructChild::StructElem(Box::new(e))
}

fn root(kids: Vec<StructChild>) -> StructElem {
    let mut r = StructElem::new(StructType::Document);
    for k in kids {
        r.add_child(k);
    }
    r
}

#[test]
fn test_a_cells_own_border_and_padding_supersede_the_tables() {
    use crate::object::Object;
    let name = |n: &str| Object::Name(n.into());
    let mut td = StructElem::new(StructType::TD);
    td.attributes.insert("BorderStyle".into(), name("Hidden"));
    td.attributes.insert(
        "BackgroundColor".into(),
        Object::Array(vec![Object::Real(1.0), Object::Real(1.0), Object::Integer(0)]),
    );
    td.add_child(mcr(0));
    let mut other = StructElem::new(StructType::TD);
    other.add_child(mcr(1));
    let mut tr = StructElem::new(StructType::TR);
    tr.add_child(StructChild::StructElem(Box::new(td)));
    tr.add_child(StructChild::StructElem(Box::new(other)));
    let mut table = StructElem::new(StructType::Table);
    table
        .attributes
        .insert("TBorderStyle".into(), name("Solid"));
    table
        .attributes
        .insert("TPadding".into(), Object::Integer(3));
    table.add_child(StructChild::StructElem(Box::new(tr)));
    let l = layouts(root(vec![StructChild::StructElem(Box::new(table))]));
    let own = l[&0].cell_box.expect("a cell");
    assert_eq!(own.border, [Some(TableBorder::None); 4]);
    assert_eq!(own.padding, [Some(3.0); 4]);
    assert_eq!(own.background, Some([1.0, 1.0, 0.0]));
    assert_eq!(l[&1].cell_box.expect("a cell").border, [Some(TableBorder::Solid); 4]);
}

#[test]
fn test_only_an_inline_element_in_a_paragraph_is_inline_content() {
    let l = layouts(root(vec![
        elem(
            StructType::Sect,
            vec![
                elem(StructType::NonStruct, vec![mcr(0)]),
                elem(StructType::Span, vec![mcr(1)]),
            ],
        ),
        elem(StructType::P, vec![mcr(2), elem(StructType::Span, vec![mcr(3)])]),
    ]));
    assert!(!l[&0].inline_element, "a NonStruct is no inline element");
    assert!(!l[&1].inline_element, "a Span directly in a Sect is in no paragraph");
    assert!(!l[&2].inline_element && l[&3].inline_element);
}

#[test]
fn test_a_placed_element_is_a_region_and_decoration_and_quotes_are_scoped() {
    let mut span = StructElem::new(StructType::Span);
    span.attributes
        .insert("Placement".into(), crate::object::Object::Name("Block".into()));
    span.add_child(mcr(1));
    let mut div = StructElem::new(StructType::Div);
    div.attributes
        .insert("TextDecorationType".into(), crate::object::Object::Name("Underline".into()));
    div.add_child(mcr(4));
    div.add_child(elem(StructType::P, vec![mcr(5)]));
    let l = layouts(root(vec![
        elem(StructType::P, vec![mcr(0), StructChild::StructElem(Box::new(span))]),
        elem(
            StructType::P,
            vec![
                elem(StructType::Quote, vec![mcr(2)]),
                elem(StructType::Quote, vec![mcr(3)]),
            ],
        ),
        StructChild::StructElem(Box::new(div)),
        elem(
            StructType::Note,
            vec![
                elem(StructType::Lbl, vec![mcr(6)]),
                elem(
                    StructType::L,
                    vec![elem(
                        StructType::LI,
                        vec![elem(StructType::Lbl, vec![mcr(7)])],
                    )],
                ),
            ],
        ),
    ]));
    assert!(l[&0].placed_block.is_none() && l[&1].placed_block.is_some());
    assert!(l[&2].quote.is_some() && l[&3].quote.is_some() && l[&2].quote != l[&3].quote);
    use super::super::layout_attributes::TextDecoration;
    assert_eq!(l[&4].decoration, TextDecoration::Underline, "the Div's own content");
    assert_eq!(l[&5].decoration, TextDecoration::None, "a nested paragraph");
    assert!(l[&6].note_label, "the note's own label");
    assert!(!l[&7].note_label, "a list bullet inside the note");
}

#[test]
fn test_simple_traversal() {
    // Create a simple structure tree:
    // Document
    //   ├─ P (MCID=0, page=0)
    //   └─ P (MCID=1, page=0)
    let mut root = StructElem::new(StructType::Document);

    let mut p1 = StructElem::new(StructType::P);
    p1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut p2 = StructElem::new(StructType::P);
    p2.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    root.add_child(StructChild::StructElem(Box::new(p1)));
    root.add_child(StructChild::StructElem(Box::new(p2)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    // Extract reading order
    let order = extract_reading_order(&struct_tree, 0).unwrap();
    assert_eq!(order, vec![0, 1]);
}

#[test]
fn test_page_filtering() {
    // Create structure with content on different pages
    let mut root = StructElem::new(StructType::Document);

    let mut p1 = StructElem::new(StructType::P);
    p1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut p2 = StructElem::new(StructType::P);
    p2.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });

    root.add_child(StructChild::StructElem(Box::new(p1)));
    root.add_child(StructChild::StructElem(Box::new(p2)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    // Extract page 0 - should only get MCID 0
    let order_page_0 = extract_reading_order(&struct_tree, 0).unwrap();
    assert_eq!(order_page_0, vec![0]);

    // Extract page 1 - should only get MCID 1
    let order_page_1 = extract_reading_order(&struct_tree, 1).unwrap();
    assert_eq!(order_page_1, vec![1]);
}

#[test]
fn test_nested_structure() {
    // Create nested structure:
    // Document
    //   └─ Sect
    //       ├─ H1 (MCID=0)
    //       └─ P (MCID=1)
    let mut root = StructElem::new(StructType::Document);

    let mut sect = StructElem::new(StructType::Sect);

    let mut h1 = StructElem::new(StructType::H1);
    h1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut p = StructElem::new(StructType::P);
    p.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    sect.add_child(StructChild::StructElem(Box::new(h1)));
    sect.add_child(StructChild::StructElem(Box::new(p)));

    root.add_child(StructChild::StructElem(Box::new(sect)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    // Should traverse in order: H1 (MCID 0), then P (MCID 1)
    let order = extract_reading_order(&struct_tree, 0).unwrap();
    assert_eq!(order, vec![0, 1]);
}

#[test]
fn test_word_break_elements() {
    // Create structure with WB (word break) elements for CJK text:
    // P
    //   ├─ Span (MCID=0) - "你好"
    //   ├─ WB             - word boundary marker
    //   └─ Span (MCID=1) - "世界"
    let mut root = StructElem::new(StructType::P);

    let mut span1 = StructElem::new(StructType::Span);
    span1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let wb = StructElem::new(StructType::WB);

    let mut span2 = StructElem::new(StructType::Span);
    span2.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    root.add_child(StructChild::StructElem(Box::new(span1)));
    root.add_child(StructChild::StructElem(Box::new(wb)));
    root.add_child(StructChild::StructElem(Box::new(span2)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    // traverse_structure_tree should include the word break marker
    let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
    assert_eq!(ordered.len(), 3); // MCID 0, WB, MCID 1
    assert_eq!(ordered[0].mcid, Some(0));
    assert!(!ordered[0].is_word_break);
    assert_eq!(ordered[1].mcid, None); // WB has no MCID
    assert!(ordered[1].is_word_break);
    assert_eq!(ordered[2].mcid, Some(1));
    assert!(!ordered[2].is_word_break);

    // extract_reading_order should filter out WB markers
    let mcids = extract_reading_order(&struct_tree, 0).unwrap();
    assert_eq!(mcids, vec![0, 1]); // Only MCIDs, no WB
}

#[test]
fn test_empty_tree() {
    let struct_tree = StructTreeRoot::new();
    let order = extract_reading_order(&struct_tree, 0).unwrap();
    assert!(order.is_empty());
}

#[test]
fn test_empty_page() {
    let mut root = StructElem::new(StructType::Document);
    let mut p = StructElem::new(StructType::P);
    p.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    root.add_child(StructChild::StructElem(Box::new(p)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    // Page 5 has no content
    let order = extract_reading_order(&struct_tree, 5).unwrap();
    assert!(order.is_empty());
}

#[test]
fn test_nested_heading_propagates_is_heading_to_inner_mcr() {
    // Word365 / docling pattern: H1 wraps Span which holds the actual MCR.
    // The MCR must inherit is_heading from its H1 ancestor, not from
    // the immediate Span parent (Span.is_heading() == false).
    // Reproduces an earlier report word365_structure regression.
    let mut h1 = StructElem::new(StructType::H1);
    let mut span = StructElem::new(StructType::Span);
    span.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    h1.add_child(StructChild::StructElem(Box::new(span)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(h1);

    let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
    let heading_mcrs: Vec<_> = ordered.iter().filter(|c| c.is_heading).collect();
    assert_eq!(
        heading_mcrs.len(),
        1,
        "H1 → Span → MCR must propagate is_heading=true to the inner MCR"
    );
    assert_eq!(heading_mcrs[0].mcid, Some(0));
    // Same expectation from the all-pages traversal used by markdown.
    let by_page = traverse_structure_tree_all_pages(&struct_tree);
    let heading_mcrs_all: Vec<_> = by_page
        .get(&0)
        .unwrap()
        .iter()
        .filter(|c| c.is_heading)
        .collect();
    assert_eq!(heading_mcrs_all.len(), 1);
}

#[test]
fn test_nested_li_lbody_keeps_list_context() {
    // word365 / pdfa pattern: LI → LBody → MCR. LBody is the list-item
    // body and must be tagged as such; LI ancestry must be discoverable
    // when emitting markdown bullets.
    let mut li = StructElem::new(StructType::LI);
    let mut lbody = StructElem::new(StructType::LBody);
    lbody.add_child(StructChild::MarkedContentRef {
        mcid: 7,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    li.add_child(StructChild::StructElem(Box::new(lbody)));
    let mut l = StructElem::new(StructType::L);
    l.add_child(StructChild::StructElem(Box::new(li)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(l);

    let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
    let li_mcrs: Vec<_> = ordered
        .iter()
        .filter(|c| matches!(c.list_role, Some(crate::structure::ListRole::LBody)))
        .collect();
    assert_eq!(li_mcrs.len(), 1, "LI → LBody → MCR must carry list_role=LBody on the inner MCR");
}

/// A grouping element under a heading is judged by what it holds: with
/// a paragraph in it, its content is its own; with only the heading's
/// runs, the heading's level passes on.
#[test]
fn test_a_grouping_element_in_a_heading_is_judged_by_its_children() {
    let level_of = |group: StructType, child: StructType| {
        let mut head = StructElem::new(StructType::H1);
        let mut grouping = StructElem::new(group);
        let mut inner = StructElem::new(child);
        inner.add_child(StructChild::MarkedContentRef {
            mcid: 7,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        grouping.add_child(StructChild::StructElem(Box::new(inner)));
        head.add_child(StructChild::StructElem(Box::new(grouping)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(head);
        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        ordered
            .iter()
            .find(|c| c.mcid == Some(7))
            .unwrap()
            .heading_level
    };
    assert_eq!(level_of(StructType::Div, StructType::P), None);
    assert_eq!(level_of(StructType::Sect, StructType::P), None);
    assert_eq!(level_of(StructType::Div, StructType::Span), Some(1));
    assert_eq!(level_of(StructType::Sect, StructType::Span), Some(1));
}

/// A grouping element in a heading is judged by what stands under it,
/// looking through nested grouping elements: a section in a section
/// holding only the heading's runs passes the level, one holding a
/// paragraph does not; code, a reference and an unmapped custom type
/// stay in the heading's text; a grouping chain past the depth cap keeps
/// no level.
#[test]
fn test_a_grouping_element_in_a_heading_is_judged_through_nested_groups() {
    let level_under = |path: &[StructType]| {
        let mut inner = StructElem::new(path[path.len() - 1].clone());
        inner.add_child(StructChild::MarkedContentRef {
            mcid: 7,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        for t in path[..path.len() - 1].iter().rev() {
            let mut outer = StructElem::new(t.clone());
            outer.add_child(StructChild::StructElem(Box::new(inner)));
            inner = outer;
        }
        let mut head = StructElem::new(StructType::H1);
        head.add_child(StructChild::StructElem(Box::new(inner)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(head);
        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        ordered
            .iter()
            .find(|c| c.mcid == Some(7))
            .unwrap()
            .heading_level
    };
    use StructType::{Code, Custom, Div, Reference, Sect, Span, P};
    assert_eq!(level_under(&[Sect, Sect, Span]), Some(1));
    assert_eq!(level_under(&[Sect, Div, Span]), Some(1));
    assert_eq!(level_under(&[Sect, Sect, P]), None);
    assert_eq!(level_under(&[Sect, Code]), Some(1));
    assert_eq!(level_under(&[Sect, Reference]), Some(1));
    assert_eq!(level_under(&[Sect, Custom("Marker".into())]), Some(1));
    let mut deep = vec![Sect; 40];
    deep.push(Span);
    assert_eq!(level_under(&deep), None);
}

/// D8b coverage — every standard heading level (H1..H6) propagates
/// to a deeply nested MCR. Parametrised over all six levels in the
/// same test to keep the lock-in compact.
#[test]
fn test_nested_heading_propagates_for_h1_through_h6() {
    let levels = [
        (StructType::H1, 1u8),
        (StructType::H2, 2),
        (StructType::H3, 3),
        (StructType::H4, 4),
        (StructType::H5, 5),
        (StructType::H6, 6),
    ];
    for (h_type, expected_level) in levels {
        // H? → Sect → Span → MCR (3-level nesting, reflects the
        // worst-case shape seen in word365_structure-class fixtures).
        let mut head = StructElem::new(h_type.clone());
        let mut sect = StructElem::new(StructType::Sect);
        let mut span = StructElem::new(StructType::Span);
        span.add_child(StructChild::MarkedContentRef {
            mcid: 42,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
        sect.add_child(StructChild::StructElem(Box::new(span)));
        head.add_child(StructChild::StructElem(Box::new(sect)));
        let mut tree = StructTreeRoot::new();
        tree.add_root_element(head);

        let ordered = traverse_structure_tree(&tree, 0).unwrap();
        let item = ordered.iter().find(|c| c.mcid == Some(42)).unwrap();
        assert!(
            item.is_heading,
            "H{} → Sect → Span → MCR must carry is_heading=true",
            expected_level
        );
        assert_eq!(
            item.heading_level,
            Some(expected_level),
            "H{} ancestor must propagate heading_level={}",
            expected_level,
            expected_level
        );
    }
}

/// D8b coverage — generic /H without an explicit level reports
/// heading_level=Some(1) (the only sensible default per spec
/// §14.8.4.2 when no surrounding heading exists).
#[test]
fn test_generic_h_without_level_defaults_to_h1() {
    let mut h = StructElem::new(StructType::H);
    let mut span = StructElem::new(StructType::Span);
    span.add_child(StructChild::MarkedContentRef {
        mcid: 9,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    h.add_child(StructChild::StructElem(Box::new(span)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(h);
    let ordered = traverse_structure_tree(&tree, 0).unwrap();
    let item = ordered.iter().find(|c| c.mcid == Some(9)).unwrap();
    assert!(item.is_heading);
    assert_eq!(item.heading_level, Some(1));
}

/// D8b negative case — adjacent heading and body MCRs at the same
/// nesting level must keep their respective roles. A bug that
/// "leaked" heading flag from a prior sibling into the next would
/// flip every body paragraph after a heading into a heading.
#[test]
fn test_heading_role_does_not_bleed_into_following_paragraph() {
    let mut doc = StructElem::new(StructType::Document);
    let mut h1 = StructElem::new(StructType::H1);
    h1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut p = StructElem::new(StructType::P);
    p.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    doc.add_child(StructChild::StructElem(Box::new(h1)));
    doc.add_child(StructChild::StructElem(Box::new(p)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(doc);

    let ordered = traverse_structure_tree(&tree, 0).unwrap();
    let h_item = ordered.iter().find(|c| c.mcid == Some(0)).unwrap();
    let p_item = ordered.iter().find(|c| c.mcid == Some(1)).unwrap();
    assert!(h_item.is_heading);
    assert!(!p_item.is_heading, "sibling P must not inherit H1's flag");
    assert_eq!(p_item.heading_level, None);
}

/// D8b coverage — list role variants on direct MCRs (LI carrying
/// its own MCR without LBody/Lbl wrappers) and LBody siblings
/// inside one LI.
#[test]
fn test_list_numbering_names_follow_table_347() {
    assert_eq!(ListNumbering::from_name("Decimal"), Some(ListNumbering::Decimal));
    assert_eq!(ListNumbering::from_name("None"), Some(ListNumbering::None));
    assert_eq!(ListNumbering::from_name("Bogus"), None);
    assert!(ListNumbering::UpperRoman.is_ordered() && !ListNumbering::Disc.is_ordered());
    assert!(!ListNumbering::None.is_ordered());
    assert_eq!(ListNumbering::LowerAlpha.html_type(), Some("a"));
    assert_eq!(ListNumbering::Decimal.html_type(), None);
}

/// Only an `LI`'s own `Lbl` is a list label: one inside the item's body
/// (a note's number, a contents entry's page) labels its own element.
#[test]
fn test_only_an_items_own_label_is_a_list_label() {
    let mut counter = 0;
    let item = InheritedContext::default()
        .descend(&StructType::L, &mut counter)
        .descend(&StructType::LI, &mut counter);
    assert_eq!(item.descend(&StructType::Lbl, &mut counter).list_role, Some(ListRole::Lbl));
    let body = item.descend(&StructType::LBody, &mut counter);
    let note_label = body
        .descend(&StructType::Note, &mut counter)
        .descend(&StructType::Lbl, &mut counter);
    assert_eq!(note_label.list_role, Some(ListRole::LBody), "a note's label in the body");
    // A list nested in the body stays body text; its items' labels are
    // labels again.
    let nested = body
        .descend(&StructType::L, &mut counter)
        .descend(&StructType::LI, &mut counter)
        .descend(&StructType::Lbl, &mut counter);
    assert_eq!(nested.list_role, Some(ListRole::Lbl));
    // A list whose producer left out the `LI`: its labels are labels.
    let bare = InheritedContext::default()
        .descend(&StructType::L, &mut counter)
        .descend(&StructType::Lbl, &mut counter);
    assert_eq!(bare.list_role, Some(ListRole::Lbl));
}

/// A list's `/ListNumbering` reaches its items; a list nested in it
/// declares its own or none.
#[test]
fn test_a_list_passes_its_numbering_to_its_items_only() {
    let mut counter = 0;
    let mut list = StructElem::new(StructType::L);
    list.attributes
        .insert("ListNumbering".into(), crate::object::Object::Name("UpperRoman".into()));
    let in_list = InheritedContext::default().descend_into(&list, &mut counter);
    let item = in_list.descend(&StructType::LI, &mut counter);
    assert_eq!(item.list_numbering, Some(ListNumbering::UpperRoman));
    let nested = item.descend_into(&StructElem::new(StructType::L), &mut counter);
    assert_eq!(nested.list_numbering, None, "the nested list declares none");
}

#[test]
fn test_list_role_variants() {
    // Tree:
    // L
    //   ├─ LI (mcid=0, direct)         → role = LI
    //   └─ LI
    //        ├─ Lbl  (mcid=1)          → role = Lbl
    //        └─ LBody (mcid=2)         → role = LBody
    let mut l = StructElem::new(StructType::L);
    let mut li_a = StructElem::new(StructType::LI);
    li_a.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut li_b = StructElem::new(StructType::LI);
    let mut lbl = StructElem::new(StructType::Lbl);
    lbl.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut lbody = StructElem::new(StructType::LBody);
    lbody.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    li_b.add_child(StructChild::StructElem(Box::new(lbl)));
    li_b.add_child(StructChild::StructElem(Box::new(lbody)));
    l.add_child(StructChild::StructElem(Box::new(li_a)));
    l.add_child(StructChild::StructElem(Box::new(li_b)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(l);

    let ordered = traverse_structure_tree(&tree, 0).unwrap();
    let m0 = ordered.iter().find(|c| c.mcid == Some(0)).unwrap();
    let m1 = ordered.iter().find(|c| c.mcid == Some(1)).unwrap();
    let m2 = ordered.iter().find(|c| c.mcid == Some(2)).unwrap();
    assert!(matches!(m0.list_role, Some(ListRole::LI)));
    assert!(matches!(m1.list_role, Some(ListRole::Lbl)));
    assert!(matches!(m2.list_role, Some(ListRole::LBody)));
    // None of the list MCRs are headings.
    assert!(!m0.is_heading && !m1.is_heading && !m2.is_heading);
}

/// D5 coverage at the traversal layer — block_id must increment
/// across sibling block elements but stay constant inside one
/// block, even when the block contains multiple Span children.
#[test]
fn test_block_id_groups_within_block_and_changes_across() {
    let mut doc = StructElem::new(StructType::Document);
    let mut p1 = StructElem::new(StructType::P);
    let mut span_a = StructElem::new(StructType::Span);
    span_a.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut span_b = StructElem::new(StructType::Span);
    span_b.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    p1.add_child(StructChild::StructElem(Box::new(span_a)));
    p1.add_child(StructChild::StructElem(Box::new(span_b)));
    let mut p2 = StructElem::new(StructType::P);
    p2.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    doc.add_child(StructChild::StructElem(Box::new(p1)));
    doc.add_child(StructChild::StructElem(Box::new(p2)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(doc);

    let ordered = traverse_structure_tree(&tree, 0).unwrap();
    let m0 = ordered.iter().find(|c| c.mcid == Some(0)).unwrap();
    let m1 = ordered.iter().find(|c| c.mcid == Some(1)).unwrap();
    let m2 = ordered.iter().find(|c| c.mcid == Some(2)).unwrap();
    assert_eq!(m0.block_id, m1.block_id, "two MCRs inside the same /P must share block_id");
    assert_ne!(
        m0.block_id, m2.block_id,
        "MCRs in different /P elements must have different block_id"
    );
    assert!(m0.block_id > 0, "block_id should be positive once any block is entered");
}

/// D5 coverage — Span elements at the root (no enclosing block)
/// keep block_id=0 so the converter's "Some, Some, equal" check
/// stays well-defined.
#[test]
fn test_root_span_has_block_id_zero() {
    let mut span = StructElem::new(StructType::Span);
    span.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);
    let ordered = traverse_structure_tree(&tree, 0).unwrap();
    assert_eq!(ordered[0].block_id, 0);
}

#[test]
fn test_object_ref_skipped() {
    let mut root = StructElem::new(StructType::Document);
    root.add_child(StructChild::ObjectRef(42, 0));
    root.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let order = extract_reading_order(&struct_tree, 0).unwrap();
    assert_eq!(order, vec![0]);
}

#[test]
fn test_traverse_all_pages() {
    let mut root = StructElem::new(StructType::Document);

    let mut p1 = StructElem::new(StructType::P);
    p1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut p2 = StructElem::new(StructType::P);
    p2.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });

    let mut p3 = StructElem::new(StructType::P);
    p3.add_child(StructChild::MarkedContentRef {
        mcid: 2,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    root.add_child(StructChild::StructElem(Box::new(p1)));
    root.add_child(StructChild::StructElem(Box::new(p2)));
    root.add_child(StructChild::StructElem(Box::new(p3)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let all_pages = traverse_structure_tree_all_pages(&struct_tree);
    assert_eq!(all_pages.len(), 2); // pages 0 and 1
    assert_eq!(all_pages[&0].len(), 2); // MCIDs 0 and 2
    assert_eq!(all_pages[&1].len(), 1); // MCID 1
}

#[test]
fn test_actual_text_descendants_recorded_for_assembler_suppression() {
    // The per-page traversal continues to record descendant MCIDs
    // when their ancestor carries /ActualText. The replacement
    // itself is resolved separately via `build_actualtext_index`
    // (so multi-page emit-once stays consistent across paths). The
    // assembler then suppresses the descendant MCID and emits the
    // replacement at the anchor's position.
    let mut root = StructElem::new(StructType::Document);
    let mut elem = StructElem::new(StructType::Span);
    elem.actual_text = Some("Replacement text".to_string());
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    root.add_child(StructChild::StructElem(Box::new(elem)));
    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
    // Descendant MCID still present and uncoated; assembler drops
    // it via covered_mcids from the index.
    assert_eq!(ordered.len(), 1);
    assert_eq!(ordered[0].mcid, Some(0));
    assert_eq!(ordered[0].actual_text, None);

    // The replacement is resolved separately.
    let idx = build_actualtext_index(&struct_tree);
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 0)));
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(0), 0))
            .map(|s| &**s),
        Some("Replacement text")
    );
}

#[test]
fn test_actual_text_wrong_page() {
    let mut root = StructElem::new(StructType::Document);

    let mut elem = StructElem::new(StructType::Span);
    elem.actual_text = Some("Replacement".to_string());
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });

    root.add_child(StructChild::StructElem(Box::new(elem)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    // Page 0 has no descendant MCID, so per-page traversal returns
    // empty. The index records the (page-1, MCID-0) coverage.
    let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
    assert!(ordered.is_empty());
    let idx = build_actualtext_index(&struct_tree);
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(1), 0)));
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(1), 0))
            .map(|s| &**s),
        Some("Replacement")
    );
}

#[test]
fn test_heading_and_block_flags() {
    let mut root = StructElem::new(StructType::Document);

    let mut h1 = StructElem::new(StructType::H1);
    h1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut span = StructElem::new(StructType::Span);
    span.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    root.add_child(StructChild::StructElem(Box::new(h1)));
    root.add_child(StructChild::StructElem(Box::new(span)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let ordered = traverse_structure_tree(&struct_tree, 0).unwrap();
    assert_eq!(ordered.len(), 2);
    assert!(ordered[0].is_heading);
    assert!(ordered[0].is_block);
    assert!(!ordered[1].is_heading);
    assert!(!ordered[1].is_block);
}

#[test]
fn test_collect_pages() {
    let mut elem = StructElem::new(StructType::Document);
    elem.page = Some(0);

    let mut child = StructElem::new(StructType::P);
    child.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });
    child.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 2,
        scope: crate::structure::McidScope::Page(2),
    });

    elem.add_child(StructChild::StructElem(Box::new(child)));

    let pages = collect_pages(&elem);
    assert_eq!(pages, vec![0, 1, 2]);
}

#[test]
fn test_traverse_all_pages_with_actual_text_does_not_repeat_per_page() {
    // Per the multi-page emit-once rule (PDF spec §14.9.4 positions
    // ActualText as a region replacement, not a per-page
    // repetition), the per-page traversal no longer carries
    // actual_text — instead it surfaces every descendant MCID so
    // the assembler can suppress them. The index records ONE
    // emission with first_page = 0.
    let mut root = StructElem::new(StructType::Document);
    let mut elem = StructElem::new(StructType::Span);
    elem.actual_text = Some("Hello".to_string());
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    elem.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });
    root.add_child(StructChild::StructElem(Box::new(elem)));
    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let all_pages = traverse_structure_tree_all_pages(&struct_tree);
    assert!(all_pages.contains_key(&0));
    assert!(all_pages.contains_key(&1));
    // Descendant MCIDs surface on their own page, with no
    // actual_text on the OrderedContent itself.
    #[expect(clippy::iter_over_hash_type, reason = "asserts on every entry")]
    for items in all_pages.values() {
        for item in items {
            assert!(item.actual_text.is_none());
        }
    }
    let idx = build_actualtext_index(&struct_tree);
    // The bearing element covers both pages; first page wins for
    // emission, the second is suppress-only.
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 0)));
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(1), 1)));
    assert!(idx
        .mcid_to_actual_text
        .contains_key(&(crate::structure::McidScope::Page(0), 0)));
    assert!(idx
        .suppress_only
        .contains(&(crate::structure::McidScope::Page(1), 1)));
}

#[test]
fn test_traverse_all_pages_word_break_with_children() {
    let mut root = StructElem::new(StructType::P);

    let mut wb = StructElem::new(StructType::WB);
    let mut child = StructElem::new(StructType::Span);
    child.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    wb.add_child(StructChild::StructElem(Box::new(child)));

    root.add_child(StructChild::StructElem(Box::new(wb)));

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let all_pages = traverse_structure_tree_all_pages(&struct_tree);
    let page0 = &all_pages[&0];
    // Should have word break marker and the child's MCID
    assert!(page0.iter().any(|c| c.is_word_break));
    assert!(page0.iter().any(|c| c.mcid == Some(0)));
}

#[test]
fn test_traverse_all_pages_object_ref() {
    let mut root = StructElem::new(StructType::Document);
    root.add_child(StructChild::ObjectRef(99, 0));
    root.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut struct_tree = StructTreeRoot::new();
    struct_tree.add_root_element(root);

    let all_pages = traverse_structure_tree_all_pages(&struct_tree);
    assert_eq!(all_pages[&0].len(), 1);
    assert_eq!(all_pages[&0][0].mcid, Some(0));
}

#[test]
fn test_has_content_on_page_deep() {
    let mut root = StructElem::new(StructType::Document);
    let mut sect = StructElem::new(StructType::Sect);
    let mut p = StructElem::new(StructType::P);
    p.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 3,
        scope: crate::structure::McidScope::Page(3),
    });
    sect.add_child(StructChild::StructElem(Box::new(p)));
    root.add_child(StructChild::StructElem(Box::new(sect)));

    assert!(has_content_on_page(&root, 3));
    assert!(!has_content_on_page(&root, 0));
}

// === ActualTextIndex builder tests ===
//
// The builder satisfies these invariants per ISO 32000-1:2008 §14.9.4:
//   - Every (page, MCID) under an ActualText-bearing element is recorded
//     in `covered_mcids`.
//   - The bearing element's first page (min pre-order page of any
//     descendant MCR) is the emission page; that page's (page, mcid)
//     pairs land in `mcid_to_actual_text` with the innermost active
//     replacement.
//   - Pairs on non-first pages land in `suppress_only` to suppress
//     raw glyphs without re-emitting (emit-once across pages).
//   - When ActualText scopes nest, the inner replacement wins for
//     `(page, mcid)` keys the inner scope covers (recorded under
//     the inner scope's text in `mcid_to_actual_text`).

#[test]
fn test_actualtext_index_simple_single_mcid() {
    // Span /ActualText "fi" /K 0 on page 0.
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("fi".to_string());
    span.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);

    let idx = build_actualtext_index(&tree);
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 0)));
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(0), 0))
            .map(|s| &**s),
        Some("fi")
    );
    assert!(idx.suppress_only.is_empty());
}

#[test]
fn test_actualtext_index_nested_inner_wins() {
    // Outer Span /ActualText "outer" wrapping inner Span /ActualText
    // "inner" wrapping MCID 5. Inner replacement must win for MCID 5.
    let mut inner = StructElem::new(StructType::Span);
    inner.actual_text = Some("inner".to_string());
    inner.add_child(StructChild::MarkedContentRef {
        mcid: 5,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut outer = StructElem::new(StructType::Span);
    outer.actual_text = Some("outer".to_string());
    outer.add_child(StructChild::StructElem(Box::new(inner)));

    let mut tree = StructTreeRoot::new();
    tree.add_root_element(outer);

    let idx = build_actualtext_index(&tree);
    // The leaf MCID is covered by the INNER text (inner-wins).
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(0), 5))
            .map(|s| &**s),
        Some("inner")
    );
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 5)));
}

#[test]
fn test_actualtext_index_nested_outer_sibling_with_inner_subtree() {
    // CRITICAL-1 shape:
    //   Outer Span /ActualText "O" /K [Inner /K 0, MCID 1]
    //   Inner Span /ActualText "I" /K 0
    // Expected: (page 0, MCID 0) → "I"; (page 0, MCID 1) → "O".
    // Both are covered; both must emit (the outer is NOT shadowed
    // even though the inner exists, because MCID 1 belongs to the
    // outer scope only).
    let mut inner = StructElem::new(StructType::Span);
    inner.actual_text = Some("I".to_string());
    inner.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut outer = StructElem::new(StructType::Span);
    outer.actual_text = Some("O".to_string());
    outer.add_child(StructChild::StructElem(Box::new(inner)));
    outer.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });

    let mut tree = StructTreeRoot::new();
    tree.add_root_element(outer);
    let idx = build_actualtext_index(&tree);

    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(0), 0))
            .map(|s| &**s),
        Some("I")
    );
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(0), 1))
            .map(|s| &**s),
        Some("O")
    );
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 0)));
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 1)));
}

#[test]
fn test_actualtext_index_multi_page_first_page_emits_others_suppress() {
    // /H1 /ActualText "Heading X" covering MCIDs on pages 0 AND 1.
    // The bearing element's first descendant in pre-order sits on
    // page 1 first, then page 0 — the first descendant wins (page 1).
    let mut h1 = StructElem::new(StructType::H1);
    h1.actual_text = Some("Heading X".to_string());
    h1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });
    h1.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(h1);
    let idx = build_actualtext_index(&tree);
    // Both descendant pairs are covered.
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(1), 0)));
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 1)));
    // The first MCR in pre-order is (page 1, MCID 0): that page
    // wins for emission.
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(1), 0))
            .map(|s| &**s),
        Some("Heading X")
    );
    // The other-page MCR is suppress-only.
    assert!(idx
        .suppress_only
        .contains(&(crate::structure::McidScope::Page(0), 1)));
    assert!(!idx
        .mcid_to_actual_text
        .contains_key(&(crate::structure::McidScope::Page(0), 1)));
}

#[test]
fn test_actualtext_index_multi_mcid_subtree() {
    // Span /ActualText "expanded" /K [7 8 9]. All three MCIDs
    // suppressed; all three share the same replacement on page 0.
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("expanded".to_string());
    for m in [7, 8, 9] {
        span.add_child(StructChild::MarkedContentRef {
            mcid: m,
            page: 0,
            scope: crate::structure::McidScope::Page(0),
        });
    }
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);
    let idx = build_actualtext_index(&tree);
    for m in [7, 8, 9] {
        assert!(idx
            .covered_mcids
            .contains(&(crate::structure::McidScope::Page(0), m)));
        assert_eq!(
            idx.mcid_to_actual_text
                .get(&(crate::structure::McidScope::Page(0), m))
                .map(|s| &**s),
            Some("expanded")
        );
    }
}

#[test]
fn test_actualtext_index_no_actualtext_yields_empty() {
    // A plain tree with no /ActualText anywhere builds an empty index.
    let mut p = StructElem::new(StructType::P);
    p.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(p);
    let idx = build_actualtext_index(&tree);
    assert!(idx.is_empty());
    assert!(idx.mcid_to_actual_text.is_empty());
    assert!(idx.covered_mcids.is_empty());
}

#[test]
fn test_actualtext_index_empty_actualtext_is_ignored() {
    // An empty /ActualText string MUST be ignored: a producer that
    // wrote it likely means "no replacement".
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some(String::new());
    span.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);
    let idx = build_actualtext_index(&tree);
    assert!(idx.is_empty());
}

#[test]
fn test_actualtext_index_no_descendant_mcid_drops_scope() {
    // /ActualText with no descendant MCID has nothing to attach
    // to and contributes no entries.
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("ghost".to_string());
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);
    let idx = build_actualtext_index(&tree);
    assert!(idx.is_empty());
}

#[test]
fn test_actualtext_index_figure_with_actualtext() {
    // Figure /ActualText "logo text". Same shape as a Span.
    let mut fig = StructElem::new(StructType::Figure);
    fig.actual_text = Some("logo text".to_string());
    fig.add_child(StructChild::MarkedContentRef {
        mcid: 4,
        page: 2,
        scope: crate::structure::McidScope::Page(2),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(fig);
    let idx = build_actualtext_index(&tree);
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(2), 4))
            .map(|s| &**s),
        Some("logo text")
    );
}

#[test]
fn test_actualtext_index_cross_page_mcid_collision() {
    // CRITICAL-2 shape: page 0 has /H1 /ActualText "Heading" /K MCID 0
    // (covered); page 1 has a plain /P /K MCID 0 (NOT covered).
    // The (page, mcid) keying must keep them independent.
    let mut h1 = StructElem::new(StructType::H1);
    h1.actual_text = Some("Heading".to_string());
    h1.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    let mut p = StructElem::new(StructType::P);
    p.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });

    let mut doc = StructElem::new(StructType::Document);
    doc.add_child(StructChild::StructElem(Box::new(h1)));
    doc.add_child(StructChild::StructElem(Box::new(p)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(doc);

    let idx = build_actualtext_index(&tree);
    assert!(idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 0)));
    // Page-1 MCID 0 is NOT covered: it belongs to a plain /P with
    // no /ActualText.
    assert!(!idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(1), 0)));
    assert!(!idx
        .suppress_only
        .contains(&(crate::structure::McidScope::Page(1), 0)));
    assert_eq!(
        idx.mcid_to_actual_text
            .get(&(crate::structure::McidScope::Page(0), 0))
            .map(|s| &**s),
        Some("Heading")
    );
}

// ============================================================================
// McidScope (ISO 32000-1:2008 §14.7.4.3) — per-content-stream MCID namespaces.
//
// The earlier `(page, mcid)` keying silently merged MCIDs that
// came from distinct content streams on the same page. Per spec,
// page content / Form XObject content / Tiling Pattern content
// each define their own MCID namespace. These tests lock in that
// the builder keeps them apart.
// ============================================================================

/// The canonical bug shape: two Form XObjects on the same page,
/// both emitting MCID 0, each wrapped by an ActualText-bearing
/// StructElem. The pre-fix `(page, mcid)` keying would have
/// collapsed them onto `(0, 0) → "Y"` (last-writer-wins). The
/// fix keys by `(McidScope::Form(form_ref), mcid)` and keeps
/// both replacements distinct.
#[test]
fn two_forms_with_same_mcid_on_same_page_do_not_collide() {
    let form_a = crate::object::ObjectRef::new(100, 0);
    let form_b = crate::object::ObjectRef::new(101, 0);

    let mut span_a = StructElem::new(StructType::Span);
    span_a.actual_text = Some("X".to_string());
    span_a.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Form(form_a),
    });

    let mut span_b = StructElem::new(StructType::Span);
    span_b.actual_text = Some("Y".to_string());
    span_b.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Form(form_b),
    });

    let mut doc = StructElem::new(StructType::Document);
    doc.add_child(StructChild::StructElem(Box::new(span_a)));
    doc.add_child(StructChild::StructElem(Box::new(span_b)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(doc);

    let idx = build_actualtext_index(&tree);

    // Both keys present.
    let key_a = (crate::structure::McidScope::Form(form_a), 0);
    let key_b = (crate::structure::McidScope::Form(form_b), 0);
    assert!(idx.covered_mcids.contains(&key_a));
    assert!(idx.covered_mcids.contains(&key_b));

    // Each form's replacement preserved — pre-fix, the second
    // overwrote the first.
    assert_eq!(idx.mcid_to_actual_text.get(&key_a).map(|s| &**s), Some("X"));
    assert_eq!(idx.mcid_to_actual_text.get(&key_b).map(|s| &**s), Some("Y"));
}

/// Form-scoped MCID lookup uses `McidScope::Form` regardless of
/// the page number recorded on the MCR (`/Pg`) — the form's
/// content stream is the namespace.
#[test]
fn actualtext_with_stm_form_resolves_to_form_scope() {
    let form_ref = crate::object::ObjectRef::new(42, 0);
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("alt".to_string());
    span.add_child(StructChild::MarkedContentRef {
        mcid: 3,
        page: 0,
        scope: crate::structure::McidScope::Form(form_ref),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);

    let idx = build_actualtext_index(&tree);
    let key = (crate::structure::McidScope::Form(form_ref), 3);
    assert!(idx.covered_mcids.contains(&key));
    assert_eq!(idx.mcid_to_actual_text.get(&key).map(|s| &**s), Some("alt"));
    // Page-scoped lookup with the same MCID MUST miss — the keys
    // are different namespaces.
    assert!(!idx
        .covered_mcids
        .contains(&(crate::structure::McidScope::Page(0), 3)));
}

/// Same as above but for Tiling Patterns (§8.7.3.3 + §14.7.4.3).
#[test]
fn actualtext_with_stm_pattern_resolves_to_pattern_scope() {
    let pattern_ref = crate::object::ObjectRef::new(7, 0);
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("dec".to_string());
    span.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 0,
        scope: crate::structure::McidScope::Pattern(pattern_ref),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);

    let idx = build_actualtext_index(&tree);
    let key = (crate::structure::McidScope::Pattern(pattern_ref), 1);
    assert!(idx.covered_mcids.contains(&key));
    assert_eq!(idx.mcid_to_actual_text.get(&key).map(|s| &**s), Some("dec"));
}

/// Two Tiling Patterns on the same page emit MCID 0 in their
/// own streams — the index keeps them distinct.
#[test]
fn pattern_with_actualtext_keys_under_pattern_scope() {
    let pat_a = crate::object::ObjectRef::new(70, 0);
    let pat_b = crate::object::ObjectRef::new(71, 0);

    let mut span_a = StructElem::new(StructType::Span);
    span_a.actual_text = Some("alpha".to_string());
    span_a.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Pattern(pat_a),
    });

    let mut span_b = StructElem::new(StructType::Span);
    span_b.actual_text = Some("beta".to_string());
    span_b.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Pattern(pat_b),
    });

    let mut doc = StructElem::new(StructType::Document);
    doc.add_child(StructChild::StructElem(Box::new(span_a)));
    doc.add_child(StructChild::StructElem(Box::new(span_b)));
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(doc);

    let idx = build_actualtext_index(&tree);
    let ka = (crate::structure::McidScope::Pattern(pat_a), 0);
    let kb = (crate::structure::McidScope::Pattern(pat_b), 0);
    assert_eq!(idx.mcid_to_actual_text.get(&ka).map(|s| &**s), Some("alpha"));
    assert_eq!(idx.mcid_to_actual_text.get(&kb).map(|s| &**s), Some("beta"));
}

/// When the MCR omits `/Stm` (the parser hands the builder a
/// `McidScope::Page(p)`), the page namespace is used.
#[test]
fn actualtext_without_stm_falls_back_to_page_scope() {
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("plain".to_string());
    span.add_child(StructChild::MarkedContentRef {
        mcid: 5,
        page: 2,
        scope: crate::structure::McidScope::Page(2),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);

    let idx = build_actualtext_index(&tree);
    let key = (crate::structure::McidScope::Page(2), 5);
    assert!(idx.covered_mcids.contains(&key));
    assert_eq!(idx.mcid_to_actual_text.get(&key).map(|s| &**s), Some("plain"));
}

/// Robustness: a malformed parent_tree / cycle should not panic
/// the builder. Tests the no-MCR case (the rest of the builder
/// is exercised by other tests).
#[test]
fn malformed_mcr_dict_does_not_panic_in_builder() {
    // No descendants at all — drops the scope, returns empty index.
    let mut span = StructElem::new(StructType::Span);
    span.actual_text = Some("ghost".to_string());
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(span);
    let idx = build_actualtext_index(&tree);
    assert!(idx.is_empty());
}

/// Mixed scopes under one ActualText: Page-scoped descendants
/// follow the cross-page first-page rule; Form-scoped descendants
/// emit at every covered key (each form is its own namespace).
#[test]
fn mixed_scopes_under_one_actualtext_use_per_namespace_rules() {
    let form_ref = crate::object::ObjectRef::new(50, 0);
    let mut outer = StructElem::new(StructType::Span);
    outer.actual_text = Some("alt".to_string());
    // Page-scoped, page 0: this is the "first page" → emits.
    outer.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Page(0),
    });
    // Page-scoped, page 1: not the first page → suppress-only.
    outer.add_child(StructChild::MarkedContentRef {
        mcid: 1,
        page: 1,
        scope: crate::structure::McidScope::Page(1),
    });
    // Form-scoped: independent namespace, emits regardless of
    // page-scope first-page logic.
    outer.add_child(StructChild::MarkedContentRef {
        mcid: 0,
        page: 0,
        scope: crate::structure::McidScope::Form(form_ref),
    });
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(outer);

    let idx = build_actualtext_index(&tree);

    let page0 = (crate::structure::McidScope::Page(0), 0);
    let page1 = (crate::structure::McidScope::Page(1), 1);
    let formk = (crate::structure::McidScope::Form(form_ref), 0);

    // Page-scope first-page emits.
    assert_eq!(idx.mcid_to_actual_text.get(&page0).map(|s| &**s), Some("alt"));
    // Page-scope non-first-page is suppress-only.
    assert!(idx.suppress_only.contains(&page1));
    assert!(!idx.mcid_to_actual_text.contains_key(&page1));
    // Form-scope emits independently of the page-first-page rule.
    assert_eq!(idx.mcid_to_actual_text.get(&formk).map(|s| &**s), Some("alt"));
}

/// Elements with an `/ActualText` that stand in each other around very many elements
/// without content: each element is looked at once.
#[test]
fn test_nested_replacement_texts_are_indexed_in_linear_time() {
    let mut inner = StructElem::new(StructType::Span);
    for _ in 0..200_000 {
        inner.add_child(StructChild::StructElem(Box::new(StructElem::new(StructType::Span))));
    }
    inner.add_child(StructChild::MarkedContentRef {
        mcid: 7,
        page: 2,
        scope: crate::structure::McidScope::Page(2),
    });
    for level in 0..200 {
        let mut outer = StructElem::new(StructType::Span);
        outer.actual_text = Some(level.to_string());
        outer.add_child(StructChild::StructElem(Box::new(inner)));
        inner = outer;
    }
    let mut tree = StructTreeRoot::new();
    tree.add_root_element(inner);
    let start = crate::test_clock::thread_cpu();
    let index = build_actualtext_index(&tree);
    let taken = crate::test_clock::thread_cpu().saturating_sub(start);
    let texts: Vec<_> = index
        .mcid_to_actual_text
        .iter()
        .map(|((scope, mcid), text)| (scope.clone(), *mcid, text.to_string()))
        .collect();
    assert_eq!(texts, [(crate::structure::McidScope::Page(2), 7, "0".to_string())]);
    assert!(taken < std::time::Duration::from_secs(2), "{taken:?}");
}
