#[test]
fn test_structure_element_is_written_as_se() {
    let mut builder = OutlineBuilder::new();
    builder.add_item(OutlineItem::new("A", 0).with_structure_element(ObjectRef::new(42, 0)));
    builder.item("B", 0);
    assert!(builder.names_structure_elements());
    let built = builder
        .build(&[ObjectRef::new(10, 0)], 100)
        .expect("an outline");
    let with_se: Vec<&Object> = built
        .objects
        .values()
        .filter_map(|obj| match obj {
            Object::Dictionary(d) => d.get("SE"),
            _ => None,
        })
        .collect();
    assert_eq!(with_se.len(), 1, "only the item that names an element has /SE");
    assert_eq!(with_se[0], &Object::Reference(ObjectRef::new(42, 0)));
}

use super::*;

#[test]
fn test_outline_item_creation() {
    let item = OutlineItem::new("Chapter 1", 0);
    assert_eq!(item.title, "Chapter 1");
    assert!(matches!(item.destination, OutlineDestination::Page(0)));
    assert!(item.open);
}

#[test]
fn test_outline_style_flags() {
    let style = OutlineStyle::new();
    assert_eq!(style.flags(), 0);

    let bold = OutlineStyle::new().bold();
    assert_eq!(bold.flags(), 2);

    let italic = OutlineStyle::new().italic();
    assert_eq!(italic.flags(), 1);

    let bold_italic = OutlineStyle::new().bold().italic();
    assert_eq!(bold_italic.flags(), 3);
}

#[test]
fn test_outline_builder_empty() {
    let builder = OutlineBuilder::new();
    assert!(builder.is_empty());
    assert_eq!(builder.len(), 0);
}

#[test]
fn test_outline_builder_simple() {
    let mut builder = OutlineBuilder::new();
    builder.item("Chapter 1", 0);
    builder.item("Chapter 2", 5);

    assert!(!builder.is_empty());
    assert_eq!(builder.len(), 2);
}

#[test]
fn test_outline_builder_hierarchy() {
    let mut builder = OutlineBuilder::new();
    builder.item("Chapter 1", 0);
    builder.child("Section 1.1", 1);
    builder.child("Subsection 1.1.1", 2);
    builder.pop(); // Back to Section 1.1
    builder.pop(); // Back to Chapter 1
    builder.child("Section 1.2", 3);
    builder.root();
    builder.item("Chapter 2", 4);

    let items = builder.items();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].children.len(), 2); // Section 1.1 and 1.2
    assert_eq!(items[0].children[0].children.len(), 1); // Subsection 1.1.1
}

#[test]
fn test_outline_build() {
    let mut builder = OutlineBuilder::new();
    builder.item("Page 1", 0);
    builder.item("Page 2", 1);

    let page_refs = vec![ObjectRef::new(10, 0), ObjectRef::new(11, 0)];

    let result = builder.build(&page_refs, 100);
    assert!(result.is_some());

    let result = result.unwrap();
    assert_eq!(result.root_ref.id, 100);
    assert!(result.objects.contains_key(&100)); // Root
    assert!(result.objects.contains_key(&101)); // Item 1
    assert!(result.objects.contains_key(&102)); // Item 2
}

#[test]
fn test_outline_with_uri() {
    let item = OutlineItem::with_destination(
        "External Link",
        OutlineDestination::Uri("https://example.com".to_string()),
    );

    assert!(matches!(item.destination, OutlineDestination::Uri(_)));
}

#[test]
fn test_descendant_count() {
    let mut item = OutlineItem::new("Root", 0);
    let mut child1 = OutlineItem::new("Child 1", 1);
    child1.add_child(OutlineItem::new("Grandchild 1", 2));
    child1.add_child(OutlineItem::new("Grandchild 2", 3));
    item.add_child(child1);
    item.add_child(OutlineItem::new("Child 2", 4));

    // Root has 2 children, child1 has 2 grandchildren = 4 total descendants
    assert_eq!(item.descendant_count(), 4);
}

#[test]
fn test_closed_outline_negative_count() {
    let mut item = OutlineItem::new("Root", 0);
    item.open = false;
    item.add_child(OutlineItem::new("Child 1", 1));
    item.add_child(OutlineItem::new("Child 2", 2));

    // Closed item should have negative count
    assert_eq!(item.descendant_count(), -2);
}
