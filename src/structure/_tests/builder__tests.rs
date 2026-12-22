use super::*;

#[test]
fn test_builder_creation() {
    let _builder = StructureTreeBuilder::new();
}

#[test]
fn test_builder_next_mcid() {
    let mut builder = StructureTreeBuilder::new();
    assert_eq!(builder.next_mcid(), 0);
    assert_eq!(builder.next_mcid(), 1);
    assert_eq!(builder.next_mcid(), 2);
}

#[test]
fn test_build_empty() {
    let content: HashMap<usize, StructureElement> = HashMap::new();
    let result = StructureTreeBuilder::build(&content, 1).unwrap();

    assert!(result.root_elements.is_empty());
}
