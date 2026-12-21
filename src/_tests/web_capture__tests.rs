use super::*;
use crate::object::Object;
use std::collections::HashMap;

fn s(v: &str) -> Object {
    Object::String(v.as_bytes().to_vec())
}

fn budget() -> std::cell::Cell<usize> {
    std::cell::Cell::new(MAX_COPIED_BYTES)
}

#[test]
fn test_source_url_from_string_and_alias() {
    let direct = |o: &Object| Some(o.clone());
    assert_eq!(
        source_url(&s("http://a/"), &direct, &budget()),
        Some(("http://a/".into(), vec![]))
    );
    let mut alias = HashMap::new();
    alias.insert("U".to_string(), s("http://a/"));
    alias.insert(
        "C".to_string(),
        Object::Array(vec![Object::Array(vec![s("http://r/"), s("http://a/")])]),
    );
    assert_eq!(
        source_url(&Object::Dictionary(alias), &direct, &budget()),
        Some(("http://a/".into(), vec![vec!["http://r/".into(), "http://a/".into()]]))
    );
}

#[test]
fn test_alias_without_destination_gives_none() {
    let direct = |o: &Object| Some(o.clone());
    assert_eq!(source_url(&Object::Dictionary(HashMap::new()), &direct, &budget()), None);
    assert_eq!(source_url(&Object::Integer(3), &direct, &budget()), None);
}

#[test]
fn test_shared_chains_stop_at_the_byte_budget() {
    // One chain object listed many times: each copy is charged.
    let direct = |o: &Object| Some(o.clone());
    let chain = Object::Array(vec![s("http://r/"); 4]);
    let mut alias = HashMap::new();
    alias.insert("U".to_string(), s("http://a/"));
    alias.insert("C".to_string(), Object::Array(vec![chain; 1000]));
    let per_chain = 4 * ITEM_COST + 4 * (9 + ITEM_COST);
    let budget = std::cell::Cell::new((9 + ITEM_COST) + 1000 * ITEM_COST + 10 * per_chain);
    let (_, chains) = source_url(&Object::Dictionary(alias), &direct, &budget).unwrap();
    assert!(chains.len() <= 11, "{} chains copied", chains.len());
    assert_eq!(budget.get(), 0);
}

#[test]
fn test_take_bytes_spends_the_budget() {
    let budget = std::cell::Cell::new(2 * ITEM_COST + 5);
    assert_eq!(take_bytes(b"abc", &budget), Some(b"abc".to_vec()));
    assert_eq!(budget.get(), ITEM_COST + 2);
    assert_eq!(take_bytes(b"abc", &budget), None);
    assert_eq!(budget.get(), 0);
    // An empty string still costs an element.
    assert_eq!(take_bytes(b"", &budget), None);
}

#[test]
fn test_shared_chain_of_empty_strings_is_charged() {
    let direct = |o: &Object| Some(o.clone());
    let chain = Object::Array(vec![s(""); 1000]);
    let mut alias = HashMap::new();
    alias.insert("U".to_string(), s(""));
    alias.insert("C".to_string(), Object::Array(vec![chain; 1000]));
    let budget = std::cell::Cell::new(MAX_COPIED_BYTES);
    let (_, chains) = source_url(&Object::Dictionary(alias), &direct, &budget).unwrap();
    let copied: usize = chains.iter().map(Vec::len).sum();
    assert!(copied * ITEM_COST <= MAX_COPIED_BYTES, "{copied} strings copied");
    assert_eq!(budget.get(), 0);
}
