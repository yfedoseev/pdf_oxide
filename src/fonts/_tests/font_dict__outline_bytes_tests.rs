use super::*;

#[test]
fn test_a_face_keeps_outlines_only_within_its_cap() {
    // Small takes, so the process-wide share other tests hold does not
    // decide the outcome; the face's own cap does.
    let face = OutlineBytes::default();
    assert!(face.take(1024), "within the cap");
    assert!(!face.take(GLYPH_OUTLINES_MAX_BYTES), "nothing past the face's cap");
    assert!(face.take(1024), "a refused take leaves the face's allowance as it was");
}

#[test]
fn test_a_budget_gives_back_what_it_took() {
    let budget = ByteBudget::default();
    assert!(budget.take(100, 100));
    assert!(!budget.take(1, 100));
    budget.give_back(40);
    assert!(budget.take(40, 100), "what was given back can be taken again");
    // A take whose total would overflow is refused, not wrapped.
    assert!(!budget.take(usize::MAX, usize::MAX));
    assert!(!budget.take(1, 100), "the refused take left the budget full");
}
