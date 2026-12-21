use super::*;

/// Revision 2 defines only bits 3–6, and "applications shall ignore all
/// flags other than those" (Adobe errata to Table 22): its bit 6 also
/// governs form filling, bit 5 extraction for accessibility, bit 4
/// assembly, and bit 3 printing at full quality. Reading bits 9–12 of an
/// R=2 file reported restrictions the file does not state.
#[test]
fn revision_2_reads_only_bits_3_to_6() {
    // Print, modify, copy and annotate allowed; bits 9–12 clear.
    let p = 0b0011_1100_i32 | !0xFFF;
    let perms = PdfPermissions::from_p_flag_for_revision(p, 2);
    assert!(perms.fill_forms, "bit 6 governs form filling at R=2");
    assert!(perms.accessibility, "bit 5 governs accessibility at R=2");
    assert!(perms.assemble, "bit 4 governs assembly at R=2");
    assert!(perms.print_high_res, "bit 3 is full-quality printing at R=2");

    // At R=3 the same bits 9–12 restrict.
    let perms = PdfPermissions::from_p_flag_for_revision(p, 3);
    assert!(!perms.fill_forms && !perms.accessibility && !perms.assemble);
}

#[test]
fn from_p_flag_all_bits_set() {
    // /P = -1 means every bit set
    let p = PdfPermissions::from_p_flag(-1);
    assert!(p.print_low_res);
    assert!(p.modify);
    assert!(p.copy);
    assert!(p.annotate);
    assert!(p.fill_forms);
    assert!(p.accessibility);
    assert!(p.assemble);
    assert!(p.print_high_res);
    assert_eq!(p.raw_p, -1);
}

#[test]
fn from_p_flag_typical_restrictive() {
    // /P = -3904 (-1 minus bits 3, 5, 6, 9, 10, 11 set to 0) — common
    // "no print, no copy, no annotate, no forms, no accessibility,
    // no assemble" pattern.
    // Compute the expected /P: start from -1 (all set), clear the
    // forbidden bits.
    let mut p: i32 = -1;
    p &= !(1 << 2); // clear print_low_res (bit 3)
    p &= !(1 << 4); // clear copy (bit 5)
    p &= !(1 << 5); // clear annotate (bit 6)

    let perms = PdfPermissions::from_p_flag(p);
    assert!(!perms.print_low_res);
    assert!(!perms.copy);
    assert!(!perms.annotate);
    assert!(perms.modify); // still set
    assert_eq!(perms.raw_p, p);
}

#[test]
fn test_from_p_flag_with_print_modify_copy_and_annotate_cleared() {
    // A document that denies printing, copying, changes and notes clears
    // bits 3, 4, 5 and 6 of /P (Table 22) and leaves the rest set.
    let mut p: i32 = -1;
    p &= !(1 << 2); // clear print
    p &= !(1 << 3); // clear modify (change)
    p &= !(1 << 4); // clear copy
    p &= !(1 << 5); // clear annotate (addNotes)

    let perms = PdfPermissions::from_p_flag(p);
    assert!(!perms.print_low_res);
    assert!(!perms.modify);
    assert!(!perms.copy);
    assert!(!perms.annotate);
    // rev-3+ bits left untouched
    assert!(perms.fill_forms);
    assert!(perms.accessibility);
    assert!(perms.assemble);
    assert!(perms.print_high_res);
}

#[test]
fn from_p_flag_zero_is_all_denied() {
    let perms = PdfPermissions::from_p_flag(0);
    assert!(!perms.print_low_res);
    assert!(!perms.modify);
    assert!(!perms.copy);
    assert!(!perms.annotate);
    assert!(!perms.fill_forms);
    assert!(!perms.accessibility);
    assert!(!perms.assemble);
    assert!(!perms.print_high_res);
    assert_eq!(perms.raw_p, 0);
}

#[test]
fn all_allowed_matches_minus_one() {
    let allowed = PdfPermissions::all_allowed();
    let from_minus_one = PdfPermissions::from_p_flag(-1);
    assert_eq!(allowed, from_minus_one);
}

#[test]
fn serializes_to_json() {
    let p = PdfPermissions::all_allowed();
    let json = serde_json::to_string(&p).unwrap();
    assert!(json.contains("\"print_low_res\":true"));
    assert!(json.contains("\"raw_p\":-1"));
}
