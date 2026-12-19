//! A named destination stored as a UTF-16BE text string must resolve.
//!
//! ISO 32000-1:2008 §7.9.6 (`docs/spec/pdf.md:6505`):
//!
//! > Any encoding of the keys may be used as long as it is self-consistent;
//! > keys shall be compared for equality on a **simple byte-by-byte basis**.
//!
//! and §12.3.2.3 (`pdf.md:25146`) types the name itself — a destination may be
//! named "by means of a name object *(PDF 1.1)* or a **byte string**
//! *(PDF 1.2)*". The same clause adds, at `pdf.md:25170`, that the keys "may be
//! treated as text strings **for display purposes**" — which licenses a lossy
//! decode precisely and only for display, and not for the lookup.
//!
//! §7.9.2.2 says a text string may be stored in UTF-16BE behind a `FE FF`
//! byte-order mark, which is what Adobe Distiller writes for anything it does
//! not consider plain ASCII.
//!
//! **This header previously quoted §7.9.6 as ordering keys "lexically by
//! byte" and cited `pdf.md:6510`.** That string does not occur anywhere in the
//! vendored edition, and `:6510` is the `/Limits` non-overlap paragraph. It was
//! the same class as an earlier defect — a citation invented for a claim that happens to be true —
//! recurring inside the fix for it. The CI gate added in this release checks
//! that a cited clause *number* exists; it cannot check that a quotation does.
//!
//! `FE FF` is not valid UTF-8. The resolver decoded the `/Dest` string to a
//! `String` before looking it up, so `String::from_utf8_lossy` turned the BOM
//! into two `U+FFFD`s and `as_bytes()` handed the tree
//! `EF BF BD EF BF BD 00 41 00 33` where the key is `FE FF 00 41 00 33`. Those
//! can never compare equal, so **every** UTF-16BE named destination resolved to
//! `Ok(None)`.
//!
//! The name-tree walk itself was never at fault — it compares keys as bytes,
//! which is what §7.9.6 requires. The bytes were destroyed one frame above it.
//!
//! The asymmetry that makes this findable in the wild: the outline *title* on the
//! same object is a text string too, and it decodes correctly. So on a real file
//! every bookmark reads perfectly and none of them go anywhere.
//!
//! Each fixture below carries the issue's three-item outline: a **direct**
//! `/Dest [4 0 R /Fit]` control, the case under test, and an **ASCII** named
//! destination — so the in-file control shows the tree walk working even in the
//! file where the case under test fails.

use pdf_oxide::outline::{Destination, OutlineItem};
use pdf_oxide::PdfDocument;

/// `"A3"` as UTF-16BE with a byte-order mark: the bytes Distiller writes.
const UTF16BE_A3: &[u8] = &[0xFE, 0xFF, 0x00, b'A', 0x00, b'3'];
/// The same name as plain ASCII, for the counter-case fixture.
const ASCII_A3: &[u8] = b"A3";

/// A PDF string literal, hex-encoded so any byte can appear verbatim.
fn hex_string(bytes: &[u8]) -> String {
    let mut s = String::from("<");
    for b in bytes {
        s.push_str(&format!("{b:02X}"));
    }
    s.push('>');
    s
}

/// A two-page document whose `/Names` → `/Dests` tree maps `dest_name` (given as
/// raw bytes) to **page 2**, and whose outline holds the three items described
/// above. Page 1 is object 4, page 2 is object 5.
fn two_page_pdf_with_named_dest(dest_name: &[u8]) -> Vec<u8> {
    let key = hex_string(dest_name);
    let objects: Vec<Vec<u8>> = vec![
        // 1: catalog
        b"<< /Type /Catalog /Pages 2 0 R /Outlines 6 0 R /Names 10 0 R >>".to_vec(),
        // 2: page tree
        b"<< /Type /Pages /Kids [4 0 R 5 0 R] /Count 2 >>".to_vec(),
        // 3: shared empty content stream
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        // 4: page 1
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R \
           /Resources << >> >>"
            .to_vec(),
        // 5: page 2
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R \
           /Resources << >> >>"
            .to_vec(),
        // 6: outline root
        b"<< /Type /Outlines /First 7 0 R /Last 9 0 R /Count 3 >>".to_vec(),
        // 7: the direct-destination control — no name tree involved at all.
        b"<< /Title (Direct) /Parent 6 0 R /Next 8 0 R /Dest [5 0 R /Fit] >>".to_vec(),
        // 8: the case under test — /Dest as a string, looked up in the tree.
        format!("<< /Title (Under test) /Parent 6 0 R /Prev 7 0 R /Next 9 0 R /Dest {key} >>")
            .into_bytes(),
        // 9: the in-file ASCII control, always present whatever `dest_name` is.
        b"<< /Title (Ascii) /Parent 6 0 R /Prev 8 0 R /Dest (Plain) >>".to_vec(),
        // 10: /Names
        b"<< /Dests 11 0 R >>".to_vec(),
        // 11: the /Dests name tree leaf. Keys are byte strings; §7.9.6 requires
        //     them sorted in ascending byte order, and `<` sorts below `F`.
        format!("<< /Names [(Plain) [5 0 R /Fit] {key} [5 0 R /Fit]] >>").into_bytes(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn outline_of(dest_name: &[u8]) -> Vec<OutlineItem> {
    let doc =
        PdfDocument::from_bytes(two_page_pdf_with_named_dest(dest_name)).expect("fixture parses");
    doc.get_outline()
        .expect("the outline should parse")
        .expect("the fixture has an outline")
}

fn item<'a>(items: &'a [OutlineItem], title: &str) -> &'a OutlineItem {
    items
        .iter()
        .find(|i| i.title == title)
        .unwrap_or_else(|| panic!("no outline item titled {title:?}: {items:?}"))
}

#[test]
fn test_utf16be_named_destination_resolves_to_its_page() {
    let items = outline_of(UTF16BE_A3);

    // The two in-file controls first: if either of these fails the fixture is
    // broken and the assertion below would mean nothing.
    assert!(
        matches!(item(&items, "Direct").dest, Some(Destination::PageIndex(1))),
        "the direct /Dest [5 0 R /Fit] control must resolve to page 2"
    );
    assert!(
        matches!(item(&items, "Ascii").dest, Some(Destination::PageIndex(1))),
        "the ASCII named destination must resolve — the name tree walk works in \
         this file too, which is what makes the UTF-16BE failure specific"
    );

    match &item(&items, "Under test").dest {
        Some(Destination::PageIndex(1)) => {},
        other => panic!(
            "a /Dest stored as UTF-16BE (FE FF 00 41 00 33) must resolve to page \
             2 like its ASCII twin; §7.9.6 keys the tree by bytes and the BOM is \
             not valid UTF-8, so decoding it first destroys the key. Got {other:?}"
        ),
    }
}

#[test]
fn test_ascii_named_destination_still_resolves() {
    // The counter-case: the same fixture with an ASCII key. This passed before
    // the fix and must keep passing, since the `&str` entry point kept both its
    // signature and its behaviour.
    let items = outline_of(ASCII_A3);
    assert!(
        matches!(item(&items, "Under test").dest, Some(Destination::PageIndex(1))),
        "an ASCII named destination must resolve exactly as it did before"
    );
}

#[test]
fn test_byte_entry_point_matches_the_tree_key_exactly() {
    // The unit-level statement of the rule, with no outline in the way: the
    // resolver takes the key's bytes, and only the exact bytes match.
    let doc =
        PdfDocument::from_bytes(two_page_pdf_with_named_dest(UTF16BE_A3)).expect("fixture parses");

    assert_eq!(
        doc.resolve_named_destination_bytes(UTF16BE_A3)
            .expect("resolution should not error"),
        Some(1),
        "the tree key is FE FF 00 41 00 33 and the byte entry point must find it"
    );

    // The lossy spelling is what the old code handed the tree. It must *not*
    // match, or the test above would pass for the wrong reason.
    let lossy = String::from_utf8_lossy(UTF16BE_A3).into_owned();
    assert_eq!(
        doc.resolve_named_destination(&lossy)
            .expect("resolution should not error"),
        None,
        "the U+FFFD-substituted spelling is a different key and must not match"
    );

    // And the ASCII key in the same tree is untouched.
    assert_eq!(
        doc.resolve_named_destination("Plain")
            .expect("resolution should not error"),
        Some(1),
        "the &str entry point keeps working for ASCII names"
    );
}

#[test]
fn test_utf16be_name_that_is_not_in_the_tree_stays_unresolved() {
    // The negative case. A resolver that answered "page 2" for anything would
    // pass every assertion above; this pins that an absent name still returns
    // the lossy display fallback rather than a page.
    let doc =
        PdfDocument::from_bytes(two_page_pdf_with_named_dest(UTF16BE_A3)).expect("fixture parses");
    let absent: &[u8] = &[0xFE, 0xFF, 0x00, b'Z', 0x00, b'9'];
    assert_eq!(
        doc.resolve_named_destination_bytes(absent)
            .expect("resolution should not error"),
        None,
        "a name the tree does not hold must not resolve to a page"
    );
}

#[test]
fn test_pdf_1_1_dests_dictionary_is_keyed_by_bytes_too() {
    // The milder second instance of the same reflex: the catalog `/Dests`
    // dictionary (PDF 1.1, §12.3.2.3) was looked up through
    // `String::from_utf8_lossy` as well. It is keyed by name objects rather than
    // text strings and so rarely carries a non-ASCII key, but the lossy decode
    // is wrong for the same reason, so the byte comparison is pinned here.
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /Dests << /Plain [4 0 R /Fit] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [4 0 R 5 0 R] /Count 2 >>".to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R \
           /Resources << >> >>"
            .to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R \
           /Resources << >> >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );

    let doc = PdfDocument::from_bytes(pdf).expect("fixture parses");
    assert_eq!(
        doc.resolve_named_destination_bytes(b"Plain")
            .expect("resolution should not error"),
        Some(0),
        "the PDF 1.1 /Dests dictionary must be reachable through the byte form"
    );
    assert_eq!(
        doc.resolve_named_destination_bytes(b"Absent")
            .expect("resolution should not error"),
        None,
        "and a key it does not hold must not resolve"
    );
}
