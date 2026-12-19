//! A choice field reports the text the user saw, not its export value.
//!
//! For `/FT /Ch` with `/Opt [[(46)(Display)]]` and `/V (46)`, extraction
//! returned `46`. The page shows `Display`.
//!
//! Table 231 (`pdf.md:29536`), *Additional entries specific to a choice field*:
//!
//! > **Opt** … Each element of the array is either a text string representing
//! > one of the available options or **an array consisting of two text strings:
//! > the option's export value and the text that shall be displayed as the name
//! > of the option.**
//!
//! Order is fixed by the clause: element 0 is the export value, element 1 is the
//! displayed text. A consumer extracting a filled form wants the latter.
//!
//! **The near-identical neighbour is a trap and has its own test below.**
//! `pdf.md:30266` is *also* an `/Opt` entry — the **FDF** field dictionary's —
//! and its two-element form is `[option, default-appearance-string]`. Reading
//! the wrong table returns a `/DA` string as the field value.

use pdf_oxide::document::PdfDocument;

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offs = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offs.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in &offs {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

/// A one-page AcroForm with a single choice field carrying `opt` and `v`.
fn choice_field(opt: &str, v: &str) -> Vec<u8> {
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [5 0 R] \
           /Contents 4 0 R >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\nendstream".to_vec(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Ch /T (choice1) \
             /Rect [50 700 250 720] /Opt {opt} /V {v} >>"
        )
        .into_bytes(),
    ])
}

fn field_text(opt: &str, v: &str) -> String {
    let doc = PdfDocument::from_bytes(choice_field(opt, v)).expect("open");
    doc.extract_text(0).unwrap_or_default().trim().to_string()
}

#[test]
fn test_two_element_opt_entry_yields_the_display_text() {
    let got = field_text("[[(46)(Display)]]", "(46)");
    assert!(
        got.contains("Display"),
        "/Opt pairs export value 46 with display text \"Display\"; Table 231 \
         puts the displayed name second, and that is what the page shows \
        .\nGot: {got:?}"
    );
    assert!(
        !got.contains("46"),
        "the export value must not be reported in its place.\nGot: {got:?}"
    );
}

#[test]
fn test_plain_string_opt_entry_is_unchanged() {
    // The control. `/Opt` may hold plain strings, where the option *is* the
    // display text and there is nothing to map through.
    let got = field_text("[(Alpha)(Beta)]", "(Beta)");
    assert!(got.contains("Beta"), "Got: {got:?}");
}

#[test]
fn test_value_absent_from_opt_falls_back_to_v() {
    // An editable combo box may hold free text the option list never contained.
    // Pinning this stops the mapping becoming a filter.
    let got = field_text("[[(46)(Display)]]", "(typed by the user)");
    assert!(
        got.contains("typed by the user"),
        "a value with no /Opt entry must survive as itself.\nGot: {got:?}"
    );
}

#[test]
fn test_multi_select_maps_every_selected_value_through_opt() {
    // The array arm, which the issue's own fixtures do not cover and the same
    // clause governs.
    let got = field_text("[[(1)(First)][(2)(Second)]]", "[(1)(2)]");
    assert!(
        got.contains("First") && got.contains("Second"),
        "each selected export value maps through /Opt on its own.\nGot: {got:?}"
    );
    assert!(
        !got.contains('1') && !got.contains('2'),
        "no raw export value may survive.\nGot: {got:?}"
    );
}

#[test]
fn test_unmatched_two_element_entry_does_not_leak_its_second_string() {
    // The `pdf.md:30266` trap, tested as behaviour rather than as a citation:
    // the FDF `/Opt`'s second element is a default-appearance string, so if a
    // value does not match element 0 of any pair, element 1 must never be
    // returned for it.
    let got = field_text("[[(46)(/Helv 0 Tf 0 g)]]", "(99)");
    assert!(
        !got.contains("Helv"),
        "element 1 belongs to element 0's value only; returning it for an \
         unmatched value is what reading the FDF table would produce.\n\
         Got: {got:?}"
    );
    assert!(got.contains("99"), "Got: {got:?}");
}
