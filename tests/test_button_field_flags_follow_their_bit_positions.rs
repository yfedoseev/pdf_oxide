//! ISO 32000-1:2008 Table 226 — button field flags, read in context at
//! `docs/spec/pdf.md:29082`:
//!
//! | bit position | name |
//! |---|---|
//! | 15 | NoToggleToOff |
//! | **16** | **Radio** — "If set, the field is a set of radio buttons; if clear, the field is a check box." |
//! | **17** | **Pushbutton** — "If set, the field is a pushbutton that does not retain a permanent value." |
//!
//! Positions are 1-based, so Radio is `1 << 15` (0x8000) and Pushbutton is
//! `1 << 16` (0x10000). The annotation reader had them **swapped**, with
//! comments stating the swap as intent, so a radio group read as a push button
//! and a push button read as a radio.
//!
//! The writer already had every bit of this table exact, in
//! `writer::form_fields::field_flags::ButtonFieldFlags`, with its own test
//! pinning the values. **The reader and the writer disagreeing about one table
//! is the defect**; the fix is that both read one set of constants, not that two
//! literals get swapped. So this file also asserts the round trip: a field
//! written with a flag reads back as the type that flag names.
//!
//! Table 226 also constrains the combination — "This flag may be set only if
//! the Pushbutton flag is clear" — so the two-bits-set case is malformed and
//! Pushbutton wins, which is asserted below rather than left to chance.

use pdf_oxide::{PdfDocument, WidgetFieldType};

/// Table 226 bit positions, 1-based, spelled as shifts.
const NO_TOGGLE_TO_OFF: i64 = 1 << 14; // bit position 15
const RADIO: i64 = 1 << 15; // bit position 16
const PUSHBUTTON: i64 = 1 << 16; // bit position 17

/// A one-page document with a single `/Btn` widget whose `/Ff` is `flags`.
/// `/AS /Off` keeps the checkbox arm's "checked" reading deterministic.
fn page_with_button_flags(flags: i64) -> Vec<u8> {
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << >> /Annots [5 0 R] >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\n\nendstream".to_vec(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T (b0) /Ff {flags} \
             /AS /Off /Rect [72 600 200 620] >>"
        )
        .into_bytes(),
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

fn field_type(flags: i64) -> WidgetFieldType {
    let doc = PdfDocument::from_bytes(page_with_button_flags(flags)).expect("fixture should parse");
    let annots = doc.get_annotations(0).expect("page 0 annotations");
    annots
        .into_iter()
        .find_map(|a| a.field_type)
        .unwrap_or_else(|| panic!("no widget field type on the page (flags {flags})"))
}

#[test]
fn test_radio_flag_is_bit_position_16() {
    assert!(
        matches!(field_type(RADIO), WidgetFieldType::Radio { .. }),
        "Table 226 bit position 16 (1 << 15 = 0x8000) is Radio"
    );
}

#[test]
fn test_pushbutton_flag_is_bit_position_17() {
    assert!(
        matches!(field_type(PUSHBUTTON), WidgetFieldType::Button),
        "Table 226 bit position 17 (1 << 16 = 0x10000) is Pushbutton"
    );
}

#[test]
fn test_neither_flag_is_a_checkbox() {
    // The fallthrough Table 226 names: "if clear, the field is a check box".
    // Without this a reader that answered Checkbox for everything, or one that
    // answered Radio for everything, would still pass one of the two above.
    assert!(
        matches!(field_type(0), WidgetFieldType::Checkbox { .. }),
        "a /Btn with neither Radio nor Pushbutton set is a check box"
    );
}

#[test]
fn test_no_toggle_to_off_alone_is_still_a_checkbox() {
    // Bit position 15 sits directly below Radio. A reader off by one in the
    // other direction would read this as a radio button.
    assert!(
        matches!(field_type(NO_TOGGLE_TO_OFF), WidgetFieldType::Checkbox { .. }),
        "NoToggleToOff (bit position 15) is not Radio (bit position 16)"
    );
}

#[test]
fn test_pushbutton_wins_when_both_bits_are_set() {
    // Table 226: Radio "may be set only if the Pushbutton flag is clear", so a
    // field with both is malformed. Pin the resolution rather than leave it to
    // whichever branch happens to come first.
    assert!(
        matches!(field_type(RADIO | PUSHBUTTON), WidgetFieldType::Button),
        "Radio may be set only if Pushbutton is clear, so Pushbutton wins"
    );
}

/// The reader and the writer must agree about Table 226 — that disagreement is
/// the actual defect, and this is the assertion that keeps them together.
#[test]
fn test_reader_agrees_with_the_writers_constants() {
    use pdf_oxide::writer::form_fields::ButtonFieldFlags;

    assert_eq!(
        ButtonFieldFlags::RADIO.bits() as i64,
        RADIO,
        "the writer's RADIO must be Table 226 bit position 16"
    );
    assert_eq!(
        ButtonFieldFlags::PUSHBUTTON.bits() as i64,
        PUSHBUTTON,
        "the writer's PUSHBUTTON must be Table 226 bit position 17"
    );

    // And the reader must classify the writer's own values correctly.
    assert!(matches!(
        field_type(ButtonFieldFlags::RADIO.bits() as i64),
        WidgetFieldType::Radio { .. }
    ));
    assert!(matches!(
        field_type(ButtonFieldFlags::PUSHBUTTON.bits() as i64),
        WidgetFieldType::Button
    ));
}
