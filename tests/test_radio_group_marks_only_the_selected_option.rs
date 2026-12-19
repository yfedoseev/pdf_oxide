//! A radio group marks only its selected option.
//!
//! A radio group is one field whose `/V` names the selected option, with one
//! widget per option; each widget's `/AS` says whether that option is shown
//! selected — the selected one's appearance-state name, `/Off` for the rest
//! (ISO 32000-1:2008 §12.7.4.2.4). Text extraction read each widget's state
//! from the field value it inherits, which is the same for every widget in the
//! group, so all five filing-status options of a form read `[x]`.

use pdf_oxide::PdfDocument;

fn radio_group(selected: usize) -> Vec<u8> {
    radio_group_with(selected, true)
}

/// The group with each widget's `/AS` written, or left out when `with_as` is
/// false so only its `/AP /N` keys name its on state.
fn radio_group_with(selected: usize, with_as: bool) -> Vec<u8> {
    let options = ["Single", "Joint", "Separate", "Head", "Widow"];
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{}] >>",
            (0..options.len())
                .map(|i| format!("{} 0 R", 5 + i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        format!(
            "<< /FT /Btn /Ff 49152 /T (status) /V /{} /Kids [{}] >>",
            options[selected],
            (0..options.len())
                .map(|i| format!("{} 0 R", 5 + i))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    ];
    for (i, name) in options.iter().enumerate() {
        let state = if i == selected { *name } else { "Off" };
        let as_entry = if with_as {
            format!("/AS /{state}")
        } else {
            String::new()
        };
        let y = 700 - 20 * i;
        objects.push(format!(
            "<< /Type /Annot /Subtype /Widget /Parent 4 0 R /Rect [72 {y} 84 {}] /P 3 0 R \
             {as_entry} /AP << /N << /{name} 20 0 R /Off 20 0 R >> >> >>",
            y + 12
        ));
    }
    // Object 20 would be the appearance stream; not needed for the state.
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_only_the_selected_radio_option_is_marked() {
    let doc = PdfDocument::from_bytes(radio_group(1)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.matches("[x]").count(), 1, "{text:?}");
}

/// §12.7.4.2.4: with no `/AS`, a widget is on when its appearance's on state
/// (the `/AP /N` key that is not `/Off`) is the field's `/V`; the other
/// options stay off rather than inheriting the group's value.
#[test]
fn test_without_appearance_state_only_the_matching_option_is_marked() {
    let doc = PdfDocument::from_bytes(radio_group_with(1, false)).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.matches("[x]").count(), 1, "{text:?}");
}
