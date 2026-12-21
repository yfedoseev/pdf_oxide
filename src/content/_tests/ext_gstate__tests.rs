#[test]
fn test_a_dash_array_past_the_limit_is_a_solid_line_and_one_within_it_is_read() {
    let doc = doc();
    let dash = |n: usize| {
        let mut d = HashMap::new();
        let items: Vec<Object> = (0..n).map(|_| Object::Integer(1)).collect();
        d.insert("D".to_string(), Object::Array(vec![Object::Array(items), Object::Integer(0)]));
        ExtGStateParams::parse(&d, &doc).dash
    };
    let limit = crate::extractors::paths::MAX_DASH_ENTRIES;
    assert_eq!(dash(limit + 1), Some((Vec::new(), 0.0)));
    assert_eq!(dash(2).map(|d| d.0.len()), Some(2));
}

#[test]
fn test_a_dash_past_the_limit_is_flagged_and_its_phase_is_still_checked() {
    let doc = doc();
    let long: Vec<Object> = (0..crate::extractors::paths::MAX_DASH_ENTRIES + 1)
        .map(|_| Object::Integer(1))
        .collect();
    let state = |phase: Object, items: Vec<Object>| {
        let mut d = HashMap::new();
        d.insert("D".to_string(), Object::Array(vec![Object::Array(items), phase]));
        ExtGStateParams::parse(&d, &doc)
    };
    let too_long = state(Object::Integer(0), long.clone());
    assert!(too_long.dash_too_long);
    assert!(!state(Object::Integer(0), vec![Object::Integer(2)]).dash_too_long);
    // A phase that is not a number leaves the entry out, whatever the length.
    let bad = state(Object::Name("x".to_string()), long);
    assert!(bad.dash.is_none() && !bad.dash_too_long);
}

use super::*;

/// A document whose object 3 is the array `[4 2]`.
fn doc() -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "[4 2]",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

fn dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
    entries
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

/// Table 58 `/SM` and `/SA` are read and set on the state; an `/SM`
/// outside 0 to 1 is taken at the nearest end and a mistyped entry is
/// left out.
#[test]
fn test_smoothness_and_stroke_adjustment_are_read_and_applied() {
    let doc = doc();
    let p = ExtGStateParams::parse(
        &dict(&[("SM", Object::Real(0.25)), ("SA", Object::Boolean(true))]),
        &doc,
    );
    assert_eq!(p.smoothness, Some(0.25));
    assert_eq!(p.stroke_adjust, Some(true));
    let mut gs = GraphicsState::new();
    assert!(!gs.stroke_adjust, "Table 58: /SA is initially false");
    p.apply(&mut gs);
    assert_eq!((gs.smoothness, gs.stroke_adjust), (0.25, true));
    let far = ExtGStateParams::parse(&dict(&[("SM", Object::Integer(7))]), &doc);
    assert_eq!(far.smoothness, Some(1.0));
    let bad = ExtGStateParams::parse(
        &dict(&[("SM", Object::Name("x".into())), ("SA", Object::Integer(1))]),
        &doc,
    );
    assert_eq!((bad.smoothness, bad.stroke_adjust), (None, None));
}

/// §8.4.3.2: a negative `/LW` is forced into range, to 0.
#[test]
fn test_negative_line_width_is_forced_to_zero() {
    let doc = doc();
    let p = ExtGStateParams::parse(&dict(&[("LW", Object::Real(-2.0))]), &doc);
    assert_eq!(p.line_width, Some(0.0));
}

/// Each key of Table 58 that an operator also sets is read and applied.
#[test]
fn test_each_line_parameter_is_read_and_applied() {
    let doc = doc();
    let p = ExtGStateParams::parse(
        &dict(&[
            ("LW", Object::Real(2.5)),
            ("LC", Object::Integer(1)),
            ("LJ", Object::Integer(2)),
            ("ML", Object::Integer(7)),
            (
                "D",
                Object::Array(vec![Object::Reference(ObjectRef::new(3, 0)), Object::Integer(1)]),
            ),
            ("RI", Object::Name("Saturation".into())),
            ("FL", Object::Integer(3)),
            (
                "Font",
                Object::Array(vec![Object::Reference(ObjectRef::new(9, 0)), Object::Integer(12)]),
            ),
        ]),
        &doc,
    );
    assert_eq!(p.line_width, Some(2.5));
    assert_eq!(p.line_cap, Some(1));
    assert_eq!(p.line_join, Some(2));
    assert_eq!(p.miter_limit, Some(7.0));
    assert_eq!(p.dash, Some((vec![4.0, 2.0], 1.0)), "the dash array resolved");
    assert_eq!(p.rendering_intent.as_deref(), Some("Saturation"));
    assert_eq!(p.flatness, Some(3.0));
    assert_eq!(p.font, Some((ObjectRef::new(9, 0), 12.0)));

    let mut gs = GraphicsState::new();
    p.apply(&mut gs);
    assert_eq!(gs.line_width, 2.5);
    assert_eq!((gs.line_cap, gs.line_join, gs.miter_limit), (1, 2, 7.0));
    assert_eq!(gs.dash_pattern, (vec![4.0, 2.0], 1.0));
    assert_eq!(gs.rendering_intent, "Saturation");
    assert_eq!(gs.flatness, 3.0);
}

/// Absent or malformed entries leave the state as it was.
#[test]
fn test_absent_and_malformed_entries_change_nothing() {
    let doc = doc();
    let p = ExtGStateParams::parse(
        &dict(&[
            ("LC", Object::Integer(5)),
            ("D", Object::Array(vec![Object::Integer(3)])),
            ("Font", Object::Array(vec![Object::Name("F1".into()), Object::Integer(12)])),
        ]),
        &doc,
    );
    assert_eq!(p, ExtGStateParams::default());
    let mut gs = GraphicsState::new();
    let before = format!("{gs:?}");
    p.apply(&mut gs);
    assert_eq!(format!("{gs:?}"), before);
}
