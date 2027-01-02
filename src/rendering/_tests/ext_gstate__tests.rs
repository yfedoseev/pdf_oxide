use super::*;
use std::collections::HashMap;

/// Minimal PDF document used purely as a `&PdfDocument` argument for
/// `parse_ext_g_state_inner`. The parser only calls `resolve_object`
/// on the input; when the input is already an inline dict (not a
/// `Reference`), that call short-circuits to a clone and never touches
/// the document's xref. So any successfully-parsed PDF is sufficient.
fn fixture_doc() -> PdfDocument {
    // Construct the smallest valid PDF that `from_bytes` will accept.
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"%PDF-1.4\n");
    let cat_off = buf.len();
    buf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages_off = buf.len();
    buf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let xref_off = buf.len();
    buf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
    buf.extend_from_slice(format!("{:010} 00000 n \n", cat_off).as_bytes());
    buf.extend_from_slice(format!("{:010} 00000 n \n", pages_off).as_bytes());
    buf.extend_from_slice(
        format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_off).as_bytes(),
    );
    PdfDocument::from_bytes(buf).expect("fixture PDF parses")
}

fn dict(entries: &[(&str, Object)]) -> Object {
    let mut m = HashMap::new();
    for (k, v) in entries {
        m.insert((*k).to_string(), v.clone());
    }
    Object::Dictionary(m)
}

/// §11.3.5, Table 136: in a `/BM` array the first name the reader
/// recognises is used, and `Compatible` is one, the same as Normal.
#[test]
fn blend_mode_array_takes_its_first_recognised_name() {
    let doc = fixture_doc();
    let bm = |names: &[&str]| {
        let obj = dict(&[(
            "BM",
            Object::Array(names.iter().map(|n| Object::Name(n.to_string())).collect()),
        )]);
        parse_ext_g_state_inner(&obj, &doc).unwrap().blend_mode
    };
    assert_eq!(bm(&["Compatible", "Multiply"]).as_deref(), Some("Normal"));
    assert_eq!(bm(&["NotAMode", "Multiply"]).as_deref(), Some("Multiply"));
    assert_eq!(bm(&["NotAMode"]).as_deref(), Some("Normal"));
    let name = dict(&[("BM", Object::Name("Compatible".into()))]);
    assert_eq!(
        parse_ext_g_state_inner(&name, &doc)
            .unwrap()
            .blend_mode
            .as_deref(),
        Some("Normal")
    );
}

#[test]
fn test_tk_is_read_and_applied_and_defaults_to_true() {
    let doc = fixture_doc();
    let mut gs = GraphicsState::new();
    assert!(gs.text_knockout, "§9.3.8: the initial value is true");
    assert!(!gs.alpha_is_shape, "Table 58: AIS is initially false");
    let ais = parse_ext_g_state_inner(&dict(&[("AIS", Object::Boolean(true))]), &doc).unwrap();
    assert_eq!(ais.alpha_is_shape, Some(true));
    let off = parse_ext_g_state_inner(&dict(&[("TK", Object::Boolean(false))]), &doc).unwrap();
    assert_eq!(off.text_knockout, Some(false));
    off.apply(&mut gs);
    assert!(!gs.text_knockout);
    // A state without /TK leaves it as it was.
    parse_ext_g_state_inner(&dict(&[("ca", Object::Real(0.5))]), &doc)
        .unwrap()
        .apply(&mut gs);
    assert!(!gs.text_knockout);
}

#[test]
fn parses_op_op_opm_from_extgstate_dict() {
    let obj = dict(&[
        ("OP", Object::Boolean(true)),
        ("op", Object::Boolean(false)),
        ("OPM", Object::Integer(1)),
    ]);
    let doc = fixture_doc();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.stroke_overprint, Some(true));
    assert_eq!(parsed.fill_overprint, Some(false));
    assert_eq!(parsed.overprint_mode, Some(1));
}

#[test]
fn op_without_op_sets_both_overprints() {
    // §11.7.4 / Table 128: "Specifying an OP entry sets both
    // parameters unless there is also an op entry in the same
    // graphics state parameter dictionary".
    let obj = dict(&[("OP", Object::Boolean(true))]);
    let doc = fixture_doc();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.stroke_overprint, Some(true));
    assert_eq!(parsed.fill_overprint, Some(true));
}

#[test]
fn op_without_op_uppercase_only_does_not_affect_stroke() {
    // /op is the non-stroking parameter only; /OP is absent so the
    // stroking overprint stays unset (caller falls back to gs default).
    let obj = dict(&[("op", Object::Boolean(true))]);
    let doc = fixture_doc();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.stroke_overprint, None);
    assert_eq!(parsed.fill_overprint, Some(true));
}

#[test]
fn opm_clamps_unknown_values_to_zero() {
    // §11.7.4: OPM is 0 or 1; any other value is undefined. We clamp
    // to 0 (standard mode) to preserve the spec-default behavior on
    // malformed PDFs.
    let obj = dict(&[("OPM", Object::Integer(42))]);
    let doc = fixture_doc();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.overprint_mode, Some(0));
}

#[test]
fn missing_overprint_keys_leave_options_none() {
    // Empty dict → no fields touched. Apply() is a no-op on the gs.
    let obj = dict(&[]);
    let doc = fixture_doc();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.stroke_overprint, None);
    assert_eq!(parsed.fill_overprint, None);
    assert_eq!(parsed.overprint_mode, None);
}

/// PDF whose xref carries primitive indirect objects we can reference
/// from a synthetic ExtGState dict.
///
///   3 0 obj  0.5            (real)
///   4 0 obj  true           (bool)
///   5 0 obj  1              (integer)
///   6 0 obj  /Multiply      (name)
///   7 0 obj  [/Multiply]    (array of names)
fn fixture_doc_with_indirect_values() -> PdfDocument {
    use crate::object::ObjectRef;
    let _ = ObjectRef::new(0, 0); // ensure the type is in scope for callers
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets: Vec<usize> = Vec::new();
    let mut emit = |buf: &mut Vec<u8>, body: &str| {
        let off = buf.len();
        buf.extend_from_slice(body.as_bytes());
        offsets.push(off);
    };
    emit(&mut buf, "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    emit(&mut buf, "2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    emit(&mut buf, "3 0 obj\n0.5\nendobj\n");
    emit(&mut buf, "4 0 obj\ntrue\nendobj\n");
    emit(&mut buf, "5 0 obj\n1\nendobj\n");
    emit(&mut buf, "6 0 obj\n/Multiply\nendobj\n");
    emit(&mut buf, "7 0 obj\n[/Multiply]\nendobj\n");
    let xref_off = buf.len();
    buf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for off in &offsets {
        buf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_off).as_bytes(),
    );
    PdfDocument::from_bytes(buf).expect("fixture PDF parses")
}

fn obj_ref(num: u32) -> Object {
    use crate::object::ObjectRef;
    Object::Reference(ObjectRef::new(num, 0))
}

// ISO 32000-1 §7.3.10 — any direct object value may be replaced by an
// indirect reference. The ExtGState parser MUST resolve indirect
// references for every value before reading the typed accessor, or
// PDFs that emit e.g. `/ca 3 0 R` silently fall back to defaults.
//
// These probes pin that resolution for every value the parser reads.
// Sensitivity-verify by reverting the resolved_value() call inside the
// parser to a bare `state_dict.get(...)`: every probe below fails
// because the typed accessor (.as_real / .as_bool / .as_integer /
// .as_name / .as_array) returns None on an unresolved Reference.

#[test]
fn resolves_indirect_fill_alpha() {
    let obj = dict(&[("ca", obj_ref(3))]); // 3 0 R → 0.5
    let doc = fixture_doc_with_indirect_values();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.fill_alpha, Some(0.5_f32));
}

#[test]
fn test_out_of_range_opacity_is_clamped_to_nearest_valid_value() {
    let doc = fixture_doc_with_indirect_values();
    let obj = dict(&[("ca", Object::Real(1.0000001)), ("CA", Object::Real(-0.5))]);
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.fill_alpha, Some(1.0));
    assert_eq!(parsed.stroke_alpha, Some(0.0));
    assert_eq!(clamp_opacity(f32::NAN), 1.0);
    assert_eq!(clamp_opacity(0.25), 0.25);
}

#[test]
fn resolves_indirect_stroke_alpha() {
    let obj = dict(&[("CA", obj_ref(3))]); // 3 0 R → 0.5
    let doc = fixture_doc_with_indirect_values();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.stroke_alpha, Some(0.5_f32));
}

#[test]
fn resolves_indirect_blend_mode_name() {
    let obj = dict(&[("BM", obj_ref(6))]); // 6 0 R → /Multiply
    let doc = fixture_doc_with_indirect_values();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.blend_mode.as_deref(), Some("Multiply"));
}

#[test]
fn resolves_indirect_blend_mode_array() {
    let obj = dict(&[("BM", obj_ref(7))]); // 7 0 R → [/Multiply]
    let doc = fixture_doc_with_indirect_values();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.blend_mode.as_deref(), Some("Multiply"));
}

#[test]
fn resolves_indirect_op_op_opm() {
    let obj = dict(&[
        ("OP", obj_ref(4)),  // 4 0 R → true
        ("op", obj_ref(4)),  // 4 0 R → true
        ("OPM", obj_ref(5)), // 5 0 R → 1
    ]);
    let doc = fixture_doc_with_indirect_values();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.stroke_overprint, Some(true));
    assert_eq!(parsed.fill_overprint, Some(true));
    assert_eq!(parsed.overprint_mode, Some(1));
}

#[test]
fn resolves_indirect_blend_mode_array_with_indirect_elements() {
    // PDFs in the wild emit `/BM [5 0 R 6 0 R]` where each element is
    // itself an indirect reference to a name object. §7.3.10 lets any
    // direct value be an indirect ref, including inside an array.
    // The parser must resolve each element before classifying.
    use crate::object::ObjectRef;
    let array_with_indirect_name = Object::Array(vec![
        Object::Reference(ObjectRef::new(6, 0)), // → /Multiply
    ]);
    let obj = dict(&[("BM", array_with_indirect_name)]);
    let doc = fixture_doc_with_indirect_values();
    let parsed = parse_ext_g_state_inner(&obj, &doc).expect("parses");
    assert_eq!(parsed.blend_mode.as_deref(), Some("Multiply"));
}

/// What a graphics state holds is copied for each thing painted: names, the backdrop and the
/// transfer function of a soft mask are bounded (§11.6.5.3, Table 144).
#[test]
fn test_what_a_state_holds_of_a_dictionary_is_bounded() {
    use crate::content::graphics_state::SoftMaskForm;
    let doc = fixture_doc();
    let long = dict(&[("BM", Object::Name("M".repeat(10_000)))]);
    let mode = parse_ext_g_state_inner(&long, &doc).unwrap().blend_mode;
    assert_eq!(mode, Some("M".repeat(4096)));

    crate::extractors::warnings::drain_global_warnings();
    let mask = |numbers: usize, samples: usize| -> SoftMaskForm {
        let Object::Dictionary(mut function) =
            dict(&[("C0", Object::Array(vec![Object::Integer(0); numbers]))])
        else {
            unreachable!("a dictionary")
        };
        function.insert("FunctionType".to_string(), Object::Integer(0));
        let function = Object::Stream {
            dict: function,
            data: vec![0; samples].into(),
        };
        let smask = dict(&[
            ("S", Object::Name("Luminosity".to_string())),
            ("G", Object::Reference(crate::object::ObjectRef::new(9, 0))),
            ("BC", Object::Array(vec![Object::Real(0.5); numbers])),
            ("TR", function),
        ]);
        match parse_ext_g_state_inner(&dict(&[("SMask", smask)]), &doc)
            .unwrap()
            .smask
        {
            Some(SoftMaskValue::Form(form)) => form,
            other => panic!("{other:?}"),
        }
    };
    let messages = || -> Vec<String> {
        let warnings = crate::extractors::warnings::drain_global_warnings();
        warnings
            .into_iter()
            .map(|warning| warning.message)
            .collect()
    };
    let small = mask(4, 1_000_000);
    assert_eq!(small.backdrop, Some(vec![0.5; 4]));
    assert!(small.transfer.is_some());
    assert_eq!(messages(), Vec::<String>::new());
    let large = mask(10_000, 1);
    assert_eq!(large.backdrop, Some(vec![0.5; 32]));
    assert!(large.transfer.is_none());
    assert_eq!(
        messages(),
        ["the transfer function of a soft mask takes more than 65536 bytes besides its samples; \
          the mask is used without it"]
    );
}
