use super::*;

/// An empty document to resolve spaces in.
fn doc() -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

fn name(n: &str) -> Object {
    Object::Name(n.to_string())
}

fn rgb(c: Option<ReportedColor>) -> (f32, f32, f32) {
    c.expect("a colour").rgb
}

fn plan(doc: &PdfDocument, space: &Object) -> ColorSpacePlan {
    ColorSpacePlan::build(Some(doc), space).expect("a plan")
}

/// Every plan built for one document compiles into the document's one
/// set of caches, so a profile shared by many pages, passes and threads
/// is compiled once; another document's plans have their own.
#[test]
fn test_every_colour_plan_of_a_document_shares_the_documents_caches() {
    let caches = |p: &ColorSpacePlan| match p {
        ColorSpacePlan::Space(plan) => std::sync::Arc::clone(&plan.caches),
        ColorSpacePlan::NoColour => panic!("a space"),
    };
    let one = doc();
    let other = doc();
    let rgb = plan(&one, &name("DeviceRGB"));
    let cmyk = plan(&one, &name("DeviceCMYK"));
    let elsewhere = plan(&other, &name("DeviceRGB"));
    assert!(std::sync::Arc::ptr_eq(&caches(&rgb), &caches(&cmyk)));
    assert!(!std::sync::Arc::ptr_eq(&caches(&rgb), &caches(&elsewhere)));
}

/// The initial colour a plan keeps is the colour its initial components
/// convert to (§8.6.8: black, `0 0 0 1`, for DeviceCMYK), the same at
/// every asking.
#[test]
fn test_the_initial_colour_kept_is_the_converted_initial_components() {
    let doc = doc();
    let cmyk = plan(&doc, &name("DeviceCMYK"));
    let expected = cmyk.convert(Some(&doc), &[0.0, 0.0, 0.0, 1.0]);
    assert!(expected.is_some());
    assert_eq!(cmyk.initial(Some(&doc)), expected);
    assert_eq!(cmyk.initial(Some(&doc)), expected);
}

#[test]
fn test_a_lab_space_starts_at_the_value_nearest_zero_inside_its_range() {
    let doc = doc();
    let lab = |range: &str| {
        let mut d = std::collections::HashMap::new();
        d.insert(
            "WhitePoint".to_string(),
            Object::Array(vec![Object::Real(0.9505), Object::Real(1.0), Object::Real(1.089)]),
        );
        let nums: Vec<Object> = range
            .split(' ')
            .map(|n| Object::Real(n.parse().unwrap()))
            .collect();
        d.insert("Range".to_string(), Object::Array(nums));
        plan(&doc, &Object::Array(vec![name("Lab"), Object::Dictionary(d)]))
    };
    let d = Some(&doc);
    let narrow = lab("10 100 -100 100");
    assert_eq!(narrow.initial(d), narrow.convert(d, &[0.0, 10.0, 0.0]));
    let below = lab("-100 -20 -100 100");
    assert_eq!(below.initial(d), below.convert(d, &[0.0, -20.0, 0.0]));
    let wide = lab("-100 100 -100 100");
    assert_eq!(wide.initial(d), wide.convert(d, &[0.0, 0.0, 0.0]));
}

#[test]
fn test_device_spaces_and_their_abbreviations() {
    let doc = doc();
    let d = Some(&doc);
    assert_eq!(rgb(plan(&doc, &name("DeviceGray")).convert(d, &[0.25])), (0.25, 0.25, 0.25));
    assert_eq!(rgb(plan(&doc, &name("G")).convert(d, &[0.25])), (0.25, 0.25, 0.25));
    assert_eq!(rgb(plan(&doc, &name("RGB")).convert(d, &[1.0, 0.0, 0.5])), (1.0, 0.0, 0.5));
    let cmyk = plan(&doc, &name("DeviceCMYK"))
        .convert(d, &[0.0, 0.0, 0.0, 1.0])
        .unwrap();
    assert_eq!(cmyk.cmyk, Some((0.0, 0.0, 0.0, 1.0)));
}

#[test]
fn test_indexed_clamps_the_index_into_its_table() {
    let doc = doc();
    let d = Some(&doc);
    let space = Object::Array(vec![
        name("Indexed"),
        name("DeviceRGB"),
        Object::Integer(1),
        Object::String(vec![255, 0, 0, 0, 0, 255]),
    ]);
    let p = plan(&doc, &space);
    assert_eq!(rgb(p.convert(d, &[0.0])), (1.0, 0.0, 0.0));
    assert_eq!(rgb(p.convert(d, &[7.0])), (0.0, 0.0, 1.0));
    assert_eq!(rgb(p.initial(d)), (1.0, 0.0, 0.0));
}

#[test]
fn test_pattern_and_the_none_colorant_have_no_colour() {
    let doc = doc();
    let d = Some(&doc);
    assert!(plan(&doc, &name("Pattern")).convert(d, &[1.0]).is_none());
    let none = Object::Array(vec![
        name("Separation"),
        name("None"),
        name("DeviceGray"),
        Object::Null,
    ]);
    assert!(plan(&doc, &none).convert(d, &[1.0]).is_none());
    let all_none = Object::Array(vec![
        name("DeviceN"),
        Object::Array(vec![name("None"), name("None")]),
        name("DeviceGray"),
        Object::Null,
    ]);
    assert!(matches!(plan(&doc, &all_none), ColorSpacePlan::NoColour));
}

/// A space nested past the engine's bound — one that names itself, in
/// effect — is not resolved without end, and gives no reported colour:
/// the engine could only approximate it.
#[test]
fn test_a_space_nested_past_the_bound_has_no_reported_colour() {
    let doc = doc();
    let mut space = name("DeviceGray");
    for _ in 0..20 {
        space = Object::Array(vec![
            name("Indexed"),
            space,
            Object::Integer(0),
            Object::String(vec![0]),
        ]);
    }
    assert_eq!(plan(&doc, &space).convert(Some(&doc), &[0.0]), None);
    let shallow = Object::Array(vec![
        name("Indexed"),
        name("DeviceGray"),
        Object::Integer(0),
        Object::String(vec![0]),
    ]);
    assert_eq!(rgb(plan(&doc, &shallow).convert(Some(&doc), &[0.0])), (0.0, 0.0, 0.0));
}

/// A tint transform is evaluated once for each tint a page sets, however
/// often it sets it, and each glyph still takes its own tint's colour.
#[test]
fn test_a_tint_transform_is_evaluated_once_for_each_tint() {
    let program = "{ 0 0 0 4 -1 roll }";
    let mut content = String::from("BT /F1 12 Tf 72 700 Td /CS0 cs ");
    for i in 0..200 {
        content.push_str(&format!("{} scn (x) Tj ", (i % 4) as f32 / 4.0));
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 4 0 R >> /ColorSpace << /CS0 [/Separation /Black \
             /DeviceCMYK 6 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1] /Length {} >>\nstream\n{program}\nendstream",
            program.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let doc = crate::PdfDocument::from_bytes(pdf).unwrap();
    crate::color::space::reset_tint_evaluations();
    let chars = doc.extract_chars(0).unwrap();
    // The four tints, and the initial colour `cs` sets.
    assert_eq!(crate::color::space::tint_evaluations(), 5);
    let mut by_x: Vec<_> = chars.iter().collect();
    by_x.sort_by(|a, b| a.origin_x.total_cmp(&b.origin_x));
    assert!(by_x.len() > 8);
    for (i, c) in by_x.iter().enumerate() {
        assert_eq!(c.color, by_x[i % 4].color, "glyph {i}");
    }
    assert_ne!(by_x[0].color, by_x[2].color);
}

/// A page that sets the same Separation space many times and calls `scn`
/// on every glyph compiles its tint transform once: the plan is resolved
/// once per name and evaluated after.
#[test]
fn test_a_tint_transform_is_prepared_once_however_often_it_is_used() {
    let program = "{ 0 0 0 4 -1 roll }";
    let mut content = String::from("BT /F1 12 Tf 72 700 Td ");
    for i in 0..50 {
        content.push_str("/CS0 cs ");
        for _ in 0..20 {
            content.push_str(&format!("{} scn (x) Tj ", (i % 10) as f32 / 10.0));
        }
    }
    content.push_str("ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 4 0 R >> /ColorSpace << /CS0 [/Separation /Black \
             /DeviceCMYK 6 0 R] >> >> >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1] /Length {} >>\nstream\n{program}\nendstream",
            program.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
    let doc = crate::PdfDocument::from_bytes(pdf).unwrap();
    let before = crate::functions::compile_count();
    let chars = doc.extract_chars(0).unwrap();
    assert!(!chars.is_empty());
    assert_eq!(crate::functions::compile_count() - before, 1);
}
