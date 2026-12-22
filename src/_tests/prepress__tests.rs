use super::*;

fn pdf_with_page_entries(page_extra: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] {page_extra} >>"),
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
    pdf
}

#[test]
fn box_styles_are_read_with_their_defaults() {
    let doc = PdfDocument::from_bytes(pdf_with_page_entries(
        "/BoxColorInfo << /TrimBox << /C [1 0 0] /W 2 /S /D /D [4 2] >> /ArtBox << >> >>",
    ))
    .unwrap();
    let info = doc.page_box_color_info(0).unwrap().expect("info");
    let trim = info.trim_box.expect("trim");
    assert_eq!(trim.color, [1.0, 0.0, 0.0]);
    assert_eq!(trim.width, 2.0);
    assert_eq!(trim.style, GuidelineStyle::Dashed);
    assert_eq!(trim.dash, vec![4.0, 2.0]);
    let art = info.art_box.expect("art");
    assert_eq!(art.color, [0.0, 0.0, 0.0]);
    assert_eq!(art.width, 1.0);
    assert_eq!(art.style, GuidelineStyle::Solid);
    assert_eq!(art.dash, vec![3.0]);
    assert!(info.crop_box.is_none() && info.bleed_box.is_none());
}

#[test]
fn a_page_without_box_colour_information_has_none() {
    let doc = PdfDocument::from_bytes(pdf_with_page_entries("")).unwrap();
    assert!(doc.page_box_color_info(0).unwrap().is_none());
}

#[test]
fn a_hostile_style_falls_back_to_the_defaults() {
    let doc = PdfDocument::from_bytes(pdf_with_page_entries(
        "/BoxColorInfo << /TrimBox << /C [5 -3] /W -4 /D [-1 2] >> >>",
    ))
    .unwrap();
    let trim = doc
        .page_box_color_info(0)
        .unwrap()
        .unwrap()
        .trim_box
        .unwrap();
    assert_eq!(trim.color, [0.0, 0.0, 0.0]);
    assert_eq!(trim.width, 1.0);
    assert_eq!(trim.dash, vec![3.0]);
}

fn doc() -> PdfDocument {
    PdfDocument::from_bytes(pdf_with_page_entries("")).unwrap()
}

fn dict(entries: Vec<(&str, Object)>) -> HashMap<String, Object> {
    entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

#[test]
fn a_printer_marks_style_and_colorants_are_read() {
    let separation = Object::Array(vec![
        Object::Name("Separation".into()),
        Object::Name("Spot".into()),
    ]);
    let form = dict(vec![
        ("MarkStyle", Object::String(b"Colour bar".to_vec())),
        ("Colorants", Object::Dictionary(dict(vec![("Spot", separation.clone())]))),
    ]);
    let mark = PrinterMarkForm::from_form(&form, &doc());
    assert_eq!(mark.mark_style.as_deref(), Some("Colour bar"));
    assert_eq!(mark.colorants.get("Spot"), Some(&separation));
}

#[test]
fn a_trap_network_annotation_and_appearance_are_read() {
    let annot = dict(vec![
        ("LastModified", Object::String(b"D:20200101000000Z".to_vec())),
        ("FontFauxing", Object::Array(vec![Object::Null, Object::Null])),
        ("AnnotStates", Object::Array(vec![Object::Name("On".into()), Object::Null])),
    ]);
    let t = TrapNetworkAnnotation::from_annotation(&annot, &doc());
    assert_eq!(t.last_modified.as_deref(), Some("D:20200101000000Z"));
    assert_eq!(t.fauxed_fonts, 2);
    assert_eq!(t.annot_states, Some(vec![Some("On".to_string()), None]));
    assert!(t.version_objects.is_none());
    let stream = dict(vec![
        ("PCM", Object::Name("DeviceCMYK".into())),
        ("SeparationColorNames", Object::Array(vec![Object::Name("Spot1".into())])),
        ("TrapStyles", Object::String(b"Default traps".to_vec())),
    ]);
    let a = TrapNetworkAppearance::from_stream(&stream, &doc());
    assert_eq!(a.process_colour_model.as_deref(), Some("DeviceCMYK"));
    assert_eq!(a.separation_color_names, vec!["Spot1".to_string()]);
    assert_eq!(a.trap_styles.as_deref(), Some("Default traps"));
}

#[test]
fn an_opi_dictionary_prefers_version_two_and_keeps_the_rest() {
    let v2 = dict(vec![
        ("Version", Object::Real(2.0)),
        ("MainImage", Object::String(b"hires.tif".to_vec())),
        ("Size", Object::Array(vec![Object::Integer(800), Object::Integer(600)])),
        ("Overprint", Object::Boolean(true)),
        ("Inks", Object::Name("full_color".into())),
    ]);
    let v13 = dict(vec![("ID", Object::String(b"old".to_vec()))]);
    let xobject = dict(vec![(
        "OPI",
        Object::Dictionary(dict(vec![
            ("2.0", Object::Dictionary(v2)),
            ("1.3", Object::Dictionary(v13)),
        ])),
    )]);
    let opi = OpiDictionary::from_xobject(&xobject, &doc()).expect("opi");
    assert_eq!(opi.version, OpiVersion::V2_0);
    assert_eq!(opi.image_name.as_deref(), Some("hires.tif"));
    assert_eq!(opi.size, Some([800.0, 600.0]));
    assert_eq!(opi.overprint, Some(true));
    assert!(opi.other.contains_key("Inks") && opi.other.contains_key("Version"));
    assert!(OpiDictionary::from_xobject(&dict(vec![]), &doc()).is_none());
}
