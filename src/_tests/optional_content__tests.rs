use super::*;

/// A one-page document whose catalog carries `catalog_extra`, with
/// `extra` objects numbered from 4.
fn doc_with(catalog_extra: &str, extra: &[&str]) -> PdfDocument {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
    ];
    objects.extend(extra.iter().map(|e| e.to_string()));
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
    PdfDocument::from_bytes(pdf).unwrap()
}

/// A visibility expression whose operands are shared references — each
/// level `[/And next next next]`, fourteen levels down to one group — is
/// evaluated once per operand, not once per path (3^14 paths), and its
/// value is right with the group on and with it off.
#[test]
fn test_a_visibility_expression_with_shared_operands_is_evaluated_once_each() {
    // Object 4 is the group; 5 is the top level, each level names the next
    // three times, and the last names the group.
    let mut extra = vec!["<< /Type /OCG /Name (Layer) >>".to_string()];
    for level in 0..14 {
        let next = if level == 13 { 4 } else { 6 + level };
        extra.push(format!("[/And {next} 0 R {next} 0 R {next} 0 R]"));
    }
    let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
    let doc = doc_with("", &extra);
    let top = Object::Reference(ObjectRef::new(5, 0));
    let started = crate::test_clock::thread_cpu();
    assert!(evaluate_visibility_expression(&top, &doc, &HashSet::new()));
    let off: HashSet<String> = [group_key(ObjectRef::new(4, 0))].into_iter().collect();
    assert!(!evaluate_visibility_expression(&top, &doc, &off));
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(2),
        "{:?}",
        crate::test_clock::thread_cpu().saturating_sub(started)
    );
}

/// Table 101: an absent `/Intent` is `/View`; §8.11.2.3: an empty array
/// is no intent.
#[test]
fn intent_names_default_only_when_absent() {
    let doc = doc_with("", &[]);
    assert_eq!(intent_names(None, &doc), vec!["View".to_string()]);
    assert!(intent_names(Some(&Object::Array(vec![])), &doc).is_empty());
    assert_eq!(
        intent_names(Some(&Object::Name("Design".into())), &doc),
        vec!["Design".to_string()]
    );
}

/// Table 101: an alternate configuration's `/BaseState /Unchanged` starts
/// from the default configuration's state, which its `/ON` and `/OFF`
/// then change; `/ON` starts from every group on.
#[test]
fn test_alternate_configuration_starts_from_its_base_state() {
    let doc = doc_with(
        "/OCProperties << /OCGs [4 0 R 5 0 R 6 0 R] /D << /OFF [4 0 R] >> \
             /Configs [ << /Name (Keep) /BaseState /Unchanged /ON [4 0 R] /OFF [5 0 R] >> \
             << /Name (Fresh) /OFF [6 0 R] >> ] >>",
        &[
            "<< /Type /OCG /Name (A) >>",
            "<< /Type /OCG /Name (B) >>",
            "<< /Type /OCG /Name (C) >>",
        ],
    );
    let names = |name: Option<&str>| {
        let mut off: Vec<String> = config_off(&doc, name, false).unwrap().into_iter().collect();
        off.sort();
        off
    };
    assert_eq!(names(None), ["A"]);
    assert_eq!(names(Some("Keep")), ["B"]);
    assert_eq!(names(Some("Fresh")), ["C"]);
    assert!(config_off(&doc, Some("Missing"), false).is_err());
}

/// A document with no optional content has no configuration to name.
#[test]
fn test_naming_a_configuration_without_optional_content_is_an_error() {
    let doc = doc_with("", &[]);
    assert!(config_off(&doc, None, false).unwrap().is_empty());
    assert!(config_off(&doc, Some("Any"), false).is_err());
}

/// §7.3.10: an indirect `/BaseState /OFF` turns every group off.
#[test]
fn indirect_base_state_is_resolved() {
    let doc = doc_with(
        "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /BaseState 6 0 R /ON [4 0 R] >> >>",
        &[
            "<< /Type /OCG /Name (A) >>",
            "<< /Type /OCG /Name (B) >>",
            "/OFF",
        ],
    );
    let off = default_off(&doc, false);
    assert!(off.iter().any(|n| n.contains('B')), "{off:?}");
    assert!(!off.iter().any(|n| n.contains('A')), "{off:?}");
    let config =
        HashMap::from([("BaseState".to_string(), Object::Reference(ObjectRef::new(6, 0)))]);
    assert_eq!(read_config(&config, &doc).base_state, "OFF");
}

/// Table 101 /AS: a View usage application turns its groups off or on
/// from their /Usage /View /ViewState; a group it does not list, and an
/// application for another event, change nothing.
#[test]
fn test_apply_view_usage_sets_listed_groups_from_their_view_state() {
    let doc = doc_with(
        "/OCProperties << /OCGs [4 0 R 5 0 R 6 0 R] /D << /OFF [6 0 R] /AS [\
             << /Event /View /Category [/View] /OCGs [4 0 R 6 0 R] >> \
             << /Event /Print /Category [/Print] /OCGs [5 0 R] >>] >> >>",
        &[
            "<< /Type /OCG /Name (A) /Usage << /View << /ViewState /OFF >> >> >>",
            "<< /Type /OCG /Name (B) /Usage << /View << /ViewState /OFF >> >> >>",
            "<< /Type /OCG /Name (C) /Usage << /View << /ViewState /ON >> >> >>",
        ],
    );
    let mut off = default_off_groups(&doc);
    apply_view_usage(&doc, &mut off);
    assert!(off.contains(&group_key(ObjectRef::new(4, 0))), "{off:?}");
    assert!(!off.contains(&group_key(ObjectRef::new(5, 0))), "{off:?}");
    assert!(!off.contains(&group_key(ObjectRef::new(6, 0))), "{off:?}");
}

/// §8.11.2.3: a group whose intent the configuration does not use has no
/// effect on visibility, so a membership policy leaves it out instead of
/// counting it as on.
#[test]
fn test_a_membership_policy_leaves_out_a_group_the_configuration_does_not_use() {
    let doc = doc_with(
        "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /OFF [4 0 R] >> >>",
        &[
            "<< /Type /OCG /Name (Viewed) >>",
            "<< /Type /OCG /Name (Designed) /Intent /Design >>",
            "<< /Type /OCMD /OCGs [4 0 R 5 0 R] /P /AllOff >>",
            "<< /Type /OCMD /OCGs [4 0 R 5 0 R] /P /AnyOn >>",
            "<< /Type /OCMD /OCGs 5 0 R /P /AllOn >>",
        ],
    );
    let off = default_off_groups(&doc);
    let hidden =
        |id: u32| annotation_is_excluded(&Object::Reference(ObjectRef::new(id, 0)), &doc, &off);
    // The only group that takes part is off: /AllOff holds, /AnyOn does not.
    assert!(!hidden(6), "a group outside the intent was counted as on for /AllOff");
    assert!(hidden(7), "a group outside the intent was counted as on for /AnyOn");
    // No group takes part: the policy has nothing to hide by.
    assert!(!hidden(8));
}

/// §7.3.10: a membership dictionary's /P and /OCGs may be indirect.
#[test]
fn test_an_indirect_policy_and_group_list_are_read() {
    let doc = doc_with(
        "/OCProperties << /OCGs [4 0 R 5 0 R] /D << /OFF [5 0 R] >> >>",
        &[
            "<< /Type /OCG /Name (A) >>",
            "<< /Type /OCG /Name (B) >>",
            "/AllOn",
            "[4 0 R 5 0 R]",
            "<< /Type /OCMD /OCGs [4 0 R 5 0 R] /P 6 0 R >>",
            "<< /Type /OCMD /OCGs 7 0 R /P /AllOn >>",
        ],
    );
    let off = default_off_groups(&doc);
    let hidden =
        |id: u32| annotation_is_excluded(&Object::Reference(ObjectRef::new(id, 0)), &doc, &off);
    assert!(hidden(8), "/P /AllOn through a reference was read as /AnyOn");
    assert!(hidden(9), "/OCGs through a reference was read as no group");
}

/// §8.11.2.2: an OCMD whose /VE hides an on group hides an annotation
/// even when no group is off.
#[test]
fn test_annotation_ocmd_hides_with_no_group_off() {
    let doc = doc_with("", &["<< /Type /OCG /Name (A) >>"]);
    let ocmd = Object::Dictionary(HashMap::from([
        ("Type".to_string(), Object::Name("OCMD".into())),
        (
            "VE".to_string(),
            Object::Array(vec![
                Object::Name("Not".into()),
                Object::Reference(ObjectRef::new(4, 0)),
            ]),
        ),
    ]));
    assert!(annotation_is_excluded(&ocmd, &doc, &HashSet::new()));
}

#[test]
fn decode_utf16be_bom() {
    // FE FF "Layer"
    let bytes = b"\xFE\xFF\x00L\x00a\x00y\x00e\x00r";
    assert_eq!(decode_pdf_text_string(bytes), "Layer");
}

#[test]
fn decode_utf16le_bom() {
    // FF FE "Layer"
    let bytes = b"\xFF\xFEL\x00a\x00y\x00e\x00r\x00";
    assert_eq!(decode_pdf_text_string(bytes), "Layer");
}

#[test]
fn decode_utf8_ascii() {
    assert_eq!(decode_pdf_text_string(b"Hello"), "Hello");
}

#[test]
fn decode_pdfdoc_fallback() {
    // 0x85 in PDFDocEncoding = U+2013 (endash)
    assert_eq!(decode_pdf_text_string(&[0x85]), "\u{2013}");
}

#[test]
fn ocg_name_is_excluded_matches_name_token() {
    let mut excluded = HashSet::new();
    excluded.insert("Watermark".to_string());
    assert!(ocg_name_is_excluded(&Object::Name("Watermark".into()), &excluded));
    assert!(!ocg_name_is_excluded(&Object::Name("Other".into()), &excluded));
}

#[test]
fn ocg_name_is_excluded_matches_utf16le_string() {
    let mut excluded = HashSet::new();
    excluded.insert("Layer".to_string());
    let bytes: Vec<u8> = b"\xFF\xFEL\x00a\x00y\x00e\x00r\x00".to_vec();
    assert!(ocg_name_is_excluded(&Object::String(bytes), &excluded));
}

#[test]
fn policy_default_is_any_on() {
    assert_eq!(OcmdPolicy::from_name("nonsense"), OcmdPolicy::AnyOn);
    assert_eq!(OcmdPolicy::from_name("AnyOn"), OcmdPolicy::AnyOn);
    assert_eq!(OcmdPolicy::from_name("AllOn"), OcmdPolicy::AllOn);
    assert_eq!(OcmdPolicy::from_name("AnyOff"), OcmdPolicy::AnyOff);
    assert_eq!(OcmdPolicy::from_name("AllOff"), OcmdPolicy::AllOff);
}

fn names(slice: &[&str]) -> Vec<(Option<ObjectRef>, HashMap<String, Object>)> {
    slice
        .iter()
        .map(|s| (None, HashMap::from([("Name".to_string(), Object::Name((*s).into()))])))
        .collect()
}

#[test]
fn policy_any_on_hides_when_all_excluded() {
    let mut excluded = HashSet::new();
    excluded.insert("A".to_string());
    excluded.insert("B".to_string());

    // both off -> hidden
    assert!(ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AnyOn, &excluded));
    // one on -> visible
    assert!(!ocmd_is_hidden(&names(&["A", "C"]), OcmdPolicy::AnyOn, &excluded));
}

#[test]
fn policy_all_on_hides_when_any_excluded() {
    let mut excluded = HashSet::new();
    excluded.insert("A".to_string());

    // any off -> hidden
    assert!(ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AllOn, &excluded));
    // all on -> visible
    assert!(!ocmd_is_hidden(&names(&["C", "B"]), OcmdPolicy::AllOn, &excluded));
}

#[test]
fn policy_any_off_hides_when_all_on() {
    let mut excluded = HashSet::new();
    excluded.insert("A".to_string());

    // some off -> visible
    assert!(!ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AnyOff, &excluded));
    // all on -> hidden
    assert!(ocmd_is_hidden(&names(&["B", "C"]), OcmdPolicy::AnyOff, &excluded));
}

#[test]
fn policy_all_off_hides_when_any_on() {
    let mut excluded = HashSet::new();
    excluded.insert("A".to_string());
    excluded.insert("B".to_string());

    // any on -> hidden
    assert!(ocmd_is_hidden(&names(&["A", "C"]), OcmdPolicy::AllOff, &excluded));
    // all off -> visible
    assert!(!ocmd_is_hidden(&names(&["A", "B"]), OcmdPolicy::AllOff, &excluded));
}

#[test]
fn empty_ocgs_is_not_hidden() {
    let excluded = HashSet::new();
    assert!(!ocmd_is_hidden(&[], OcmdPolicy::AnyOn, &excluded));
    assert!(!ocmd_is_hidden(&[], OcmdPolicy::AllOn, &excluded));
    assert!(!ocmd_is_hidden(&[], OcmdPolicy::AnyOff, &excluded));
    assert!(!ocmd_is_hidden(&[], OcmdPolicy::AllOff, &excluded));
}
