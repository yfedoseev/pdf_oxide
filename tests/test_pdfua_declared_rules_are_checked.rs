//! The PDF/UA rules a program can decide are checked, and the ones that need
//! a reviewer's judgement are reported unchecked with a reason.
//!
//! Twenty-three declared rules were never evaluated. Those that rest on the
//! file's objects — role mapping, the nesting of lists and tables, header
//! cells named by `/Headers`, field descriptions, link targets, media clip
//! descriptions and Unicode mapping — are now checked; each is raised by a
//! document that breaks it and not by one that keeps it.

mod common;

use pdf_oxide::compliance::{
    unchecked_ua_rule_reason, validate_pdf_ua, ComplianceStatus, PdfUaLevel, PdfUaValidator,
    UaErrorCode, PDFUA_UNCHECKED_RULES,
};
use pdf_oxide::PdfDocument;

/// A tagged one-page document. Objects: catalog (1, with `catalog_extra`),
/// page tree (2), page (3, with `page_extra`), content (4, `content`),
/// structure tree root (5, with `root_extra`, children `6 0 R`), and
/// `objects` from 6 on.
fn tagged(
    catalog_extra: &str,
    page_extra: &str,
    content: &str,
    root_extra: &str,
    objects: &[String],
) -> Vec<u8> {
    let mut all = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /Lang (en) \
             /StructTreeRoot 5 0 R {catalog_extra} >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
             /StructParents 0 {page_extra} >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!("<< /Type /StructTreeRoot /K [6 0 R] {root_extra} >>"),
    ];
    all.extend_from_slice(objects);
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in all.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = all.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A structure tree of elements: `(type, children)`, element `i` being
/// object `6 + i`, its children named by index.
fn tree(elements: &[(&str, &[usize])]) -> Vec<String> {
    elements
        .iter()
        .map(|(ty, kids)| {
            let kids: Vec<String> = kids.iter().map(|k| format!("{} 0 R", 6 + k)).collect();
            format!("<< /Type /StructElem /S /{ty} /Pg 3 0 R /K [{}] >>", kids.join(" "))
        })
        .collect()
}

fn count(pdf: Vec<u8>, code: UaErrorCode) -> usize {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    validate_pdf_ua(&doc, PdfUaLevel::Ua1)
        .expect("validate")
        .errors
        .iter()
        .filter(|e| e.code == code)
        .count()
}

fn structure(root_extra: &str, elements: &[(&str, &[usize])]) -> Vec<u8> {
    tagged("", "", "", root_extra, &tree(elements))
}

#[test]
fn test_a_custom_type_without_a_role_mapping_is_reported() {
    let code = UaErrorCode::MissingRoleMapping;
    let mapped = structure("/RoleMap << /Para /P >>", &[("Document", &[1]), ("Para", &[])]);
    assert_eq!(count(mapped, code), 0);
    let unmapped = structure("", &[("Document", &[1]), ("Para", &[])]);
    assert_eq!(count(unmapped, code), 1);
    let to_custom = structure("/RoleMap << /Para /Body >>", &[("Document", &[1]), ("Para", &[])]);
    assert_eq!(count(to_custom, code), 1);
}

#[test]
fn test_a_remapped_standard_type_or_a_mapping_cycle_is_reported() {
    let code = UaErrorCode::InvalidStructureType;
    let ok = structure("/RoleMap << /Para /P >>", &[("Document", &[1]), ("Para", &[])]);
    assert_eq!(count(ok, code), 0);
    let remapped = structure("/RoleMap << /Span /P >>", &[("Document", &[1]), ("P", &[])]);
    assert_eq!(count(remapped, code), 1);
    let cycle = structure("/RoleMap << /Aa /Bb /Bb /Aa >>", &[("Document", &[1]), ("Aa", &[])]);
    assert_eq!(count(cycle, code), 1);
}

#[test]
fn test_list_items_are_marked_and_a_nested_list_is_not_directly_in_an_item() {
    let good: &[(&str, &[usize])] = &[
        ("L", &[1]),
        ("LI", &[2, 3]),
        ("Lbl", &[]),
        ("LBody", &[4]),
        ("L", &[5]),
        ("LI", &[6]),
        ("LBody", &[]),
    ];
    assert_eq!(count(structure("", good), UaErrorCode::ListItemsNotMarked), 0);
    assert_eq!(count(structure("", good), UaErrorCode::NestedListInvalid), 0);
    let paragraph_item = structure("", &[("L", &[1]), ("P", &[])]);
    assert_eq!(count(paragraph_item, UaErrorCode::ListItemsNotMarked), 1);
    let loose_item = structure("", &[("Div", &[1]), ("LI", &[])]);
    assert_eq!(count(loose_item, UaErrorCode::ListItemsNotMarked), 1);
    let list_in_item = structure("", &[("L", &[1]), ("LI", &[2]), ("L", &[3]), ("LI", &[])]);
    assert_eq!(count(list_in_item, UaErrorCode::NestedListInvalid), 1);
}

#[test]
fn test_table_elements_nest_as_tables_define() {
    let good: &[(&str, &[usize])] = &[("Table", &[1]), ("TR", &[2, 3]), ("TH", &[]), ("TD", &[])];
    assert_eq!(count(structure("", good), UaErrorCode::InvalidStructureNesting), 0);
    assert_eq!(count(structure("", good), UaErrorCode::TableDataNotTd), 0);
    let row_without_table = structure("", &[("Div", &[1]), ("TR", &[2]), ("TD", &[])]);
    assert_eq!(count(row_without_table, UaErrorCode::InvalidStructureNesting), 1);
    let cell_without_row = structure("", &[("Table", &[1]), ("TD", &[])]);
    assert!(count(cell_without_row, UaErrorCode::InvalidStructureNesting) >= 1);
    let paragraph_in_row = structure("", &[("Table", &[1]), ("TR", &[2]), ("P", &[])]);
    assert_eq!(count(paragraph_in_row, UaErrorCode::TableDataNotTd), 1);
    let toc_item = structure("", &[("Div", &[1]), ("TOCI", &[])]);
    assert_eq!(count(toc_item, UaErrorCode::InvalidStructureNesting), 1);
}

#[test]
fn test_headers_naming_a_data_cell_are_reported_as_a_header_not_tagged_th() {
    let table = |header_id: &str| {
        tagged(
            "",
            "",
            "",
            "",
            &[
                "<< /Type /StructElem /S /Table /P 5 0 R /K [7 0 R] >>".to_string(),
                "<< /Type /StructElem /S /TR /P 6 0 R /K [8 0 R 9 0 R 10 0 R] >>".to_string(),
                "<< /Type /StructElem /S /TH /P 7 0 R /ID (h1) >>".to_string(),
                "<< /Type /StructElem /S /TD /P 7 0 R /ID (d1) >>".to_string(),
                format!("<< /Type /StructElem /S /TD /P 7 0 R /A << /O /Table /Headers [({header_id})] >> >>"),
            ],
        )
    };
    assert_eq!(count(table("h1"), UaErrorCode::TableHeaderNotTh), 0);
    assert_eq!(count(table("d1"), UaErrorCode::TableHeaderNotTh), 1);
}

/// A form with one text field (object 7) whose widget is tagged in a Form
/// element (6) with `alt`; the field has `field_extra`.
fn form(field_extra: &str, alt: &str) -> Vec<u8> {
    tagged(
        "/AcroForm << /Fields [7 0 R] >>",
        "/Annots [7 0 R] /Tabs /S",
        "",
        "/ParentTree << /Nums [0 [] 1 6 0 R] >>",
        &[
            format!("<< /Type /StructElem /S /Form /P 5 0 R /Pg 3 0 R {alt} /K << /Type /OBJR /Obj 7 0 R >> >>"),
            format!(
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect [10 10 90 30] \
                 /StructParent 1 /AP << /N 8 0 R >> {field_extra} >>"
            ),
            "<< /Type /XObject /Subtype /Form /BBox [0 0 80 20] /Length 0 >>\nstream\n\nendstream".to_string(),
        ],
    )
}

#[test]
fn test_a_field_without_tooltip_or_alternate_description_is_reported() {
    let code = UaErrorCode::FormFieldMissingTooltip;
    assert_eq!(count(form("/TU (Full name)", ""), code), 0);
    assert_eq!(count(form("", "/Alt (Full name)"), code), 0);
    assert_eq!(count(form("", ""), code), 1);
}

#[test]
fn test_a_link_without_a_target_is_reported() {
    let link = |target: &str| {
        tagged(
            "",
            &format!(
                "/Annots [<< /Type /Annot /Subtype /Link /Rect [0 0 5 5] /Contents (next) {target} >>]"
            ),
            "",
            "",
            &tree(&[("P", &[])]),
        )
    };
    assert_eq!(count(link("/Dest [3 0 R /Fit]"), UaErrorCode::LinkNoDestination), 0);
    assert_eq!(
        count(
            link("/A << /S /URI /URI (https://example.org) >>"),
            UaErrorCode::LinkNoDestination
        ),
        0
    );
    assert_eq!(count(link(""), UaErrorCode::LinkNoDestination), 1);
}

#[test]
fn test_a_media_clip_without_content_type_or_description_is_reported() {
    let screen = |clip: &str| {
        tagged(
            "",
            &format!(
                "/Annots [<< /Type /Annot /Subtype /Screen /Rect [0 0 50 50] /Contents (clip) \
                 /A << /S /Rendition /OP 0 /R << /S /MR /C << /S /MCD {clip} /D << /F (a.mp4) >> >> >> >> >>]"
            ),
            "",
            "",
            &tree(&[("P", &[])]),
        )
    };
    let code = UaErrorCode::MultimediaNoCaptions;
    assert_eq!(count(screen("/CT (video/mp4) /Alt [() (A clip)]"), code), 0);
    assert_eq!(count(screen("/CT (video/mp4)"), code), 1);
}

#[test]
fn test_a_font_with_unmapped_codes_is_reported() {
    let doc = |font_extra: &str| {
        tagged(
            "",
            "/Resources << /Font << /F1 7 0 R >> >>",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf (a) Tj ET EMC",
            "",
            &[
                "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
                format!(
                    "<< /Type /Font /Subtype /Type1 /BaseFont /Body /FirstChar 97 /LastChar 97 \
                     /Widths [500] /FontDescriptor 8 0 R {font_extra} >>"
                ),
                "<< /Type /FontDescriptor /FontName /Body /Flags 32 /FontBBox [0 0 1 1] \
                 /ItalicAngle 0 /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile3 9 0 R >>"
                    .to_string(),
                "<< /Subtype /Type1C /Length 3 >>\nstream\ncff\nendstream".to_string(),
            ],
        )
    };
    let code = UaErrorCode::MissingUnicodeMapping;
    assert_eq!(count(doc("/Encoding /WinAnsiEncoding"), code), 0);
    assert_eq!(count(doc("/Encoding << /Differences [97 /notaglyphname] >>"), code), 1);
}

#[test]
fn test_rules_needing_judgement_are_unchecked_with_a_reason() {
    for rule in PDFUA_UNCHECKED_RULES {
        assert!(unchecked_ua_rule_reason(rule).is_some(), "{rule} has no reason");
    }
    assert!(unchecked_ua_rule_reason("TableHeaderNotTh").is_none());
    for level in [PdfUaLevel::Ua1, PdfUaLevel::Ua2] {
        for rule in PdfUaValidator::unchecked_rules(level) {
            assert!(unchecked_ua_rule_reason(&rule).is_some(), "{rule} has no reason");
        }
    }
    assert!(!PdfUaValidator::unchecked_rules(PdfUaLevel::Ua1)
        .contains(&"MissingRoleMapping".to_string()));
    assert!(PdfUaValidator::unchecked_rules(PdfUaLevel::Ua2)
        .contains(&"MissingRoleMapping".to_string()));
    let doc = PdfDocument::from_bytes(structure("", &[("P", &[])])).unwrap();
    let result = validate_pdf_ua(&doc, PdfUaLevel::Ua1).unwrap();
    assert_eq!(result.unchecked_rules.len(), PDFUA_UNCHECKED_RULES.len());
    assert_ne!(result.status, ComplianceStatus::Compliant);
}

#[test]
fn test_a_list_may_hold_a_sub_list_directly() {
    let nested = structure("", &[("L", &[1, 2]), ("LI", &[]), ("L", &[3]), ("LI", &[])]);
    assert_eq!(count(nested.clone(), UaErrorCode::NestedListInvalid), 0);
    assert_eq!(count(nested, UaErrorCode::ListItemsNotMarked), 0);
    let in_item = structure("", &[("L", &[1]), ("LI", &[2]), ("L", &[3]), ("LI", &[])]);
    assert_eq!(count(in_item, UaErrorCode::NestedListInvalid), 1);
}

#[test]
fn test_captions_and_row_groups_are_placed_and_counted() {
    let caption_last = structure("", &[("L", &[1, 2]), ("LI", &[]), ("Caption", &[])]);
    assert_eq!(count(caption_last, UaErrorCode::ListItemsNotMarked), 1);
    let caption_first = structure("", &[("L", &[1, 2]), ("Caption", &[]), ("LI", &[])]);
    assert_eq!(count(caption_first, UaErrorCode::ListItemsNotMarked), 0);
    let row = ("TR", &[3usize][..]);
    let two_captions = structure(
        "",
        &[
            ("Table", &[1, 2, 4]),
            ("Caption", &[]),
            row,
            ("TD", &[]),
            ("Caption", &[]),
        ],
    );
    assert_eq!(count(two_captions, UaErrorCode::InvalidStructureNesting), 1);
    let head_only = structure("", &[("Table", &[1]), ("THead", &[2]), ("TR", &[3]), ("TH", &[])]);
    assert_eq!(count(head_only, UaErrorCode::InvalidStructureNesting), 1);
}

#[test]
fn test_a_table_whose_cells_do_not_form_a_grid_is_reported() {
    let table = |cell: &str| {
        tagged(
            "",
            "",
            "",
            "",
            &[
                "<< /Type /StructElem /S /Table /P 5 0 R /K [7 0 R 8 0 R] >>".to_string(),
                "<< /Type /StructElem /S /TR /P 6 0 R /K [9 0 R 10 0 R] >>".to_string(),
                "<< /Type /StructElem /S /TR /P 6 0 R /K [11 0 R 12 0 R] >>".to_string(),
                format!("<< /Type /StructElem /S /TD /P 7 0 R {cell} >>"),
                "<< /Type /StructElem /S /TD /P 7 0 R >>".to_string(),
                "<< /Type /StructElem /S /TD /P 8 0 R >>".to_string(),
                "<< /Type /StructElem /S /TD /P 8 0 R >>".to_string(),
            ],
        )
    };
    let code = UaErrorCode::InvalidStructureNesting;
    assert_eq!(count(table(""), code), 0);
    assert_eq!(
        count(table("/A << /O /Table /RowSpan 5 >>"), code),
        1,
        "spans past the last row"
    );
    assert_eq!(
        count(table("/A << /O /Table /RowSpan 2 >>"), code),
        1,
        "second row one cell too wide"
    );
}

#[test]
fn test_a_field_description_is_read_whole() {
    let code = UaErrorCode::FormFieldMissingTooltip;
    assert_eq!(count(form("/TU ()", ""), code), 1, "an empty tooltip describes nothing");
    assert_eq!(count(form("", "/Alt 9 0 R"), code), 1, "an /Alt naming no string");
    assert_eq!(count(form("/F 6", ""), code), 0, "a hidden field");
}

#[test]
fn test_a_media_clip_with_only_empty_descriptions_is_reported() {
    let screen = |alt: &str| {
        tagged(
            "",
            &format!(
                "/Annots [<< /Type /Annot /Subtype /Screen /Rect [0 0 50 50] /Contents (clip) \
                 /A << /S /Rendition /OP 0 /R << /S /MR /C << /S /MCD /CT (video/mp4) {alt} >> >> >> >>]"
            ),
            "",
            "",
            &tree(&[("P", &[])]),
        )
    };
    assert_eq!(count(screen("/Alt [() ()]"), UaErrorCode::MultimediaNoCaptions), 1);
    assert_eq!(count(screen("/Alt [(en) (A clip)]"), UaErrorCode::MultimediaNoCaptions), 0);
}

#[test]
fn test_a_to_unicode_map_to_no_character_is_reported_and_a_known_collection_needs_none() {
    let doc = |font: &str, extra: &[String]| {
        let mut objects = vec![
            "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
            font.to_string(),
        ];
        objects.extend_from_slice(extra);
        tagged(
            "",
            "/Resources << /Font << /F1 7 0 R >> >>",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf <0001> Tj ET EMC",
            "",
            &objects,
        )
    };
    let cid = |ordering: &str| {
        format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Body /CIDSystemInfo << /Registry (Adobe) \
             /Ordering ({ordering}) /Supplement 0 >> /FontDescriptor 10 0 R >>"
        )
    };
    let descriptor =
        "<< /Type /FontDescriptor /FontName /Body /Flags 4 /FontBBox [0 0 1 1] /ItalicAngle 0 \
                      /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile3 11 0 R >>"
            .to_string();
    let program = "<< /Subtype /CIDFontType0C /Length 3 >>\nstream\ncff\nendstream".to_string();
    let type0 = |to_unicode: &str| {
        format!("<< /Type /Font /Subtype /Type0 /BaseFont /Body /Encoding /Identity-H /DescendantFonts [9 0 R] {to_unicode} >>")
    };
    let cmap = |dest: &str| {
        let body = format!("1 beginbfchar <0001> <{dest}> endbfchar");
        format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len())
    };
    let code = UaErrorCode::MissingUnicodeMapping;
    let japan = doc(
        &type0(""),
        &[
            "null".to_string(),
            cid("Japan1"),
            descriptor.clone(),
            program.clone(),
        ],
    );
    assert_eq!(count(japan, code), 0, "Adobe-Japan1 maps through its collection");
    let mapped = |dest: &str| {
        doc(
            &type0("/ToUnicode 8 0 R"),
            &[
                cmap(dest),
                cid("Identity"),
                descriptor.clone(),
                program.clone(),
            ],
        )
    };
    assert_eq!(count(mapped("0041"), code), 0);
    assert_eq!(count(mapped("0000"), code), 1);
    assert_eq!(count(mapped("FEFF"), code), 1);
}

#[test]
fn test_the_symbolic_standard_fonts_map_through_their_glyph_lists() {
    let doc = |base: &str| {
        tagged(
            "",
            "/Resources << /Font << /F1 7 0 R >> >>",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf (a) Tj ET EMC",
            "",
            &[
                "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
                format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} >>"),
            ],
        )
    };
    assert_eq!(count(doc("ZapfDingbats"), UaErrorCode::MissingUnicodeMapping), 0);
    assert_eq!(count(doc("Body"), UaErrorCode::MissingUnicodeMapping), 1);
}

#[test]
fn test_huge_cell_spans_are_judged_within_a_bound() {
    let table = |cell: &str| {
        tagged(
            "",
            "",
            "",
            "",
            &[
                "<< /Type /StructElem /S /Table /P 5 0 R /K [7 0 R 8 0 R] >>".to_string(),
                "<< /Type /StructElem /S /TR /P 6 0 R /K [9 0 R] >>".to_string(),
                "<< /Type /StructElem /S /TR /P 6 0 R /K [10 0 R] >>".to_string(),
                format!("<< /Type /StructElem /S /TD /P 7 0 R {cell} >>"),
                "<< /Type /StructElem /S /TD /P 8 0 R >>".to_string(),
            ],
        )
    };
    let started = common::cost::thread_cpu();
    let code = UaErrorCode::InvalidStructureNesting;
    // Spans whose product passes any integer: the grid is not built.
    let wide = "/A << /O /Table /RowSpan 2 /ColSpan 9223372036854775807 >>";
    assert_eq!(count(table(wide), code), 0);
    let tall = "/A << /O /Table /RowSpan 9223372036854775807 /ColSpan 9223372036854775807 >>";
    assert_eq!(count(table(tall), code), 1, "spans past the last row");
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(10)
    );
}

#[test]
fn test_a_rendition_selector_that_names_itself_terminates() {
    let pdf = tagged(
        "",
        "/Annots [<< /Type /Annot /Subtype /Screen /Rect [0 0 50 50] /Contents (clip) \
         /A << /S /Rendition /OP 0 /R 7 0 R >> >>]",
        "",
        "",
        &[
            "<< /Type /StructElem /S /P /P 5 0 R >>".to_string(),
            "<< /S /SR /R [7 0 R 7 0 R 8 0 R 8 0 R] >>".to_string(),
            "<< /S /SR /R [7 0 R 8 0 R 7 0 R 8 0 R] >>".to_string(),
        ],
    );
    let started = common::cost::thread_cpu();
    assert_eq!(count(pdf, UaErrorCode::MultimediaNoCaptions), 0);
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(10)
    );
}

#[test]
fn test_a_truetype_font_named_symbol_still_needs_a_unicode_map() {
    let doc = |subtype: &str| {
        tagged(
            "",
            "/Resources << /Font << /F1 7 0 R >> >>",
            "/P << /MCID 0 >> BDC BT /F1 12 Tf (a) Tj ET EMC",
            "",
            &[
                "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
                format!("<< /Type /Font /Subtype /{subtype} /BaseFont /Symbol >>"),
            ],
        )
    };
    assert_eq!(count(doc("Type1"), UaErrorCode::MissingUnicodeMapping), 0);
    assert_eq!(count(doc("TrueType"), UaErrorCode::MissingUnicodeMapping), 1);
}

#[test]
fn test_a_to_unicode_entry_split_over_lines_is_read() {
    let body = "1 beginbfchar\n<0001>\n<0000>\nendbfchar";
    let pdf = tagged(
        "",
        "/Resources << /Font << /F1 7 0 R >> >>",
        "/P << /MCID 0 >> BDC BT /F1 12 Tf (a) Tj ET EMC",
        "",
        &[
            "<< /Type /StructElem /S /P /P 5 0 R /Pg 3 0 R /K 0 >>".to_string(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Body /Encoding /WinAnsiEncoding /ToUnicode 8 0 R >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len()),
        ],
    );
    assert_eq!(count(pdf, UaErrorCode::MissingUnicodeMapping), 1);
}
