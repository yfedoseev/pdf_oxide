use super::*;

#[test]
fn test_ext_gstate_builder_alpha() {
    let gs = ExtGStateBuilder::new()
        .fill_alpha(0.5)
        .stroke_alpha(0.8)
        .build();

    if let Object::Dictionary(dict) = gs {
        assert!(dict.contains_key("ca"));
        assert!(dict.contains_key("CA"));
        assert!(dict.contains_key("Type"));
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_ext_gstate_builder_blend_mode() {
    let gs = ExtGStateBuilder::new()
        .blend_mode(BlendMode::Multiply)
        .build();

    if let Object::Dictionary(dict) = gs {
        assert!(dict.contains_key("BM"));
        if let Some(Object::Name(name)) = dict.get("BM") {
            assert_eq!(name, "Multiply");
        }
    } else {
        panic!("Expected dictionary");
    }
}

#[test]
fn test_predefined_effects() {
    let gs = ExtGStateBuilder::semi_transparent().build();
    if let Object::Dictionary(dict) = gs {
        assert!(dict.contains_key("ca"));
        assert!(dict.contains_key("CA"));
    }

    let gs = ExtGStateBuilder::multiply().build();
    if let Object::Dictionary(dict) = gs {
        assert!(dict.contains_key("BM"));
    }
}

// ---- Tests for alpha clamping ----

#[test]
fn test_fill_alpha_clamped_above() {
    let gs = ExtGStateBuilder::new().fill_alpha(2.0).build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Real(val)) = dict.get("ca") {
            assert!((*val - 1.0).abs() < f64::EPSILON, "fill_alpha should be clamped to 1.0");
        } else {
            panic!("Expected Real for ca");
        }
    }
}

#[test]
fn test_fill_alpha_clamped_below() {
    let gs = ExtGStateBuilder::new().fill_alpha(-0.5).build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Real(val)) = dict.get("ca") {
            assert!((*val).abs() < f64::EPSILON, "fill_alpha should be clamped to 0.0");
        } else {
            panic!("Expected Real for ca");
        }
    }
}

#[test]
fn test_stroke_alpha_clamped_above() {
    let gs = ExtGStateBuilder::new().stroke_alpha(1.5).build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Real(val)) = dict.get("CA") {
            assert!((*val - 1.0).abs() < f64::EPSILON, "stroke_alpha should be clamped to 1.0");
        } else {
            panic!("Expected Real for CA");
        }
    }
}

// ---- Tests for alpha() convenience method ----

#[test]
fn test_alpha_sets_both() {
    let gs = ExtGStateBuilder::new().alpha(0.3).build();
    if let Object::Dictionary(dict) = gs {
        assert!(dict.contains_key("ca"));
        assert!(dict.contains_key("CA"));
        if let (Some(Object::Real(fill)), Some(Object::Real(stroke))) =
            (dict.get("ca"), dict.get("CA"))
        {
            assert!((*fill - 0.3).abs() < 0.01);
            assert!((*stroke - 0.3).abs() < 0.01);
        }
    }
}

// ---- Tests for overprint settings ----

#[test]
fn test_overprint_stroke() {
    let gs = ExtGStateBuilder::new().overprint_stroke(true).build();
    if let Object::Dictionary(dict) = gs {
        assert_eq!(dict.get("OP"), Some(&Object::Boolean(true)));
    }
}

#[test]
fn test_overprint_fill() {
    let gs = ExtGStateBuilder::new().overprint_fill(false).build();
    if let Object::Dictionary(dict) = gs {
        assert_eq!(dict.get("op"), Some(&Object::Boolean(false)));
    }
}

// ---- Tests for line width and flatness ----

#[test]
fn test_line_width() {
    let gs = ExtGStateBuilder::new().line_width(2.5).build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Real(val)) = dict.get("LW") {
            assert!((*val - 2.5).abs() < 0.01);
        } else {
            panic!("Expected Real for LW");
        }
    }
}

#[test]
fn test_flatness() {
    let gs = ExtGStateBuilder::new().flatness(50.0).build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Real(val)) = dict.get("FL") {
            assert!((*val - 50.0).abs() < 0.01);
        } else {
            panic!("Expected Real for FL");
        }
    }
}

// ---- Tests for soft mask ----

#[test]
fn test_no_soft_mask() {
    let gs = ExtGStateBuilder::new().no_soft_mask().build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Name(name)) = dict.get("SMask") {
            assert_eq!(name, "None");
        } else {
            panic!("Expected Name(\"None\") for SMask");
        }
    }
}

#[test]
fn test_soft_mask_group_alpha() {
    let gs = ExtGStateBuilder::new()
        .soft_mask(SoftMask::Group {
            group_ref: "11 0 R".to_string(),
            subtype: SoftMaskSubtype::Alpha,
            backdrop: None,
            transfer: None,
        })
        .build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Dictionary(smask_dict)) = dict.get("SMask") {
            assert_eq!(smask_dict.get("S"), Some(&Object::Name("Alpha".to_string())));
            assert_eq!(smask_dict.get("Type"), Some(&Object::Name("Mask".to_string())));
            assert_eq!(
                smask_dict.get("G"),
                Some(&Object::Reference(crate::object::ObjectRef::new(11, 0)))
            );
            assert!(!smask_dict.contains_key("BC"));
        } else {
            panic!("Expected Dictionary for SMask");
        }
    }
}

#[test]
fn test_soft_mask_group_luminosity_with_backdrop() {
    let gs = ExtGStateBuilder::new()
        .soft_mask(SoftMask::Group {
            group_ref: "12 0 R".to_string(),
            subtype: SoftMaskSubtype::Luminosity,
            backdrop: Some(vec![1.0, 0.5, 0.0]),
            transfer: None,
        })
        .build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Dictionary(smask_dict)) = dict.get("SMask") {
            assert_eq!(smask_dict.get("S"), Some(&Object::Name("Luminosity".to_string())));
            assert!(smask_dict.contains_key("BC"));
            if let Some(Object::Array(bc)) = smask_dict.get("BC") {
                assert_eq!(bc.len(), 3);
            }
        } else {
            panic!("Expected Dictionary for SMask");
        }
    }
}

/// Table 144: a soft mask dictionary carries its group as /G and its
/// transfer as /TR, and reads back as a form soft mask.
#[test]
fn test_soft_mask_group_writes_its_group_and_transfer() {
    let gs = ExtGStateBuilder::new()
        .soft_mask(SoftMask::Group {
            group_ref: "12 0 R".to_string(),
            subtype: SoftMaskSubtype::Luminosity,
            backdrop: None,
            transfer: Some("Identity".to_string()),
        })
        .build();
    let Object::Dictionary(dict) = &gs else {
        panic!("Expected dictionary");
    };
    let Some(Object::Dictionary(smask)) = dict.get("SMask") else {
        panic!("Expected Dictionary for SMask");
    };
    assert_eq!(smask.get("G"), Some(&Object::Reference(crate::object::ObjectRef::new(12, 0))));
    assert_eq!(smask.get("TR"), Some(&Object::Name("Identity".to_string())));

    // A function reference as the transfer, and a bare object number.
    let gs = ExtGStateBuilder::new()
        .soft_mask(SoftMask::Group {
            group_ref: "7".to_string(),
            subtype: SoftMaskSubtype::Alpha,
            backdrop: None,
            transfer: Some("9 0 R".to_string()),
        })
        .build();
    let Object::Dictionary(dict) = gs else {
        panic!("Expected dictionary");
    };
    let Some(Object::Dictionary(smask)) = dict.get("SMask") else {
        panic!("Expected Dictionary for SMask");
    };
    assert_eq!(smask.get("G"), Some(&Object::Reference(crate::object::ObjectRef::new(7, 0))));
    assert_eq!(smask.get("TR"), Some(&Object::Reference(crate::object::ObjectRef::new(9, 0))));
}

/// A group that is not an object reference leaves /SMask out instead of
/// writing a soft mask with no /G.
#[test]
fn test_soft_mask_with_an_unusable_group_is_not_written() {
    let gs = ExtGStateBuilder::new()
        .fill_alpha(0.5)
        .soft_mask(SoftMask::Group {
            group_ref: "nonsense".to_string(),
            subtype: SoftMaskSubtype::Luminosity,
            backdrop: None,
            transfer: None,
        })
        .build();
    let Object::Dictionary(dict) = gs else {
        panic!("Expected dictionary");
    };
    assert!(!dict.contains_key("SMask"), "{dict:?}");
    assert!(dict.contains_key("ca"), "the rest of the state is still written");
}

/// Object number 0 is no object (§7.5.4): a group written `0 0 R` is
/// not a reference, and the soft mask is left out.
#[test]
fn test_soft_mask_naming_object_zero_is_not_written() {
    for group_ref in ["0 0 R", "0"] {
        let gs = ExtGStateBuilder::new()
            .soft_mask(SoftMask::Group {
                group_ref: group_ref.to_string(),
                subtype: SoftMaskSubtype::Alpha,
                backdrop: None,
                transfer: None,
            })
            .build();
        let Object::Dictionary(dict) = gs else {
            panic!("Expected dictionary");
        };
        assert!(!dict.contains_key("SMask"), "{group_ref}: {dict:?}");
    }
}

/// The written soft mask is one the renderer's ExtGState parser reads
/// as a form soft mask naming the group.
#[cfg(feature = "rendering")]
#[test]
fn test_written_soft_mask_reads_back_as_a_form_soft_mask() {
    let gs = ExtGStateBuilder::new()
        .soft_mask(SoftMask::Group {
            group_ref: "12 0 R".to_string(),
            subtype: SoftMaskSubtype::Luminosity,
            backdrop: None,
            transfer: Some("Identity".to_string()),
        })
        .build();
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let catalog = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let pages = pdf.len();
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
    pdf.extend_from_slice(format!("{catalog:010} 00000 n \n{pages:010} 00000 n \n").as_bytes());
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    let doc = crate::document::PdfDocument::from_bytes(pdf).unwrap();
    let parsed = crate::rendering::ext_gstate::parse_ext_g_state_inner(&gs, &doc).unwrap();
    match parsed.smask {
        Some(crate::rendering::ext_gstate::SoftMaskValue::Form(form)) => {
            assert_eq!(form.form_ref, crate::object::ObjectRef::new(12, 0));
        },
        other => panic!("expected a form soft mask, got {other:?}"),
    }
}

// ---- Tests for predefined effects ----

#[test]
fn test_screen_effect() {
    let gs = ExtGStateBuilder::screen().build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Name(name)) = dict.get("BM") {
            assert_eq!(name, "Screen");
        } else {
            panic!("Expected BM with Screen");
        }
    }
}

#[test]
fn test_overlay_effect() {
    let gs = ExtGStateBuilder::overlay().build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Name(name)) = dict.get("BM") {
            assert_eq!(name, "Overlay");
        } else {
            panic!("Expected BM with Overlay");
        }
    }
}

#[test]
fn test_difference_effect() {
    let gs = ExtGStateBuilder::difference().build();
    if let Object::Dictionary(dict) = gs {
        if let Some(Object::Name(name)) = dict.get("BM") {
            assert_eq!(name, "Difference");
        } else {
            panic!("Expected BM with Difference");
        }
    }
}

// ---- Tests for default builder ----

#[test]
fn test_default_builder_only_has_type() {
    let gs = ExtGStateBuilder::new().build();
    if let Object::Dictionary(dict) = gs {
        // Should only have "Type" key since nothing else was set
        assert_eq!(dict.len(), 1);
        assert_eq!(dict.get("Type"), Some(&Object::Name("ExtGState".to_string())));
    }
}

// ---- Tests for chaining ----

#[test]
fn test_builder_chaining_many_properties() {
    let gs = ExtGStateBuilder::new()
        .fill_alpha(0.7)
        .stroke_alpha(0.9)
        .blend_mode(BlendMode::Overlay)
        .overprint_stroke(true)
        .overprint_fill(false)
        .line_width(1.0)
        .flatness(100.0)
        .no_soft_mask()
        .build();
    if let Object::Dictionary(dict) = gs {
        assert!(dict.contains_key("ca"));
        assert!(dict.contains_key("CA"));
        assert!(dict.contains_key("BM"));
        assert!(dict.contains_key("OP"));
        assert!(dict.contains_key("op"));
        assert!(dict.contains_key("LW"));
        assert!(dict.contains_key("FL"));
        assert!(dict.contains_key("SMask"));
        assert!(dict.contains_key("Type"));
    } else {
        panic!("Expected Dictionary");
    }
}

// ---- Tests for soft_mask method ----

#[test]
fn test_soft_mask_none_variant() {
    let gs = ExtGStateBuilder::new().soft_mask(SoftMask::None).build();
    if let Object::Dictionary(dict) = gs {
        assert_eq!(dict.get("SMask"), Some(&Object::Name("None".to_string())));
    }
}
