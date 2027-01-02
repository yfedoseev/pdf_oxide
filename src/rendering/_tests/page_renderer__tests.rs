#[test]
fn test_a_turned_image_shrinks_to_its_footprint_and_is_never_enlarged() {
    // A quarter turn: the width edge runs down the device, 100 long.
    let turned = Transform::from_row(0.0, 100.0, -300.0, 0.0, 400.0, 0.0);
    assert_eq!(turned_downscale_target(turned, 400, 300), Some((100, 300)));
    let big = Transform::from_row(0.0, 800.0, -600.0, 0.0, 600.0, 0.0);
    assert_eq!(turned_downscale_target(big, 400, 300), None);
    let slight = Transform::from_row(0.0, 380.0, -290.0, 0.0, 290.0, 0.0);
    assert_eq!(turned_downscale_target(slight, 400, 300), None);
    // Never enlarged on the axis that grows.
    let mixed = Transform::from_row(0.0, 10.0, -60.0, 0.0, 60.0, 0.0);
    assert_eq!(turned_downscale_target(mixed, 40, 30), Some((10, 30)));
    // An edge far longer than the page is not capped by it.
    let off_page = Transform::from_row(0.0, 5000.0, -50.0, 0.0, 50.0, 0.0);
    assert_eq!(turned_downscale_target(off_page, 6000, 400), Some((5000, 50)));
}

#[test]
fn test_render_options_from_json_set_each_key_and_refuse_unknown_ones() {
    let mut o = RenderOptions::with_dpi(72);
    o.apply_json(&serde_json::json!({
        "format": "jpeg", "background": [0.0, 0.5, 1.0, 1.0],
        "render_annotations": false, "jpeg_quality": 40,
        "excluded_layers": ["Notes"]
    }))
    .unwrap();
    assert_eq!(o.format, ImageFormat::Jpeg);
    assert_eq!(o.background, Some([0.0, 0.5, 1.0, 1.0]));
    assert!(!o.render_annotations);
    assert_eq!(o.jpeg_quality, 40);
    assert!(o.excluded_layers.contains("Notes"));
    o.apply_json(&serde_json::json!({ "transparent": true }))
        .unwrap();
    assert_eq!(o.background, None);
    for bad in [
        serde_json::json!({ "dpi": 300 }),
        serde_json::json!({ "jpeg_quality": 0 }),
        serde_json::json!({ "background": [2.0, 0.0, 0.0, 1.0] }),
        serde_json::json!({ "format": "gif" }),
        serde_json::json!([1]),
    ] {
        let before = o.clone();
        assert!(o.apply_json(&bad).is_err(), "{bad} was accepted");
        assert_eq!(o.format, before.format);
    }
}
#[test]
fn test_a_shading_ramp_of_one_stop_is_that_colour_throughout() {
    let red = (1.0, 0.0, 0.0, 1.0);
    assert!(shading_ramp(None).is_none());
    assert!(shading_ramp(Some(Vec::new())).is_none());
    assert_eq!(shading_ramp(Some(vec![(0.4, red)])), Some(vec![(0.0, red), (1.0, red)]));
    let two = vec![(0.0, red), (1.0, (0.0, 0.0, 1.0, 1.0))];
    assert_eq!(shading_ramp(Some(two.clone())), Some(two));
}

#[test]
fn test_a_shading_with_an_unresolved_function_says_so_apart_from_a_missing_one() {
    assert_eq!(
        shading_unpainted_reason("axial", false),
        "axial shading has no /Function; nothing is painted"
    );
    assert_eq!(
        shading_unpainted_reason("radial", true),
        "radial shading has a /Function that did not resolve to colours (unsupported function, \
         missing /ColorSpace, no stops or a spent budget); nothing is painted"
    );
}

use super::*;
use crate::object::Object;

/// The direct expansion of an 8-bit gray or RGB image gives the bytes of
/// `to_rgba8`, for every gray value and a grid of RGB triples.
#[test]
fn test_expanding_gray_and_rgb_directly_gives_the_bytes_of_the_general_conversion() {
    let gray: Vec<u8> = (0..=255u8).collect();
    let img = image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(16, 16, gray).unwrap());
    assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "gray");
    let mut rgb = Vec::new();
    for r in (0..=255u16).step_by(15) {
        for g in (0..=255u16).step_by(17) {
            for b in (0..=255u16).step_by(51) {
                rgb.extend_from_slice(&[r as u8, g as u8, b as u8]);
            }
        }
    }
    let n = (rgb.len() / 3) as u32;
    let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(n, 1, rgb).unwrap());
    assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "rgb");
    // A buffer longer than its image: only the image's samples are read.
    let long = image::RgbImage::from_raw(1, 1, vec![0xff, 0x80, 0x40, 1, 2, 3, 4, 5, 6]).unwrap();
    let img = image::DynamicImage::ImageRgb8(long);
    assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "rgb longer than its image");
    assert_eq!(expand_to_rgba(&img).as_raw().len(), 4, "one pixel");
    // Odd sizes, so a row length that is not a multiple of four is read.
    let img = image::DynamicImage::ImageLuma8(image::GrayImage::from_fn(7, 3, |x, y| {
        image::Luma([(x * 37 + y * 11) as u8])
    }));
    assert_eq!(expand_to_rgba(&img), img.to_rgba8(), "odd gray");
}

/// Scaling an opaque gray or RGB image in its own layout and expanding it
/// after gives the bytes of expanding it, premultiplying and scaling: the
/// blit takes the first way for such images, so the two must agree for
/// every sample value and every ratio.
#[test]
fn test_scaling_an_opaque_image_before_expanding_it_gives_the_pixels_of_expanding_first() {
    let sizes = [
        (37u32, 23u32, 11u32, 7u32),
        (200, 300, 30, 45),
        (256, 1, 64, 1),
        (1, 256, 1, 17),
        (64, 64, 63, 63),
        (500, 400, 333, 111),
        (2000, 30, 612, 9),
        (257, 129, 128, 64),
        // One axis shrinks while the other grows.
        (100, 300, 150, 60),
        (300, 40, 90, 70),
    ];
    for (w, h, dw, dh) in sizes {
        let n = (w * h) as usize;
        let gray: Vec<u8> = (0..n)
            .map(|i| ((i * 7 + i / w as usize * 13) % 256) as u8)
            .collect();
        let rgb: Vec<u8> = (0..n * 3)
            .map(|i| ((i * 31 + i / 3 * 5) % 256) as u8)
            .collect();
        let images = [
            image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, gray).unwrap()),
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, rgb).unwrap()),
        ];
        for img in images {
            let mut expanded = img.to_rgba8().into_raw();
            premultiply_rgba_in_place(&mut expanded);
            let expected = resize_rgba(&expanded, w, h, dw, dh).expect("resize");
            let got = resize_opaque_to_rgba(&img, dw, dh).expect("resize");
            assert!(
                got == expected,
                "{:?} {w}x{h} to {dw}x{dh}: scaled first differs from expanded first",
                img.color()
            );
        }
    }
    // Every gray value, constant and in a ramp.
    for v in 0..=255u8 {
        let img =
            image::DynamicImage::ImageLuma8(image::GrayImage::from_pixel(40, 30, image::Luma([v])));
        let mut expanded = img.to_rgba8().into_raw();
        premultiply_rgba_in_place(&mut expanded);
        assert_eq!(
            resize_opaque_to_rgba(&img, 13, 7).unwrap(),
            resize_rgba(&expanded, 40, 30, 13, 7).unwrap(),
            "gray {v}"
        );
    }
}

fn pdf_doc_with_extra_object(extra: Option<&[u8]>) -> PdfDocument {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut append = |number: usize, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{number} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    append(1, b"<< /Type /Catalog /Pages 2 0 R >>");
    append(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    append(3, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>");
    if let Some(body) = extra {
        append(4, body);
    }
    let xref = pdf.len();
    let object_count = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {object_count}\n0000000000 65535 f \n").as_bytes());
    for offset in offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {object_count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    PdfDocument::from_bytes(pdf).expect("open minimal PDF")
}

fn minimal_pdf_doc() -> PdfDocument {
    pdf_doc_with_extra_object(None)
}

/// A document whose objects are numbered from 1 in the order given; the
/// first must be the catalog.
fn doc_from_objects(objects: &[&str]) -> PdfDocument {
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
    PdfDocument::from_bytes(pdf).expect("open test PDF")
}

/// §7.3.10: a shading's /Coords, /Domain and /Extend may be indirect;
/// they are read through the reference, so the axis, the parameter range
/// and the extension the file gives are the ones painted.
#[test]
fn test_indirect_shading_geometry_is_read_through_its_reference() {
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "[0 0 100 0]",
        "[0 0.5]",
        "[true true]",
    ]);
    let reference = |n: u32| Object::Reference(ObjectRef::new(n, 0));
    let shading = HashMap::from([
        ("ShadingType".to_string(), Object::Integer(2)),
        ("Coords".to_string(), reference(3)),
        ("Domain".to_string(), reference(4)),
        ("Extend".to_string(), reference(5)),
    ]);
    let shading = PageRenderer::shading_geometry(&shading, &doc);
    let numbers = |key: &str| -> Vec<f64> {
        shading[key]
            .as_array()
            .unwrap_or_else(|| panic!("/{key} is still not an array"))
            .iter()
            .map(|o| {
                o.as_real()
                    .or_else(|| o.as_integer().map(|i| i as f64))
                    .unwrap()
            })
            .collect()
    };
    assert_eq!(numbers("Coords"), vec![0.0, 0.0, 100.0, 0.0]);
    assert_eq!(numbers("Domain"), vec![0.0, 0.5]);
    assert_eq!(
        shading["Extend"].as_array().map(|a| a.len()),
        Some(2),
        "/Extend is read as its array"
    );
    // A function shading's /Matrix, a mesh shading's /Decode, and a
    // number inside an array are read through their references too.
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "[2 0 0 2 0 0]",
        "[0 100 0 100 0 1]",
        "100",
    ]);
    let more = HashMap::from([
        ("Matrix".to_string(), reference(3)),
        ("Decode".to_string(), reference(4)),
        (
            "Coords".to_string(),
            Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                reference(5),
                Object::Integer(0),
            ]),
        ),
    ]);
    let more = PageRenderer::shading_geometry(&more, &doc);
    assert_eq!(more["Matrix"].as_array().map(|a| a.len()), Some(6));
    assert_eq!(more["Decode"].as_array().map(|a| a.len()), Some(6));
    assert_eq!(more["Coords"].as_array().unwrap()[2].as_integer(), Some(100));
    // The axis length then follows the resolved /Coords.
    let extent = PageRenderer::shading_device_extent(&shading, 2, Transform::identity()).unwrap();
    assert!((extent - 100.0).abs() < 1e-3, "{extent}");
}

/// Table 179: a quadrilateral is outlined round its perimeter whether its
/// points come in the figure's Z order or counterclockwise, so the fill
/// covers the whole quad rather than a bow tie.
#[test]
fn test_a_quadrilateral_is_outlined_round_its_perimeter_in_either_point_order() {
    let z_order = [100.0, 110.0, 200.0, 110.0, 100.0, 100.0, 200.0, 100.0];
    let perimeter = [100.0, 110.0, 200.0, 110.0, 200.0, 100.0, 100.0, 100.0];
    for q in [z_order, perimeter] {
        let outline = quad_outline(&q);
        let mut pb = PathBuilder::new();
        pb.move_to(outline[0].0, outline[0].1);
        for &(x, y) in &outline[1..] {
            pb.line_to(x, y);
        }
        pb.close();
        let path = pb.finish().unwrap();
        let mut pixmap = Pixmap::new(300, 200).unwrap();
        let mut paint = tiny_skia::Paint::default();
        paint.set_color_rgba8(0, 0, 0, 255);
        pixmap.fill_path(&path, &paint, tiny_skia::FillRule::Winding, Transform::identity(), None);
        for x in [110, 150, 190] {
            let alpha = pixmap.pixel(x, 105).unwrap().alpha();
            assert_eq!(alpha, 255, "{q:?}: ({x}, 105) is not filled");
        }
    }
}

/// §8.6.3: a resource name whose value is /DeviceCMYK is DeviceCMYK for
/// Table 149, so overprint mode 1 treats `/CS0 cs … sc` as it treats `k`.
#[test]
fn test_a_named_devicecmyk_space_overprints_as_devicecmyk() {
    let mut gs = GraphicsState::new();
    gs.fill_overprint = true;
    gs.fill_color_space = "CS0".to_string();
    gs.fill_color_components = smallvec::smallvec![0.0, 0.0, 0.0, 0.3];
    gs.fill_color_cmyk = None;
    let named: ColorSpaces =
        HashMap::from([("CS0".to_string(), Object::Name("DeviceCMYK".into()))]).into();
    let source = source_for_overprint(&gs, true, &named).expect("overprint is on");
    assert_eq!(source.class, SourceCsClass::DeviceCmykDirect);
    assert_eq!(source.cmyk, (0.0, 0.0, 0.0, 0.3));

    let array: ColorSpaces = HashMap::from([(
        "CS0".to_string(),
        Object::Array(vec![Object::Name("DeviceCMYK".into())]),
    )])
    .into();
    let source = source_for_overprint(&gs, true, &array).expect("overprint is on");
    assert_eq!(source.class, SourceCsClass::DeviceCmykDirect);

    // A name the resources do not map to a device family stays as it was.
    let source = source_for_overprint(&gs, true, &ColorSpaces::default()).expect("overprint is on");
    assert_eq!(source.class, SourceCsClass::OtherProcess);
}

/// §11.4.4, §11.6.6: a non-isolated group nested in another, both drawn
/// under a blend mode, still starts from its parent's accumulated colour,
/// so a Multiply inside it blends with that backdrop.
#[test]
fn test_a_nested_non_isolated_group_blends_with_its_inherited_backdrop() {
    let stream = |extra: &str, content: &str| {
        format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
    };
    let group = |resources: &str, content: &str| {
        stream(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >> \
                     /Group << /Type /Group /S /Transparency /I false /K false >>"
            ),
            content,
        )
    };
    let screen = "<< /Type /ExtGState /BM /Screen >>";
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /S {screen} >> /XObject << /A 5 0 R >> >> >>"
    );
    let contents = stream("", "0 0 1 rg 0 0 100 100 re f q /S gs /A Do Q");
    let outer = group(
        &format!("/ExtGState << /S {screen} >> /XObject << /B 6 0 R >>"),
        "1 0 0 rg 70 70 20 20 re f q /S gs /B Do Q",
    );
    let inner = group(
        "/ExtGState << /M << /Type /ExtGState /BM /Multiply >> >>",
        "0 1 0 rg 60 10 30 30 re f q /M gs 1 1 0 rg 10 10 30 30 re f Q",
    );
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        page.as_str(),
        contents.as_str(),
        outer.as_str(),
        inner.as_str(),
    ]);
    let img =
        crate::rendering::render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let rgb = |x: usize, y: usize| {
        let (w, h) = (img.width as usize, img.height as usize);
        let i = ((h - 1 - y) * w + x) * 4;
        [img.data[i], img.data[i + 1], img.data[i + 2]]
    };
    let near = |got: [u8; 3], want: [u8; 3]| got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 12);
    // Yellow multiplied with blue is black inside the inner group, and
    // black screened twice onto blue stays blue.
    assert!(
        near(rgb(25, 25), [0, 0, 255]),
        "multiply in the nested group: {:?}",
        rgb(25, 25)
    );
    assert!(near(rgb(75, 25), [0, 255, 255]), "inner group's green: {:?}", rgb(75, 25));
    assert!(near(rgb(80, 80), [255, 0, 255]), "outer group's red: {:?}", rgb(80, 80));
}

/// Non-isolated groups nested past the two-pass bound still render, and
/// the page reports, once, that the deepest ones lost their backdrop.
#[test]
fn test_groups_nested_past_the_backdrop_bound_are_reported_once() {
    let depth = MAX_TWO_PASS_GROUP_DEPTH as usize + 2;
    let stream = |extra: &str, content: &str| {
        format!("<< {extra} /Length {} >>\nstream\n{content}\nendstream", content.len())
    };
    let screen = "<< /Type /ExtGState /BM /Screen >>";
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
                 /Resources << /ExtGState << /S {screen} >> /XObject << /G 5 0 R >> >> >>"
        ),
        stream("", "0 0 1 rg 0 0 100 100 re f q /S gs /G Do Q"),
    ];
    // Group k (object 5 + k) paints a square and draws group k + 1.
    for k in 0..depth {
        let inner = if k + 1 < depth {
            format!("/XObject << /G {} 0 R >>", 6 + k)
        } else {
            String::new()
        };
        let call = if k + 1 < depth {
            " q /S gs /G Do Q"
        } else {
            ""
        };
        objects.push(stream(
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                     /Resources << /ExtGState << /S {screen} >> {inner} >> \
                     /Group << /Type /Group /S /Transparency /I false /K false >>"
            ),
            &format!("1 0 0 rg {} 10 5 5 re f{call}", 10 * k),
        ));
    }
    let refs: Vec<&str> = objects.iter().map(String::as_str).collect();
    let doc = doc_from_objects(&refs);
    crate::rendering::render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    let reports = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("nested more than"))
        .count();
    assert_eq!(reports, 1, "one report for the page");
}

/// §8.6.7: nonzero overprint mode applies to DeviceCMYK, not to an
/// ICCBased CMYK space, which keeps standard overprint: its zero
/// components replace the backdrop under /OPM 1 as under /OPM 0.
#[test]
fn test_an_iccbased_cmyk_paint_keeps_standard_overprint() {
    let mut gs = GraphicsState::new();
    gs.fill_overprint = true;
    gs.fill_color_space = "CS1".to_string();
    gs.fill_color_components = smallvec::smallvec![0.0, 0.0, 0.0, 0.3];
    gs.fill_color_cmyk = Some((0.0, 0.0, 0.0, 0.3));
    let profile = Object::Stream {
        dict: HashMap::from([("N".to_string(), Object::Integer(4))]),
        data: bytes::Bytes::new(),
    };
    let spaces: ColorSpaces = HashMap::from([(
        "CS1".to_string(),
        Object::Array(vec![Object::Name("ICCBased".into()), profile]),
    )])
    .into();
    let source = source_for_overprint(&gs, true, &spaces).expect("overprint is on");
    assert_eq!(source.class, SourceCsClass::OtherProcess);
    // A zero cyan replaces a backdrop cyan of 0.8 under /OPM 1.
    let c = compose_overprint_channel(source.class, 0.0, 0.8, 1, 1.0);
    assert_eq!(c, 0.0);
    // DeviceCMYK keeps it.
    let c = compose_overprint_channel(SourceCsClass::DeviceCmykDirect, 0.0, 0.8, 1, 1.0);
    assert_eq!(c, 0.8);
}

/// A page that sets `/BM /Difference` and fills it with `fill`, rendered
/// as the separation path renders a page (its CMYK buffer kept), seen at
/// the page's centre.
fn centre_of_a_blended_separation_render(bm: &str, fill: &str) -> [u8; 4] {
    let content = format!("/B gs {fill}");
    let page = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
             /Resources << /ExtGState << /B << /BM /{bm} >> >> >> >>"
    );
    let stream = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        &page,
        &stream,
    ]);
    let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72).as_raw());
    renderer.force_cmyk_sidecar = true;
    let img = renderer.render_page(&doc, 0).expect("render");
    let i = (10 * img.width as usize + 10) * 4;
    [
        img.data[i],
        img.data[i + 1],
        img.data[i + 2],
        img.data[i + 3],
    ]
}

#[test]
fn test_a_blend_mode_over_bare_page_blends_with_nothing_on_the_separation_path() {
    for fill in ["0 1 1 0 k 0 0 20 20 re f", "1 0 0 rg 0 0 20 20 re f"] {
        let normal = centre_of_a_blended_separation_render("Normal", fill);
        assert_eq!(normal[3], 255);
        assert_eq!(
            centre_of_a_blended_separation_render("Difference", fill),
            normal,
            "{fill}: not blended with the paper"
        );
    }
}

#[test]
fn test_an_overprint_over_nothing_leaves_the_other_channels_clear() {
    // A K-only source under OPM 1 over a backdrop with no alpha: C, M and
    // Y have nothing to preserve, so they stay 0, not full ink.
    let k = |ink_b: f32, a_b: f32| {
        let class = SourceCsClass::DeviceCmykDirect;
        (
            overprint_channel_over(class, 0.0, ink_b, a_b, 1, 1.0),
            overprint_channel_over(class, 1.0, ink_b, a_b, 1, 1.0),
        )
    };
    assert_eq!(k(0.0, 0.0), (0.0, 1.0));
    // Half-covered backdrop holding half a unit of cyan: it keeps its
    // cyan under the source's zero, weighted as it was.
    let (c, _) = k(0.5, 0.5);
    assert!((c - 0.5).abs() < 1e-6, "{c}");
    // An opaque backdrop is the opaque page's composition.
    let class = SourceCsClass::DeviceCmykDirect;
    assert_eq!(
        overprint_channel_over(class, 0.0, 0.8, 1.0, 1, 0.5),
        compose_overprint_channel(class, 0.0, 0.8, 1, 0.5)
    );
}

#[test]
fn test_the_paint_alpha_over_a_translucent_pixel_is_read_from_its_alpha() {
    // after = s + before (1 - s)
    let s = paint_alpha_over_translucent(0.5, 0.75, 1.0);
    assert!((s - 0.5).abs() < 1e-6, "{s}");
    assert_eq!(paint_alpha_over_translucent(0.0, 1.0, 0.3), 1.0);
    // Nothing changed, or the pixel was opaque: the paint's own alpha.
    assert_eq!(paint_alpha_over_translucent(0.5, 0.5, 0.3), 0.3);
    assert_eq!(paint_alpha_over_translucent(1.0, 1.0, 0.3), 0.3);
}

#[test]
fn test_a_composed_colour_is_stored_premultiplied_by_the_pixels_alpha() {
    let mut opaque = [9, 9, 9, 255];
    store_premultiplied_rgb(&mut opaque, [200, 100, 50]);
    assert_eq!(opaque, [200, 100, 50, 255]);
    let mut half = [0, 0, 0, 128];
    store_premultiplied_rgb(&mut half, [200, 100, 50]);
    assert_eq!(half, [100, 50, 25, 128]);
    // Ink over the paper is unpremultiplied back to the pixel's colour.
    let back = unpremultiply_ink([0.25, 0.0, 0.5, 0.0], 128)[0];
    assert!((back - 0.25 * 255.0 / 128.0).abs() < 1e-5, "{back}");
    assert_eq!(unpremultiply_ink([0.5; 4], 0), [0.0; 4]);
}

/// Table 91: the /OC that makes an alternate visible is the alternate
/// dictionary's; the alternate image's own /OC is read only when the
/// dictionary has none.
#[test]
fn test_an_alternate_is_chosen_by_the_oc_on_its_alternate_dictionary() {
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [3 0 R 4 0 R] \
             /D << /OFF [3 0 R] >> >> >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /Type /OCG /Name (Off) >>",
        "<< /Type /OCG /Name (On) >>",
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
             /BitsPerComponent 8 /Length 3 >>\nstream\nabc\nendstream",
    ]);
    let reference = |n: u32| Object::Reference(ObjectRef::new(n, 0));
    let base = |alternate: HashMap<String, Object>| {
        Object::Dictionary(HashMap::from([
            ("Subtype".to_string(), Object::Name("Image".into())),
            ("OC".to_string(), reference(3)),
            ("Alternates".to_string(), Object::Array(vec![Object::Dictionary(alternate)])),
        ]))
    };
    let mut renderer = PageRenderer::new(RenderOptions::default());
    // The groups the document's default configuration turns off, as a
    // page render takes them before drawing.
    renderer.excluded_layers_snapshot =
        Some(std::sync::Arc::new(crate::optional_content::default_off_groups(&doc)));
    let resources = Object::Dictionary(HashMap::new());

    // The dictionary names the ON group; image 5 has no /OC of its own.
    let on = base(HashMap::from([
        ("Image".to_string(), reference(5)),
        ("OC".to_string(), reference(4)),
    ]));
    let chosen = renderer.visible_image_alternate(&on, &resources, &doc);
    assert_eq!(chosen.and_then(|(_, r)| r), Some(ObjectRef::new(5, 0)));

    // The dictionary names the OFF group: not shown.
    let off = base(HashMap::from([
        ("Image".to_string(), reference(5)),
        ("OC".to_string(), reference(3)),
    ]));
    assert!(renderer
        .visible_image_alternate(&off, &resources, &doc)
        .is_none());

    // No /OC anywhere: not shown.
    let none = base(HashMap::from([("Image".to_string(), reference(5))]));
    assert!(renderer
        .visible_image_alternate(&none, &resources, &doc)
        .is_none());
}

fn image_mask_dict(width: i64, height: i64) -> HashMap<String, Object> {
    HashMap::from([
        ("Width".to_string(), Object::Integer(width)),
        ("Height".to_string(), Object::Integer(height)),
    ])
}

fn ccitt_mask_dict(width: i64, height: i64, columns: i64, rows: i64) -> HashMap<String, Object> {
    let mut dict = image_mask_dict(width, height);
    dict.insert("Filter".to_string(), Object::Name("CCITTFaxDecode".to_string()));
    dict.insert(
        "DecodeParms".to_string(),
        Object::Dictionary(HashMap::from([
            ("K".to_string(), Object::Integer(-1)),
            ("Columns".to_string(), Object::Integer(columns)),
            ("Rows".to_string(), Object::Integer(rows)),
        ])),
    );
    dict
}

#[test]
fn image_mask_layout_rejects_non_positive_dimensions_before_allocation() {
    let negative = PageRenderer::image_mask_layout(&image_mask_dict(-1, 1));
    assert!(matches!(negative, Err(Error::Image(message)) if message.contains("positive")));

    let zero = PageRenderer::image_mask_layout(&image_mask_dict(1, 0));
    assert!(matches!(zero, Err(Error::Image(message)) if message.contains("positive")));
}

#[test]
fn image_mask_layout_accepts_large_valid_dimensions_without_allocating() {
    let layout =
        PageRenderer::image_mask_layout(&image_mask_dict(5_000, 4_000)).expect("valid layout");
    assert_eq!(layout, (5_000, 4_000, 625, 2_500_000, 80_000_000));
}

#[test]
fn ccitt_image_mask_rejects_width_beyond_decoder_limit() {
    let dict = ccitt_mask_dict(65_536, 1, 65_536, 1);
    let doc = minimal_pdf_doc();
    let result = PageRenderer::image_mask_ccitt_params(&dict, 65_536, 1, &doc);
    assert!(matches!(result, Err(Error::Image(message)) if message.contains("decoder limit")));
}

#[test]
fn ccitt_image_mask_rejects_dimension_mismatches() {
    let columns = ccitt_mask_dict(8, 1, 7, 1);
    let doc = minimal_pdf_doc();
    let result = PageRenderer::image_mask_ccitt_params(&columns, 8, 1, &doc);
    assert!(matches!(result, Err(Error::Image(message)) if message.contains("/Columns 7")));

    let rows = ccitt_mask_dict(8, 1, 8, 2);
    let result = PageRenderer::image_mask_ccitt_params(&rows, 8, 1, &doc);
    assert!(matches!(result, Err(Error::Image(message)) if message.contains("/Rows 2")));
}

#[test]
fn ccitt_image_mask_rejects_invalid_k_and_accepts_all_negative_k_values() {
    let doc = minimal_pdf_doc();
    let mut invalid = ccitt_mask_dict(8, 1, 8, 1);
    let Some(Object::Dictionary(invalid_params)) = invalid.get_mut("DecodeParms") else {
        panic!("decode parameters must be a dictionary");
    };
    invalid_params.insert("K".to_string(), Object::Name("invalid".to_string()));
    let result = PageRenderer::image_mask_ccitt_params(&invalid, 8, 1, &doc);
    assert!(
        matches!(result, Err(Error::Image(message)) if message.contains("/K must be an integer"))
    );

    let mut negative = ccitt_mask_dict(8, 1, 8, 1);
    let Some(Object::Dictionary(negative_params)) = negative.get_mut("DecodeParms") else {
        panic!("decode parameters must be a dictionary");
    };
    negative_params.insert("K".to_string(), Object::Integer(-2));
    let params = PageRenderer::image_mask_ccitt_params(&negative, 8, 1, &doc)
        .expect("valid parameters")
        .expect("CCITT parameters");
    assert!(params.is_group_4());
    assert_eq!(params.k, -2);
}

#[test]
fn ccitt_image_mask_rejects_dangling_and_wrong_type_decode_params_references() {
    let mut dangling = ccitt_mask_dict(8, 1, 8, 1);
    dangling.insert("DecodeParms".to_string(), Object::Reference(ObjectRef::new(99, 0)));
    let error = PageRenderer::image_mask_ccitt_params(&dangling, 8, 1, &minimal_pdf_doc())
        .expect_err("dangling reference must fail");
    assert!(
        matches!(&error, Error::Image(message) if message.contains("Unable to resolve")),
        "unexpected dangling-reference error: {error:?}"
    );

    let mut dangling_array = ccitt_mask_dict(8, 1, 8, 1);
    dangling_array.insert(
        "Filter".to_string(),
        Object::Array(vec![
            Object::Name("ASCIIHexDecode".to_string()),
            Object::Name("CCITTFaxDecode".to_string()),
        ]),
    );
    dangling_array.insert(
        "DecodeParms".to_string(),
        Object::Array(vec![Object::Null, Object::Reference(ObjectRef::new(99, 0))]),
    );
    let error = PageRenderer::image_mask_ccitt_params(&dangling_array, 8, 1, &minimal_pdf_doc())
        .expect_err("dangling array entry must fail");
    assert!(
        matches!(&error, Error::Image(message) if message.contains("array entry")),
        "unexpected dangling array-entry error: {error:?}"
    );

    let mut wrong_type = ccitt_mask_dict(8, 1, 8, 1);
    wrong_type.insert("DecodeParms".to_string(), Object::Reference(ObjectRef::new(4, 0)));
    let doc = pdf_doc_with_extra_object(Some(b"42"));
    let result = PageRenderer::image_mask_ccitt_params(&wrong_type, 8, 1, &doc);
    assert!(
        matches!(result, Err(Error::Image(message)) if message.contains("must be a dictionary"))
    );
}

#[test]
fn ccitt_image_mask_rejects_non_final_filter() {
    let mut dict = ccitt_mask_dict(8, 1, 8, 1);
    dict.insert(
        "Filter".to_string(),
        Object::Array(vec![
            Object::Name("CCITTFaxDecode".to_string()),
            Object::Name("ASCIIHexDecode".to_string()),
        ]),
    );
    let result = PageRenderer::image_mask_ccitt_params(&dict, 8, 1, &minimal_pdf_doc());
    assert!(matches!(result, Err(Error::Image(message)) if message.contains("final")));
}

#[test]
fn test_color_key_mask_range_logic() {
    // Two-component (e.g. grayscale-with-alpha style) sanity of the range
    // check: a component in [lo, hi] inclusive is masked.
    let ranges = [(10u32, 20u32), (100u32, 150u32)];

    // Both components in range -> masked (transparent).
    assert!(color_key_pixel_masked(&[15, 120], &ranges));
    // Boundaries are inclusive.
    assert!(color_key_pixel_masked(&[10, 100], &ranges));
    assert!(color_key_pixel_masked(&[20, 150], &ranges));
    // One component out of range -> not masked.
    assert!(!color_key_pixel_masked(&[9, 120], &ranges));
    assert!(!color_key_pixel_masked(&[15, 151], &ranges));
    // Length mismatch never masks.
    assert!(!color_key_pixel_masked(&[15], &ranges));
    assert!(!color_key_pixel_masked(&[], &ranges));

    // RGB color-key: only pixels equal to the exact keyed colour drop out.
    let rgb = [(255u32, 255u32), (0, 0), (0, 0)]; // pure red is transparent
    assert!(color_key_pixel_masked(&[255, 0, 0], &rgb));
    assert!(!color_key_pixel_masked(&[254, 0, 0], &rgb));
    assert!(!color_key_pixel_masked(&[255, 1, 0], &rgb));
}

/// An image's `/Intent` is used for it; without one, the graphics
/// state's intent is, not the initial RelativeColorimetric.
#[test]
fn test_an_image_takes_its_own_intent_or_the_graphics_states() {
    use crate::color::RenderingIntent;
    let image = |intent: Option<&str>| {
        let mut dict = HashMap::new();
        if let Some(i) = intent {
            dict.insert("Intent".to_string(), Object::Name(i.to_string()));
        }
        Object::Stream {
            dict,
            data: Vec::new().into(),
        }
    };
    assert_eq!(
        image_rendering_intent(&image(Some("Saturation")), "Perceptual"),
        RenderingIntent::Saturation
    );
    assert_eq!(image_rendering_intent(&image(None), "Perceptual"), RenderingIntent::Perceptual);
    assert_eq!(
        image_rendering_intent(&image(None), "AbsoluteColorimetric"),
        RenderingIntent::AbsoluteColorimetric
    );
}

#[test]
fn test_parse_color_key_mask() {
    // Well-formed 3-component array.
    let arr = vec![
        Object::Integer(0),
        Object::Integer(10),
        Object::Integer(20),
        Object::Integer(30),
        Object::Integer(40),
        Object::Integer(50),
    ];
    assert_eq!(parse_color_key_mask(&arr, 3), Some(vec![(0, 10), (20, 30), (40, 50)]));

    // Wrong length for ncomp -> None.
    assert_eq!(parse_color_key_mask(&arr, 2), None);
    // ncomp == 0 -> None.
    assert_eq!(parse_color_key_mask(&arr, 0), None);
    // min > max -> None.
    let bad = vec![Object::Integer(30), Object::Integer(10)];
    assert_eq!(parse_color_key_mask(&bad, 1), None);
    // Negative bound -> None.
    let neg = vec![Object::Integer(-1), Object::Integer(10)];
    assert_eq!(parse_color_key_mask(&neg, 1), None);
    // Non-integer entry -> None.
    let non_int = vec![Object::Real(1.5), Object::Integer(10)];
    assert_eq!(parse_color_key_mask(&non_int, 1), None);
}

#[test]
fn tiling_pattern_axis_tile_range_covers_region() {
    // A 10-px cell anchored at device x=0, stepping every 10 px, must
    // cover the region [5, 45] with tiles i = 0..=4.
    let (lo, hi) = axis_tile_range(5.0, 45.0, 0.0, 10.0, 10.0);
    assert!(lo <= 0, "lo {lo} should include tile 0");
    assert!(hi >= 4, "hi {hi} should include tile 4");
    for i in 0..=4 {
        assert!(lo <= i && i <= hi, "tile {i} must be in [{lo},{hi}]");
    }
    assert!(hi < 100 && lo > -100);
}

#[test]
fn tiling_pattern_axis_tile_range_negative_step() {
    // A flipped pattern axis (negative device step) must still yield a
    // valid, region-covering range.
    let (lo, hi) = axis_tile_range(0.0, 30.0, 0.0, 10.0, -10.0);
    assert!(lo <= hi);
    assert!(lo <= -3 && hi >= 0, "range [{lo},{hi}] must cover i in [-3,0]");
}

#[test]
fn tiling_pattern_axis_tile_range_offset_anchor() {
    // Non-zero cell anchor: cell width 20, anchored at x=100, step 20,
    // region [130, 175] → tiles i=1,2,3 all included.
    let (lo, hi) = axis_tile_range(130.0, 175.0, 100.0, 20.0, 20.0);
    for i in 1..=3 {
        assert!(lo <= i && i <= hi, "tile {i} must be in [{lo},{hi}]");
    }
}

#[test]
fn test_cmyk_to_rgb_white() {
    let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 0.0);
    assert!((r - 1.0).abs() < 0.001);
    assert!((g - 1.0).abs() < 0.001);
    assert!((b - 1.0).abs() < 0.001);
}

#[test]
fn test_cmyk_to_rgb_black() {
    // Process inks (not additive): 100% K is the K ink #231F20, NOT #000000.
    let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
    let q = |v: f32| (v * 255.0).round() as u8;
    assert_eq!([q(r), q(g), q(b)], [0x23, 0x1F, 0x20]);
}

#[test]
fn test_cmyk_to_rgb_pure_cyan() {
    // Process inks (not additive): 100% cyan is #00ADEF, NOT #00FFFF.
    let (r, g, b) = cmyk_to_rgb(1.0, 0.0, 0.0, 0.0);
    let q = |v: f32| (v * 255.0).round() as u8;
    assert_eq!([q(r), q(g), q(b)], [0x00, 0xAD, 0xEF]);
}

#[test]
fn test_negative_rect_normalization() {
    // Negative height: re 100 200 50 -30 → should normalize to (100, 170, 50, 30)
    let x: f32 = 100.0;
    let y: f32 = 200.0;
    let w: f32 = 50.0;
    let h: f32 = -30.0;
    let (nx, nw) = if w < 0.0 { (x + w, -w) } else { (x, w) };
    let (ny, nh) = if h < 0.0 { (y + h, -h) } else { (y, h) };
    assert!((nx - 100.0).abs() < 0.001);
    assert!((ny - 170.0).abs() < 0.001);
    assert!((nw - 50.0).abs() < 0.001);
    assert!((nh - 30.0).abs() < 0.001);
}

#[test]
fn test_negative_rect_both_negative() {
    let x: f32 = 100.0;
    let y: f32 = 200.0;
    let w: f32 = -50.0;
    let h: f32 = -30.0;
    let (nx, nw) = if w < 0.0 { (x + w, -w) } else { (x, w) };
    let (ny, nh) = if h < 0.0 { (y + h, -h) } else { (y, h) };
    assert!((nx - 50.0).abs() < 0.001);
    assert!((ny - 170.0).abs() < 0.001);
    assert!((nw - 50.0).abs() < 0.001);
    assert!((nh - 30.0).abs() < 0.001);
}

// -----------------------------------------------------------------
// WS1.5b — text render modes 4–7 "add to clip" (ISO 32000-1 §9.4.1 /
// §9.3.6 Table 106).
// -----------------------------------------------------------------

/// The crux of the ET application: the accumulated glyph silhouette is
/// converted to an alpha `Mask` and AND-ed into the current clip, so
/// subsequent content survives only where it falls inside BOTH the text
/// shape and the pre-existing clip. This exercises the exact
/// `Mask::from_pixmap(Alpha)` + `intersect_with_inherited` path the `ET`
/// arm runs, minus glyph shaping (which the coverage rasteriser handles).
#[test]
fn text_clip_intersects_glyph_silhouette_within_existing_clip() {
    use tiny_skia::{Color, FillRule, Mask, MaskType, Paint, PathBuilder, Pixmap, Rect, Transform};

    let w = 20u32;
    let h = 20u32;

    // Simulated accumulated text-clip silhouette: an opaque-black square
    // covering the page's centre (x,y in 5..15). This is what
    // `accumulate_text_clip_*` leaves in the scratch pixmap after a
    // mode-≥4 show.
    let mut scratch = Pixmap::new(w, h).unwrap();
    let mut paint = Paint::default();
    paint.set_color(Color::BLACK);
    paint.anti_alias = false;
    let sil = Rect::from_xywh(5.0, 5.0, 10.0, 10.0).unwrap();
    scratch.fill_rect(sil, &paint, Transform::identity(), None);

    // Degenerate guard: a silhouette WITH coverage reports true.
    let has_coverage = scratch
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] != 0);
    assert!(has_coverage, "painted silhouette must report coverage");

    // Existing clip: top half of the page (y in 0..10) fully inside.
    let mut existing = Mask::new(w, h).unwrap();
    let mut pb = PathBuilder::new();
    pb.push_rect(Rect::from_xywh(0.0, 0.0, 20.0, 10.0).unwrap());
    existing.fill_path(&pb.finish().unwrap(), FillRule::Winding, false, Transform::identity());

    // ET path: alpha mask from the silhouette, AND-ed with the clip.
    let text_mask = Mask::from_pixmap(scratch.as_ref(), MaskType::Alpha);
    let result = super::intersect_with_inherited(text_mask, Some(&existing));

    let at = |x: u32, y: u32| result.data()[(y * w + x) as usize];
    // Inside silhouette AND inside clip -> kept.
    assert_eq!(at(7, 7), 255, "kept where text ∩ clip");
    // Inside silhouette but BELOW the clip (y=12) -> removed by the clip.
    assert_eq!(at(7, 12), 0, "clip must not be widened past its bound");
    // Inside clip but OUTSIDE the silhouette (x=2) -> removed by the text.
    assert_eq!(at(2, 2), 0, "content outside the glyph shape is clipped away");
    // Corner outside both -> background.
    assert_eq!(at(18, 18), 0, "corner outside the glyph stays background");
}

/// An accumulator that saw only whitespace / outline-less glyphs is fully
/// transparent; the `ET` arm must treat that as degenerate and leave the
/// clip untouched rather than collapsing it to an empty region.
#[test]
fn text_clip_empty_accumulator_is_degenerate() {
    use tiny_skia::Pixmap;
    let scratch = Pixmap::new(16, 16).unwrap(); // fresh -> fully transparent
    let has_coverage = scratch
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px[3] != 0);
    assert!(!has_coverage, "empty accumulator must be treated as no clip change");
}

/// The coverage graphics state used to rasterise the clip silhouette must
/// force fill mode 0 (so clip-only mode-7 / invisible mode-3 glyphs still
/// rasterise their outline — the text rasteriser paints those modes with
/// transparent paint, which would otherwise yield an empty silhouette and
/// silently drop the clip) while forcing opaque paint (so alpha == coverage).
#[test]
fn coverage_gs_forces_fill_mode_for_clip_silhouette() {
    use crate::content::graphics_state::GraphicsState;
    for visible_mode in [3u8, 4, 5, 6, 7] {
        let mut gs = GraphicsState::default();
        gs.render_mode = visible_mode;
        gs.fill_alpha = 0.3;
        let cov = super::PageRenderer::coverage_only_gs(&gs);
        assert_eq!(
            cov.render_mode, 0,
            "coverage must fill regardless of visible mode {visible_mode}"
        );
        assert_eq!(cov.fill_alpha, 1.0, "coverage must be opaque");
        assert!(cov.smask.is_none(), "coverage must strip SMask");
    }
}

// ---------------------------------------------------------------------
// Helper-level pins for the text-resolution splice.
//
// The text-side integration tests in
// `tests/test_render_resolution_pipeline_qa_wave*.rs` exercise the
// full renderer end-to-end, but two properties are not directly
// observable from there today:
//
//   * Stroke-side resolution. The text rasteriser does not currently
//     paint stroked glyphs, so the spliced stroke colour never reaches
//     the pixmap. We probe it here by inspecting the
//     `GraphicsState` the helper returns.
//
//   * Helper-returns-`None` on the no-op-splice path. The
//     integration test asserts the rendered output is unchanged when
//     the resolved RGBA equals the GS field already set, which holds
//     whether the helper returns `None` or `Some(clone)`. We probe
//     the return value directly here.
//
// Both probes call `pipeline_resolve_text_colors` directly. The
// wider integration coverage stays untouched.
// ---------------------------------------------------------------------

use crate::content::graphics_state::GraphicsState;
use crate::rendering::resolution::test_support::fixture_doc;
use smallvec::smallvec;
use std::collections::HashMap;

fn type4_magenta_separation_space() -> Object {
    // `{ 0.0 exch 0.0 0.0 }` — at full tint this yields CMYK(0,1,0,0),
    // which the colour resolver converts to RGB ≈ (1, 0, 1) (magenta).
    // Same shape as the colour-stage and pipeline regression tests.
    let program = b"{ 0.0 exch 0.0 0.0 }";
    let mut func_dict: HashMap<String, Object> = HashMap::new();
    func_dict.insert("FunctionType".into(), Object::Integer(4));
    func_dict.insert("Domain".into(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
    func_dict.insert(
        "Range".into(),
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(1),
            Object::Integer(0),
            Object::Integer(1),
            Object::Integer(0),
            Object::Integer(1),
            Object::Integer(0),
            Object::Integer(1),
        ]),
    );
    let func_obj = Object::Stream {
        dict: func_dict,
        data: program.to_vec().into(),
    };
    Object::Array(vec![
        Object::Name("Separation".into()),
        Object::Name("MagentaSpot".into()),
        Object::Name("DeviceCMYK".into()),
        func_obj,
    ])
}

/// Table 165, NoRotate: the rectangle's upper-left corner stays where the
/// page puts it, and the space around it is upright at the page's scale.
#[test]
fn unrotated_about_keeps_the_corner_and_drops_the_rotation() {
    // A 200 × 200 page turned 90° at 2× scale: (x, y) → (2y, 2x).
    let page = Transform::from_row(0.0, 2.0, 2.0, 0.0, 0.0, 0.0);
    let t = unrotated_about(page, 100.0, 50.0);
    let mut p = [
        tiny_skia::Point::from_xy(100.0, 50.0),
        tiny_skia::Point::from_xy(110.0, 50.0),
        tiny_skia::Point::from_xy(100.0, 40.0),
    ];
    t.map_points(&mut p);
    assert_eq!((p[0].x, p[0].y), (100.0, 200.0), "the corner stays");
    assert_eq!((p[1].x, p[1].y), (120.0, 200.0), "x runs right");
    assert_eq!((p[2].x, p[2].y), (100.0, 220.0), "y runs down the image");
}

/// §7.3.10: an appearance's /BBox and /Matrix, and their entries, may
/// be indirect; the fit reads them direct.
#[test]
fn appearance_geometry_is_resolved_before_the_fit() {
    let doc = fixture_doc();
    let mut dict = std::collections::HashMap::new();
    dict.insert(
        "BBox".to_string(),
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(20),
            Object::Integer(20),
        ]),
    );
    let direct = with_direct_geometry(&dict, &doc);
    assert!(matches!(
        appearance_fit_matrix(&direct, &[0.0, 0.0, 100.0, 100.0]),
        AppearanceFit::Fit(t) if (t.sx - 5.0).abs() < 1e-6
    ));
    assert!(crate::annotation_types::is_standard_annotation_subtype("Widget"));
    assert!(!crate::annotation_types::is_standard_annotation_subtype("Unregistered"));
}

/// A glyph that reaches the edge of its declared box is painted directly, not
/// knocked out, but the scratch rasters were made and the glyph rendered twice
/// to find that out: the budget is charged for them either way, or a font whose
/// box is always too small would make them for every glyph of a long text.
#[test]
fn type3_knockout_charges_its_budget_for_a_glyph_that_outgrows_its_box() {
    let doc = fixture_doc();
    let mut renderer = PageRenderer::new(RenderOptions::default());
    let mut pixmap = Pixmap::new(100, 100).unwrap();
    let mut gs = GraphicsState::default();
    gs.fill_alpha = 0.5;
    // A text object under /TK true: the backdrop the knockout reads.
    let _knockout = crate::rendering::text_rasterizer::TextKnockoutGuard::begin(true);
    let colours = Type3Colours {
        fill: (0.0, 0.0, 0.0),
        stroke: (0.0, 0.0, 0.0),
        fill_alpha: 0.5,
        stroke_alpha: 0.5,
    };
    // The glyph fills far more than the 50 x 50 box it is given.
    let proc: &[u8] = b"100 0 0 0 100 100 d1 -100000 -100000 200000 200000 re f";
    let before = renderer.type3_knockout_pixels;
    let knocked_out = renderer.knock_out_type3_glyph(
        &mut pixmap,
        proc,
        Transform::identity(),
        &doc,
        0,
        &Object::Dictionary(std::collections::HashMap::new()),
        colours,
        &gs,
        (25, 25, 75, 75),
    );
    assert!(!knocked_out, "the glyph is larger than its box: painted directly");
    assert_eq!(before - renderer.type3_knockout_pixels, 2500, "the 50 x 50 scratch is charged");
    assert!(renderer.type3_knockout_reported, "and the fallback is reported");
}

/// §9.6.5, Table 113: a `d1` glyph is painted in the text's colours; a
/// stroke colour it sets itself is ignored, while a `d0` glyph keeps it.
#[test]
fn type3_d1_glyph_strokes_in_the_texts_colour() {
    let doc = fixture_doc();
    let blue = Type3Colours {
        fill: (0.0, 0.0, 1.0),
        stroke: (0.0, 0.0, 1.0),
        fill_alpha: 1.0,
        stroke_alpha: 1.0,
    };
    let stroke_at_centre = |proc: &[u8]| {
        let mut renderer = PageRenderer::new(RenderOptions::default());
        let mut pixmap = Pixmap::new(20, 20).unwrap();
        renderer
            .render_type3_glyph(
                &mut pixmap,
                proc,
                Transform::identity(),
                &doc,
                0,
                &Object::Dictionary(HashMap::new()),
                blue,
            )
            .unwrap();
        let p = pixmap.pixel(10, 10).unwrap().demultiply();
        (p.red(), p.green(), p.blue())
    };
    assert_eq!(
        stroke_at_centre(b"20 0 0 0 20 20 d1 1 0 0 RG 4 w 0 10 m 20 10 l S"),
        (0, 0, 255)
    );
    assert_eq!(stroke_at_centre(b"20 0 d0 1 0 0 RG 4 w 0 10 m 20 10 l S"), (255, 0, 0));
}

#[test]
fn pipeline_resolve_text_colors_strokes_magenta_under_tr1() {
    // T-1 stroke-side resolution probe.
    //
    // Construct a `PageRenderer` with a Separation/DeviceCMYK/Type-4
    // colour space attached to the stroke side. Under Tr=1 the
    // helper must resolve the stroke side through the pipeline and
    // yield the Type-4-evaluated RGB on the `stroke` channel of the
    // returned `ResolvedColors`. The legacy `1.0 - tint = 0`
    // fallback would put black on the stroke channel; the pipeline
    // must produce magenta (R high, G low, B high).
    let mut renderer = PageRenderer::new(RenderOptions::default());
    renderer.color_spaces =
        HashMap::from([("SpotMagenta".to_string(), type4_magenta_separation_space())]).into();

    let mut gs = GraphicsState::new();
    gs.render_mode = 1; // Stroke-only text.
    gs.stroke_color_space = "SpotMagenta".to_string();
    gs.stroke_color_components = smallvec![1.0]; // full tint
                                                 // Leave fill side at the GraphicsState default (DeviceGray, no
                                                 // components) so a stray fill-side resolve attempt would fail
                                                 // out — keeping the assertion focused on the stroke channel.

    let doc = fixture_doc();
    let colors = renderer
        .pipeline_resolve_text_colors(&doc, &gs)
        .expect("Tr=1 stroke side must produce ResolvedColors");

    let (r, g, b, _a) = colors.stroke.expect("Tr=1 must populate the stroke side");
    // Process-ink magenta corner #EC008C = (0.9255, 0, 0.5490); the
    // legacy 1-tint=0 fallback would put black on the stroke channel.
    assert!(
        (r - 0.9255).abs() < 0.02 && g < 0.02 && (b - 0.5490).abs() < 0.02,
        "stroke side must be process-ink magenta (Type-4 evaluated), \
             not the legacy 1-tint=0 black; got ({r}, {g}, {b})"
    );
    // The fill channel must not have been resolved — the helper
    // selects only the side(s) the Tr mode names.
    assert!(colors.fill.is_none(), "Tr=1 must not touch the fill side");
}

#[test]
fn pipeline_resolve_paint_gs_short_circuits_when_resolved_matches_gs() {
    // D-3 short-circuit. With a DeviceRGB fill already set on `gs`,
    // the pipeline resolves to the same (r, g, b, alpha) as
    // `gs.fill_color_rgb` / `gs.fill_alpha`. The helper must skip
    // the GraphicsState clone in that case and return `None` — the
    // caller borrows `gs` directly. This keeps the Device-family
    // path (the common case) allocation-free.
    let renderer = PageRenderer::new(RenderOptions::default());

    let mut gs = GraphicsState::new();
    gs.fill_color_space = "DeviceRGB".to_string();
    gs.fill_color_components = smallvec![0.25, 0.5, 0.75];
    // The dispatcher's inline path keeps `gs.fill_color_rgb` in
    // sync with the components; mirror that here so the
    // short-circuit comparison sees a true no-op.
    gs.fill_color_rgb = (0.25, 0.5, 0.75);
    gs.fill_alpha = 1.0;

    let doc = fixture_doc();
    assert!(
        renderer
            .pipeline_resolve_paint_gs(&doc, &gs, PipelinePaintKind::PathFill)
            .is_none(),
        "Device-family fill that resolves to the same RGBA as gs must short-circuit"
    );
}

#[test]
fn pipeline_resolve_paint_gs_image_mask_short_circuits_same_as_path_fill() {
    // Wave 3 pin. `PipelinePaintKind::ImageMask` must follow the
    // same fill-only resolve-and-short-circuit rules as
    // `PipelinePaintKind::PathFill`: a Device-family fill whose
    // resolved RGBA already matches `gs.fill_color_rgb` returns
    // `None` (no clone), and the stroke side is never touched.
    let renderer = PageRenderer::new(RenderOptions::default());

    let mut gs = GraphicsState::new();
    gs.fill_color_space = "DeviceRGB".to_string();
    gs.fill_color_components = smallvec![0.25, 0.5, 0.75];
    gs.fill_color_rgb = (0.25, 0.5, 0.75);
    gs.fill_alpha = 1.0;

    let doc = fixture_doc();
    assert!(
        renderer
            .pipeline_resolve_paint_gs(&doc, &gs, PipelinePaintKind::ImageMask)
            .is_none(),
        "ImageMask Device-family fill matching gs must short-circuit"
    );
}

#[test]
fn pipeline_resolve_paint_gs_image_mask_resolves_type4_separation_fill() {
    // ImageMask capability pin. With a Separation/DeviceCMYK Type 4
    // colour space on the fill side, the `ImageMask` variant must
    // produce a spliced `GraphicsState` whose `fill_color_rgb` is
    // the Type 4 program output (magenta), NOT the legacy
    // `1 - tint = 0` black. Same helper, same colour-stage path,
    // just driven by the ImageMask variant.
    let mut renderer = PageRenderer::new(RenderOptions::default());
    renderer.color_spaces =
        HashMap::from([("SpotMagenta".to_string(), type4_magenta_separation_space())]).into();

    let mut gs = GraphicsState::new();
    gs.fill_color_space = "SpotMagenta".to_string();
    gs.fill_color_components = smallvec![1.0]; // full tint
    gs.fill_color_rgb = (0.0, 0.0, 0.0); // legacy 1-tint=0 black
    gs.fill_alpha = 1.0;

    let doc = fixture_doc();
    let spliced = renderer
        .pipeline_resolve_paint_gs(&doc, &gs, PipelinePaintKind::ImageMask)
        .expect("Type 4 Separation fill must splice through ImageMask variant");

    let (r, g, b) = spliced.fill_color_rgb;
    // Process-ink magenta corner #EC008C = (0.9255, 0, 0.5490).
    assert!(
        (r - 0.9255).abs() < 0.02 && g < 0.02 && (b - 0.5490).abs() < 0.02,
        "ImageMask fill must be process-ink magenta (Type 4 evaluated), not legacy black; got ({r}, {g}, {b})"
    );
    // Stroke side must remain untouched — the variant is fill-only.
    assert_eq!(
        spliced.stroke_color_rgb, gs.stroke_color_rgb,
        "ImageMask variant must not touch the stroke channel"
    );
}

#[test]
fn pipeline_resolve_text_colors_short_circuits_when_resolved_matches_gs() {
    // Same short-circuit on the text-side helper, Tr=0 fill-only:
    // a DeviceRGB whose resolved value equals the current gs fields
    // must produce no override (no per-element paint.set_color in
    // the rasteriser).
    let renderer = PageRenderer::new(RenderOptions::default());

    let mut gs = GraphicsState::new();
    gs.render_mode = 0;
    gs.fill_color_space = "DeviceRGB".to_string();
    gs.fill_color_components = smallvec![0.1, 0.2, 0.3];
    gs.fill_color_rgb = (0.1, 0.2, 0.3);
    gs.fill_alpha = 1.0;

    let doc = fixture_doc();
    assert!(
        renderer.pipeline_resolve_text_colors(&doc, &gs).is_none(),
        "Device-family text fill that resolves to the same RGBA as gs must short-circuit"
    );
}

#[test]
fn rgba_matches_within_epsilon() {
    // The tolerance must absorb single-ulp drift from intermediate
    // computations but reject any real colour change.
    assert!(rgba_matches((0.25, 0.5, 0.75, 1.0), (0.25, 0.5, 0.75), 1.0));
    // Sub-epsilon drift on every channel still matches.
    let drift = RGBA_MATCH_EPSILON * 0.5;
    assert!(rgba_matches(
        (0.25 + drift, 0.5 + drift, 0.75 + drift, 1.0 + drift),
        (0.25, 0.5, 0.75),
        1.0
    ));
    // Anything beyond the epsilon is a real change and must not
    // short-circuit — single-channel mismatch is enough.
    assert!(!rgba_matches((0.26, 0.5, 0.75, 1.0), (0.25, 0.5, 0.75), 1.0));
    assert!(!rgba_matches((0.25, 0.5, 0.75, 0.5), (0.25, 0.5, 0.75), 1.0));
}

// ---------------------------------------------------------------------
// `pipeline_resolve_components` helper unit pins.
//
// The shading integration tests in
// `tests/test_render_resolution_pipeline_qa_wave*.rs` probe the
// helper through the renderer. These unit pins probe the helper's
// own contract directly, so a regression in routing (e.g.
// Device-family short-circuit vs Spaced dispatch) shows up at the
// helper level before any pixel-comparison machinery is involved.
// ---------------------------------------------------------------------

#[test]
fn pipeline_resolve_components_resolves_type4_separation_to_correct_rgba() {
    // Capability pin. The Separation/DeviceCMYK/Type-4 space at
    // full tint must come out as magenta after the pipeline runs
    // the PostScript program — the same regression case the
    // colour-stage and full-pipeline unit tests pin at lower
    // levels, here verified via the wave-4 shading-endpoint
    // overload.
    let renderer = PageRenderer::new(RenderOptions::default());

    let space = type4_magenta_separation_space();
    let doc = fixture_doc();
    let color_spaces = ColorSpaces::default();

    let rgba = renderer
        .pipeline_resolve_components(&doc, &color_spaces, &space, &[1.0], 1.0)
        .expect("Type 4 Separation full-tint must resolve to Some(rgba)");
    let (r, g, b, a) = rgba;
    assert!(
        (r - 0.9255).abs() < 1.0e-3
            && g.abs() < 1.0e-3
            && (b - 0.5490).abs() < 1.0e-3
            && (a - 1.0).abs() < 1.0e-3,
        "Type 4 Separation at tint=1 must produce process-ink magenta RGBA \
             (#EC008C ≈ 0.9255, 0, 0.5490, 1); got ({r}, {g}, {b}, {a})"
    );
}

/// §8.7.3.3: an uncoloured pattern's colour is its operands in the
/// underlying space, through that space's own conversion — a
/// Separation's tint transform, Lab's CIE conversion — not read as RGB
/// or as grey from the first operand.
#[test]
fn test_uncoloured_pattern_rgb_resolves_in_the_underlying_space() {
    let renderer = PageRenderer::new(RenderOptions::default());
    let doc = fixture_doc();
    let (r, g, b) = renderer
        .uncoloured_pattern_rgb(&doc, &type4_magenta_separation_space(), &[1.0])
        .unwrap();
    assert!(r > 0.9 && g < 0.05 && b > 0.5 && b < 0.6, "({r}, {g}, {b})");

    let lab = Object::Array(vec![
        Object::Name("Lab".into()),
        Object::Dictionary(HashMap::from([(
            "WhitePoint".to_string(),
            Object::Array(vec![Object::Real(0.9505), Object::Real(1.0), Object::Real(1.089)]),
        )])),
    ]);
    let (r, g, b) = renderer
        .uncoloured_pattern_rgb(&doc, &lab, &[50.0, 0.0, 0.0])
        .unwrap();
    assert!(
        (r - g).abs() < 0.05 && (g - b).abs() < 0.05 && (0.35..0.65).contains(&r),
        "({r}, {g}, {b})"
    );
}

fn lab_dict(white_point: Option<&[f64]>, range: Option<&[f64]>) -> Object {
    let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
    let mut dict = HashMap::new();
    if let Some(w) = white_point {
        dict.insert("WhitePoint".to_string(), reals(w));
    }
    if let Some(r) = range {
        dict.insert("Range".to_string(), reals(r));
    }
    Object::Dictionary(dict)
}

/// §8.6.5.4, Table 65: L* is 0..100 and a*, b* are bounded by /Range
/// (default -100..100); "component values falling outside the specified
/// range shall be adjusted to the nearest valid value without error
/// indication" (§8.6.5.1). The projection itself does this, for every
/// caller (a backdrop, an uncoloured pattern, a DeviceN alternate).
#[test]
fn test_lab_projection_clamps_components_to_l_star_and_range() {
    let dict = lab_dict(Some(&[0.9505, 1.0, 1.089]), Some(&[-50.0, 60.0, -20.0, 30.0]));
    let at = |l: f32, a: f32, b: f32| project_lab_to_rgb(&dict, &[l, a, b]).unwrap();
    assert_eq!(at(150.0, 0.0, 0.0), at(100.0, 0.0, 0.0), "L* above 100");
    assert_eq!(at(-20.0, 0.0, 0.0), at(0.0, 0.0, 0.0), "L* below 0");
    assert_eq!(at(50.0, 500.0, 0.0), at(50.0, 60.0, 0.0), "a* above /Range");
    assert_eq!(at(50.0, -500.0, 0.0), at(50.0, -50.0, 0.0), "a* below /Range");
    assert_eq!(at(50.0, 0.0, 400.0), at(50.0, 0.0, 30.0), "b* above /Range");
    assert_eq!(at(50.0, 0.0, -400.0), at(50.0, 0.0, -20.0), "b* below /Range");
    // Inside the range nothing moves.
    assert_ne!(at(50.0, 10.0, 0.0), at(50.0, 20.0, 0.0));
    // The default /Range is -100..100.
    let plain = lab_dict(Some(&[0.9505, 1.0, 1.089]), None);
    assert_eq!(
        project_lab_to_rgb(&plain, &[50.0, 300.0, 0.0]),
        project_lab_to_rgb(&plain, &[50.0, 100.0, 0.0])
    );
}

/// §8.6.5.4, Table 65: /WhitePoint needs Xw > 0, Yw = 1 and Zw > 0.
/// Anything else is reported with a structured warning and the default
/// white (D65) is used in its place, rather than rendering colour from a
/// white that cannot exist.
#[test]
fn test_lab_with_an_invalid_white_point_warns_and_uses_the_default_white() {
    let default = lab_dict(Some(&[0.9505, 1.0, 1.089]), None);
    let expected = project_lab_to_rgb(&default, &[60.0, 20.0, -10.0]);
    for bad in [
        Some(&[0.9505, 0.5, 1.089][..]),
        Some(&[-0.9505, 1.0, 1.089][..]),
        Some(&[0.9505, 1.0, 0.0][..]),
        Some(&[0.9505, 1.0][..]),
        None,
    ] {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let dict = lab_dict(bad, None);
        assert_eq!(project_lab_to_rgb(&dict, &[60.0, 20.0, -10.0]), expected, "{bad:?}");
        let warnings = crate::extractors::warnings::drain_global_warnings();
        assert!(
            warnings.iter().any(|w| w.message.contains("WhitePoint")),
            "{bad:?} is reported: {warnings:?}"
        );
    }
    // A valid white point is neither replaced nor reported.
    let _ = crate::extractors::warnings::drain_global_warnings();
    let d50 = lab_dict(Some(&[0.9642, 1.0, 0.8249]), None);
    assert_ne!(project_lab_to_rgb(&d50, &[60.0, 20.0, -10.0]), expected);
    assert!(!crate::extractors::warnings::drain_global_warnings()
        .iter()
        .any(|w| w.message.contains("WhitePoint")));
}

/// §8.6.5.4, Table 70: a CalRGB backdrop's D50 white is carried to the
/// output's white, as a CalRGB fill's is, not read through the D65
/// matrix as a yellowish white.
#[test]
fn test_cal_rgb_backdrop_adapts_its_white_point() {
    // A diagonal /Matrix takes (1, 1, 1) to the D50 white itself.
    let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
    let dict = Object::Dictionary(HashMap::from([
        ("WhitePoint".to_string(), reals(&[0.9642, 1.0, 0.8249])),
        (
            "Matrix".to_string(),
            reals(&[0.9642, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.8249]),
        ),
    ]));
    let (x, y, z) = crate::color::CalRgb::from_dict(dict.as_dict()).to_xyz(1.0, 1.0, 1.0);
    let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
    assert!(r > 0.98 && g > 0.98 && b > 0.98, "({r}, {g}, {b})");
}

#[test]
fn pipeline_resolve_components_short_circuits_for_device_families() {
    // Parity pin. For DeviceRGB / DeviceGray / DeviceCMYK the
    // pipeline must produce the same RGBA the inline shading
    // path would compute (modulo the inline path's
    // long-standing DeviceCMYK truncation bug, which is the
    // entire reason wave 4 exists). The pin here is on the
    // resolver's behaviour, not on the inline path: for each
    // device family the resolved RGBA must equal the
    // mathematically-correct device→RGB conversion.
    let renderer = PageRenderer::new(RenderOptions::default());
    let doc = fixture_doc();
    let color_spaces = ColorSpaces::default();

    // DeviceRGB: components pass through verbatim.
    let rgb_space = Object::Name("DeviceRGB".to_string());
    let rgba = renderer
        .pipeline_resolve_components(&doc, &color_spaces, &rgb_space, &[0.5, 0.25, 0.75], 0.8)
        .expect("DeviceRGB must resolve");
    let (r, g, b, a) = rgba;
    assert!(
        (r - 0.5).abs() < 1.0e-6
            && (g - 0.25).abs() < 1.0e-6
            && (b - 0.75).abs() < 1.0e-6
            && (a - 0.8).abs() < 1.0e-6,
        "DeviceRGB must pass components through verbatim with alpha folded; got ({r}, {g}, {b}, {a})"
    );

    // DeviceGray: single component expanded to (g, g, g).
    let gray_space = Object::Name("DeviceGray".to_string());
    let rgba = renderer
        .pipeline_resolve_components(&doc, &color_spaces, &gray_space, &[0.42], 1.0)
        .expect("DeviceGray must resolve");
    let (r, g, b, _a) = rgba;
    assert!(
        (r - 0.42).abs() < 1.0e-6 && (g - 0.42).abs() < 1.0e-6 && (b - 0.42).abs() < 1.0e-6,
        "DeviceGray must expand the single component to (g, g, g); got ({r}, {g}, {b})"
    );

    // DeviceCMYK: process-ink conversion (tetralinear over the 16
    // measured ink corners). Pure cyan (1, 0, 0, 0) lands on the
    // measured cyan corner #00ADEF = (0, 0.6784, 0.9373).
    let cmyk_space = Object::Name("DeviceCMYK".to_string());
    let rgba = renderer
        .pipeline_resolve_components(&doc, &color_spaces, &cmyk_space, &[1.0, 0.0, 0.0, 0.0], 1.0)
        .expect("DeviceCMYK must resolve");
    let (r, g, b, _a) = rgba;
    assert!(
        r.abs() < 1.0e-3 && (g - 0.6784).abs() < 1.0e-3 && (b - 0.9373).abs() < 1.0e-3,
        "DeviceCMYK pure cyan must map to process-ink #00ADEF (0, 0.6784, 0.9373); got ({r}, {g}, {b})"
    );
}

// Perf-regression probe: apply_pending_clip's only expensive work is the
// path-rasterization branch that runs when `pending_clip` is Some. A naive
// refactor (e.g. dropping the `Option::take` short-circuit, or treating
// every paint op as a fresh clip) would explode the materialization count
// to O(paint ops). This test pins the contract by driving the function
// directly with K paint-op-style invocations and N clip-state changes, and
// asserting the materialization count equals N — not K.
//
// The probe is serialized via `APC_PROBE_LOCK` because it reads / resets a
// process-wide AtomicU64. No other test in this mod calls
// `apply_pending_clip`, but the lock keeps the contract safe under future
// additions and under `cargo test -- --test-threads=1` parity.
static APC_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn apply_pending_clip_materializes_only_per_clip_state_change() {
    use crate::content::GraphicsStateStack;
    use std::sync::atomic::Ordering;
    use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

    let _guard = APC_PROBE_LOCK.lock().unwrap();

    let pixmap = Pixmap::new(200, 200).expect("pixmap");
    let gs_stack = GraphicsStateStack::new();
    let base_transform = Transform::identity();

    let make_clip_path = || {
        let mut pb = PathBuilder::new();
        pb.push_rect(Rect::from_xywh(10.0, 10.0, 50.0, 50.0).unwrap());
        pb.finish().unwrap()
    };

    // Scenario A: 1 clip-state change followed by K paint-op-style calls
    // with no pending clip. Only the first call should materialize.
    const K: usize = 100;
    APC_MATERIALIZED.store(0, Ordering::Relaxed);
    let mut clip_stack = ClipStack::new(None);
    let mut pending: Option<(tiny_skia::Path, FillRule)> =
        Some((make_clip_path(), FillRule::Winding));
    for _ in 0..K {
        apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);
    }
    let after_one_clip = APC_MATERIALIZED.load(Ordering::Relaxed);
    assert_eq!(
        after_one_clip, 1,
        "1 W operator followed by {K} paint ops must materialize the clip \
             mask exactly once (got {after_one_clip})"
    );

    // Scenario B: N clip-state changes each followed by K paint ops.
    // Materialization count must equal N, not K*N.
    const N: usize = 5;
    APC_MATERIALIZED.store(0, Ordering::Relaxed);
    let mut clip_stack = ClipStack::new(None);
    for _ in 0..N {
        let mut pending: Option<(tiny_skia::Path, FillRule)> =
            Some((make_clip_path(), FillRule::Winding));
        for _ in 0..K {
            apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);
        }
    }
    let after_n_clips = APC_MATERIALIZED.load(Ordering::Relaxed);
    assert_eq!(
        after_n_clips, N as u64,
        "{N} W operators each followed by {K} paint ops must materialize \
             exactly {N} times (got {after_n_clips})"
    );
}

/// `q` shares the clip mask with its parent, and a write un-shares
/// it — the two halves of the claim, asserted together because either
/// alone is satisfied by the wrong implementation.
///
/// Sharing without copy-on-write is fast and corrupts the parent. Copying
/// on every `q` is correct and is the cost being removed. Only the pair
/// distinguishes them, so this test counts the copies *and* checks the
/// parent's mask, and `tests/test_nested_clip_does_not_leak_into_the_
/// enclosing_scope.rs` asserts the rendered consequence.
/// A path paint whose device bounds miss the canvas is rejected
/// before it is colour-resolved and handed to the rasteriser, and the
/// crop it was rejected from is still that crop of the full render.
///
/// Four squares, one per quadrant with a margin, and a diagonal stroke in
/// the top-right one. Rendering the bottom-left quadrant as a region can
/// reach only the bottom-left square: the other three fills and the
/// stroke miss the crop pixmap and must be counted as rejected. The
/// full-page render rejects nothing, which is the control — a predicate
/// that fired on an on-canvas paint would be a visible bug elsewhere but
/// here shows up as a count. The region is then compared pixel for pixel
/// with the same rectangle of the full render, the property the region render's
/// image half is already pinned to in `tests/`.
#[test]
fn a_path_that_cannot_reach_the_canvas_is_rejected_and_the_crop_is_unchanged() {
    use std::sync::atomic::Ordering;

    let pdf = quadrant_squares_pdf();
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = crate::rendering::RenderOptions::default();
    opts.dpi = 72;

    let _guard = OFF_CANVAS_PROBE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    PATHS_REJECTED_OFF_CANVAS.store(0, Ordering::Relaxed);
    let full = crate::rendering::render_page(&doc, 0, &opts).expect("render");
    assert_eq!(
        PATHS_REJECTED_OFF_CANVAS.load(Ordering::Relaxed),
        0,
        "every paint on the page reaches the full canvas; none may be rejected"
    );

    PATHS_REJECTED_OFF_CANVAS.store(0, Ordering::Relaxed);
    let region = crate::rendering::render_page_region(&doc, 0, (0.0, 0.0, 100.0, 100.0), &opts)
        .expect("render region");
    let rejected = PATHS_REJECTED_OFF_CANVAS.load(Ordering::Relaxed);
    assert_eq!(
        rejected, 4,
        "three squares and the stroke lie wholly outside the bottom-left quadrant and \
             must be rejected before they are painted (rejected {rejected})"
    );

    let full = image::load_from_memory(&full.data)
        .expect("decode png")
        .to_rgba8();
    let region = image::load_from_memory(&region.data)
        .expect("decode png")
        .to_rgba8();
    assert_eq!((region.width(), region.height()), (100, 100));
    // The bottom-left quadrant of a 200-row page is rows 100..200.
    let differing = (0..100)
        .flat_map(|y| (0..100).map(move |x| (x, y)))
        .filter(|&(x, y)| region.get_pixel(x, y) != full.get_pixel(x, 100 + y))
        .count();
    assert_eq!(differing, 0, "the region must be that crop of the full render");
    // And the one square that does reach the crop was painted: its centre
    // is (50, 50) in PDF space, row 50 of the region.
    let blue = region.get_pixel(50, 50).0;
    assert!(
        blue[2] > 240 && blue[0] < 16,
        "the bottom-left square is on the crop and must paint (got {blue:?})"
    );
}

/// Serialises the off-canvas probe: it resets and reads a process-wide
/// counter that any other test's render would also advance.
static OFF_CANVAS_PROBE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A 200x200 page with a 60x60 square in each quadrant — blue at the
/// bottom left, red at the bottom right, green at the top left, black at
/// the top right — and a diagonal stroke across the top-right one. Each
/// square keeps a 20 pt margin from the quadrant edges so that a crop to
/// one quadrant leaves the other three strictly outside it. The stroke
/// keeps 30 pt: its ink may reach `width / 2 * miter_limit` past its
/// path (4 pt wide, the default limit of 10), which is 20 pt, and the
/// reject must not be asked to cut that closer than the outline can go.
fn quadrant_squares_pdf() -> Vec<u8> {
    let content: &[u8] = b"0 0 1 rg 20 20 60 60 re f \
                               1 0 0 rg 120 20 60 60 re f \
                               0 1 0 rg 20 120 60 60 re f \
                               0 0 0 rg 120 120 60 60 re f \
                               1 1 0 RG 4 w 130 130 m 180 180 l S";
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
        o4,
    ];
    assemble_pdf(&objs)
}

/// The soft-mask modulation visits only the pixels the paint
/// touched.
///
/// The rendered page is identical either way — `m * d + (1 - m) * d` is
/// `d` — so the saving is unobservable in the output and is asserted here
/// instead. `tests/test_a_soft_mask_modulates_only_what_the_paint_
/// touched.rs` asserts the behaviour that must not change.
#[test]
fn a_soft_mask_skips_the_pixels_the_paint_did_not_touch() {
    // A 200x200 page whose only masked paint is a 200x40 band: 8,000 of
    // the 40,000 pixels are touched, so at least three quarters of the
    // canvas must never be visited.
    let pdf = masked_band_pdf();
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = crate::rendering::RenderOptions::default();
    opts.dpi = 72;

    SMASK_PIXELS_SKIPPED.set(0);
    crate::rendering::render_page(&doc, 0, &opts).expect("render");
    let skipped = SMASK_PIXELS_SKIPPED.get();

    // The band is 40 of 200 rows. Everything above and below it is
    // untouched by the paint and must be skipped; the bound is stated
    // loosely because antialiasing at the band edges legitimately marks
    // a row either side.
    assert!(
        skipped >= 30_000,
        "a 200x40 band on a 200x200 page leaves at least 30,000 of the 40,000 \
             pixels untouched, and the modulation must not visit them (skipped {skipped})"
    );
    assert!(
        skipped < 40_000,
        "the band itself is painted, so the modulation must still visit those \
             pixels — skipping all 40,000 would mean the mask was never applied \
             (skipped {skipped})"
    );
}

/// The `/BC` backdrop is pre-filled only where the paint landed.
///
/// The backdrop is read by the modulation, and the modulation skips every
/// pixel the paint did not touch, so a backdrop written there is written
/// for nobody. The output is identical either way, which the assertions on
/// the pixels check by hand: `/BC [1]` is white, so the mask is 1 wherever
/// the group painted nothing and the band shows; the group paints the left
/// half black, so the mask is 0 there and the band is hidden.
#[test]
fn a_soft_mask_backdrop_is_prefilled_only_where_the_paint_landed() {
    let pdf = masked_band_pdf_with("/BC [1]", b"0 0 0 rg 0 0 100 200 re f");
    let doc = crate::document::PdfDocument::from_bytes(pdf).expect("open");
    let mut opts = crate::rendering::RenderOptions::default();
    opts.dpi = 72;

    SMASK_BACKDROP_PIXELS_SKIPPED.set(0);
    let png = crate::rendering::render_page(&doc, 0, &opts)
        .expect("render")
        .data;
    let skipped = SMASK_BACKDROP_PIXELS_SKIPPED.get();

    // Same bounds as the modulation test: the band is 40 of 200 rows, and
    // antialiasing may legitimately widen it by a row either side.
    assert!(
        skipped >= 30_000,
        "a 200x40 band on a 200x200 page leaves at least 30,000 of the 40,000 pixels \
             untouched, and the /BC pre-fill must not write them (skipped {skipped})"
    );
    assert!(
        skipped < 40_000,
        "the band itself is painted and reads the backdrop, so the pre-fill must still \
             cover it — skipping all 40,000 would mean no backdrop at all (skipped {skipped})"
    );

    // Output identity, derived from the fixture rather than from a second
    // render: the band is PDF y 80..120, image rows 80..120.
    let img = image::load_from_memory(&png)
        .expect("decode png")
        .to_rgba8();
    let shown = img.get_pixel(150, 100).0;
    let hidden = img.get_pixel(50, 100).0;
    let above = img.get_pixel(150, 40).0;
    assert!(
        shown[0] < 16 && shown[1] < 16 && shown[2] < 16,
        "right half: the group painted nothing, the white /BC backdrop gives mask 1, \
             the black band shows (got {shown:?})"
    );
    assert!(
        hidden[0] > 240 && hidden[1] > 240 && hidden[2] > 240,
        "left half: the group painted black, mask 0, the band is hidden (got {hidden:?})"
    );
    assert!(
        above[0] > 240 && above[1] > 240 && above[2] > 240,
        "above the band nothing was painted (got {above:?})"
    );
}

/// A 200x200 page with a luminosity soft mask over a 200x40 black band.
/// Shared by the tests above; kept beside them rather than in the fixture
/// file because the counters they drive are crate-private.
fn masked_band_pdf() -> Vec<u8> {
    masked_band_pdf_with("/BC [0]", b"1 1 1 rg 0 0 100 200 re f")
}

/// [`masked_band_pdf`] with the soft mask's `/BC` entry (`""` for none)
/// and the mask group's content stream chosen by the caller.
fn masked_band_pdf_with(backdrop: &str, mask_form: &[u8]) -> Vec<u8> {
    let content: &[u8] = b"/GS1 gs 0 0 0 rg 0 80 200 40 re f";
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /Resources << /ExtGState << /GS1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);
    objs.push(
        format!(
            "<< /Type /ExtGState /SMask << /Type /Mask /S /Luminosity /G 6 0 R {backdrop} >> >>"
        )
        .into_bytes(),
    );
    let mut o6 = format!(
        "<< /Type /XObject /Subtype /Form /FormType 1 /BBox [0 0 200 200] \
             /Resources << >> /Group << /Type /Group /S /Transparency /CS /DeviceGray >> \
             /Length {} >>\nstream\n",
        mask_form.len()
    )
    .into_bytes();
    o6.extend_from_slice(mask_form);
    o6.extend_from_slice(b"\nendstream");
    objs.push(o6);
    assemble_pdf(&objs)
}

/// Lay `objs` out as objects 1..=n of a PDF whose catalog is object 1.
pub(super) fn assemble_pdf(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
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

#[test]
fn test_a_turned_oversized_image_hands_the_blit_its_footprint_not_its_samples() {
    // 600 x 600 grey samples, a quarter turn round, on 72 x 72 device
    // pixels at 72 dpi.
    let side = 600usize;
    let samples = vec![128u8; side * side];
    let content: &[u8] = b"q 0 72 -72 0 72 0 cm /Im0 Do Q";
    let mut o4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    o4.extend_from_slice(content);
    o4.extend_from_slice(b"\nendstream");
    let mut o5 = format!(
        "<< /Type /XObject /Subtype /Image /Width {side} /Height {side} \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {} >>\nstream\n",
        samples.len()
    )
    .into_bytes();
    o5.extend_from_slice(&samples);
    o5.extend_from_slice(b"\nendstream");
    let pdf = assemble_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Contents 4 0 R \
              /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        o4,
        o5,
    ]);
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    BLIT_SOURCE_PIXELS.with(|n| n.set(0));
    let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72));
    renderer.render_page(&doc, 0).unwrap();
    let handed = BLIT_SOURCE_PIXELS.with(|n| n.get());
    assert_eq!(handed, 72 * 72, "a 600 x 600 image on a 72 x 72 footprint");
}

#[test]
fn nested_clips_share_until_written() {
    use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

    let _guard = APC_PROBE_LOCK.lock().unwrap();

    let pixmap = Pixmap::new(64, 64).expect("pixmap");
    let gs_stack = GraphicsStateStack::new();
    let base_transform = Transform::identity();
    let rect_path = |x, y, w, h| {
        let mut pb = PathBuilder::new();
        pb.push_rect(Rect::from_xywh(x, y, w, h).unwrap());
        pb.finish().unwrap()
    };

    // Establish an outer clip covering the left half.
    let mut clip_stack = ClipStack::new(None);
    let mut pending = Some((rect_path(0.0, 0.0, 32.0, 64.0), FillRule::Winding));
    apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);

    // `q`: share the parent's handle, exactly as the operator loop does.
    let parent = clip_stack.current().cloned().expect("outer clip present");
    clip_stack.save();
    assert_eq!(
        Arc::strong_count(&parent),
        3,
        "the mask must be SHARED across the save, not copied: the parent slot, \
             the child slot and this local handle are the three owners"
    );

    // A sample the outer clip admits and the inner one will not.
    let probe = |m: &tiny_skia::Mask| m.data()[32 * 64 + 8];
    let before = probe(&parent);
    assert!(before > 0, "the outer clip must admit the probe point to begin with");

    // Clip further inside the scope. This is the write, and it must copy.
    let mut pending = Some((rect_path(0.0, 0.0, 4.0, 64.0), FillRule::Winding));
    apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, base_transform, &gs_stack);

    // The child narrowed; the parent did not.
    let child = clip_stack.mask().expect("child clip");
    assert_eq!(
        probe(child),
        0,
        "the inner clip excludes the probe point, so the child's mask must be closed there"
    );
    assert_eq!(
        probe(&parent),
        before,
        "the parent's mask must be byte-for-byte what it was before the child clipped — \
             this is the assertion an in-place mutation of the shared allocation fails"
    );

    // `Q`: the child's copy is dropped and the parent is sole owner again.
    clip_stack.restore();
    assert_eq!(
        Arc::strong_count(&parent),
        2,
        "after the restore only the depth-0 slot and this local handle hold the mask"
    );
}

/// A clip path intersected into an existing mask must produce, byte for
/// byte, what `tiny_skia::Mask::intersect_path` produces.
///
/// That library call rasterises the path into a second page-sized mask
/// and multiplies every pixel of the two, so a `re W n` inside a `q`
/// costs three passes over the page however small the rectangle. The
/// renderer is free to do less work than that, but not to paint a
/// different pixel: the antialiased edge of a rotated clip, a clip that
/// reaches past the page, and one that misses the page entirely are the
/// cases where a shortcut would show, so each is pinned here against the
/// library's answer on a copy of the same mask.
#[test]
fn clip_intersection_matches_the_library_byte_for_byte() {
    use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

    let _guard = APC_PROBE_LOCK.lock().unwrap();

    let (w, h) = (97u32, 61u32);
    let pixmap = Pixmap::new(w, h).expect("pixmap");
    let gs_stack = GraphicsStateStack::new();
    let rect_path = |x, y, rw, rh| {
        let mut pb = PathBuilder::new();
        pb.push_rect(Rect::from_xywh(x, y, rw, rh).unwrap());
        pb.finish().unwrap()
    };
    let mut circle = PathBuilder::new();
    circle.push_circle(40.3, 30.7, 17.9);
    let circle = circle.finish().unwrap();

    // An outer clip with an antialiased, non-axis-aligned edge so that the
    // existing mask holds partial coverage the multiply has to honour.
    let outer = rect_path(3.4, 2.6, 80.2, 50.9);
    let outer_transform = Transform::from_rotate_at(7.0, 48.0, 30.0);

    let cases: Vec<(&str, tiny_skia::Path, FillRule, Transform)> = vec![
        (
            "axis-aligned fractional rect",
            rect_path(10.25, 8.75, 30.5, 20.5),
            FillRule::Winding,
            Transform::identity(),
        ),
        (
            "rotated rect",
            rect_path(20.0, 10.0, 40.0, 25.0),
            FillRule::Winding,
            Transform::from_rotate_at(31.0, 40.0, 22.0),
        ),
        ("circle, even-odd", circle.clone(), FillRule::EvenOdd, Transform::identity()),
        (
            "rect reaching past every page edge",
            rect_path(-20.0, -10.0, 140.0, 90.0),
            FillRule::Winding,
            Transform::identity(),
        ),
        (
            "rect hanging off the right and bottom",
            rect_path(70.5, 40.5, 60.0, 60.0),
            FillRule::Winding,
            Transform::identity(),
        ),
        (
            "rect wholly off the page",
            rect_path(200.0, 200.0, 10.0, 10.0),
            FillRule::Winding,
            Transform::identity(),
        ),
        (
            "scaled and translated ctm",
            rect_path(1.0, 1.0, 5.0, 3.0),
            FillRule::Winding,
            Transform::from_row(6.3, 0.0, 0.0, -6.3, 12.7, 55.2),
        ),
    ];

    for (name, path, rule, transform) in cases {
        // The renderer's answer: an outer clip, a `q` that shares it, then
        // the inner clip written into the shared handle.
        let mut clip_stack = ClipStack::new(None);
        let mut pending = Some((outer.clone(), FillRule::Winding));
        apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, outer_transform, &gs_stack);
        let parent = clip_stack.current().cloned().expect("outer clip");
        clip_stack.save();
        let mut pending = Some((path.clone(), rule));
        apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, transform, &gs_stack);
        let child = clip_stack.mask().expect("inner clip");

        // The library's answer on a copy of the same outer mask.
        let mut expected = (*parent).clone();
        expected.intersect_path(&path, rule, true, transform);

        assert_eq!(child.width(), w);
        assert_eq!(child.height(), h);
        let first_diff = child
            .data()
            .iter()
            .zip(expected.data())
            .position(|(a, b)| a != b);
        assert!(
            first_diff.is_none(),
            "{name}: the renderer's clip differs from the library's at pixel index {:?} \
                 (ours {}, library {})",
            first_diff,
            first_diff.map(|i| child.data()[i]).unwrap_or(0),
            first_diff.map(|i| expected.data()[i]).unwrap_or(0),
        );
    }
}

/// The intersection touches only the clip's own footprint. The
/// rendered mask is identical either way — the test above says so — so
/// the saving is asserted through the pixel counter.
#[test]
fn clip_intersection_works_only_within_the_path_bounds() {
    use crate::rendering::clip_stack::PIXELS_MULTIPLIED;
    use tiny_skia::{FillRule, PathBuilder, Pixmap, Rect, Transform};

    let _guard = APC_PROBE_LOCK.lock().unwrap();

    let pixmap = Pixmap::new(400, 300).expect("pixmap");
    let gs_stack = GraphicsStateStack::new();
    let rect_path = |x, y, w, h| {
        let mut pb = PathBuilder::new();
        pb.push_rect(Rect::from_xywh(x, y, w, h).unwrap());
        pb.finish().unwrap()
    };
    let mut clip_stack = ClipStack::new(None);
    let mut pending = Some((rect_path(0.0, 0.0, 400.0, 300.0), FillRule::Winding));
    apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, Transform::identity(), &gs_stack);
    clip_stack.save();

    // A 20 x 10 field box, as a form widget clips to.
    PIXELS_MULTIPLIED.set(0);
    let mut pending = Some((rect_path(100.5, 50.25, 20.0, 10.0), FillRule::Winding));
    apply_pending_clip(&mut pending, &mut clip_stack, &pixmap, Transform::identity(), &gs_stack);
    let multiplied = PIXELS_MULTIPLIED.get();
    assert!(
        (200..=(20 + 4) * (10 + 4)).contains(&multiplied),
        "a 20 x 10 clip on a 400 x 300 page must multiply about 20 x 10 pixels, \
             not the whole page; got {multiplied}"
    );
}

/// §8.9.5.3: an upscale is smoothed only under /Interpolate; a
/// downscale is averaged either way.
#[test]
fn image_blit_quality_follows_interpolate_on_an_upscale() {
    use tiny_skia::FilterQuality;
    let up = Transform::from_scale(20.0, 20.0);
    let down = Transform::from_scale(0.5, 0.5);
    assert_eq!(image_blit_quality(up, false), FilterQuality::Nearest);
    assert_eq!(image_blit_quality(up, true), FilterQuality::Bicubic);
    assert_eq!(image_blit_quality(down, false), FilterQuality::Bilinear);
}

/// §8.7.4.5.4: unextended, a radial shading covers the blend circles
/// between its end circles — a disk when they shrink, a capsule when
/// they move at one radius, a ring when the start sits inside the end —
/// and a point takes the largest painted circle through it.
#[test]
fn test_radial_blend_covers_the_blend_circles() {
    let s_at = |circles, x, y| RadialBlend::new(circles, false, false).unwrap().s_at(x, y);
    let shrinking = [(50.0, 50.0, 40.0), (50.0, 50.0, 0.0)];
    assert_eq!(s_at(shrinking, 50.0, 50.0), Some(1.0));
    assert!(s_at(shrinking, 80.0, 50.0).is_some());
    assert_eq!(s_at(shrinking, 95.0, 50.0), None);
    let capsule = [(10.0, 50.0, 10.0), (90.0, 50.0, 10.0)];
    assert!(s_at(capsule, 50.0, 55.0).is_some());
    assert!(s_at(capsule, 3.0, 50.0).is_some());
    assert_eq!(s_at(capsule, 50.0, 65.0), None);
    let ring = [(50.0, 50.0, 10.0), (50.0, 50.0, 40.0)];
    assert_eq!(s_at(ring, 50.0, 50.0), None);
    assert!(s_at(ring, 75.0, 50.0).is_some());
    // A start point outside the end circle: through the end circle's
    // centre pass s = 55/85 and s = 2.2; only the first is painted
    // unextended, the second once the end is extended.
    let cone = [(5.0, 50.0, 0.0), (60.0, 50.0, 30.0)];
    let s = s_at(cone, 60.0, 50.0).unwrap();
    assert!((s - 55.0 / 85.0).abs() < 1e-9, "{s}");
    let extended = RadialBlend::new(cone, false, true)
        .unwrap()
        .s_at(60.0, 50.0)
        .unwrap();
    assert!((extended - 2.2).abs() < 1e-9, "{extended}");
    assert!(RadialBlend::new([(0.0, 0.0, 0.0), (9.0, 9.0, 0.0)], false, false).is_none());
}

/// The unextended shading is worked out in shading space, so an
/// anisotropic matrix shades an ellipse.
#[test]
fn test_radial_blend_follows_an_anisotropic_matrix() {
    let mut pixmap = Pixmap::new(100, 100).unwrap();
    let blend = RadialBlend::new([(25.0, 50.0, 0.0), (25.0, 50.0, 20.0)], false, false).unwrap();
    let ramp = [(0.0, (0.0, 0.0, 0.0, 1.0)), (1.0, (0.0, 0.0, 0.0, 1.0))];
    let stretched = Transform::from_row(2.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    paint_radial_blend_circles(
        &mut pixmap,
        &blend,
        stretched,
        &ramp,
        tiny_skia::BlendMode::SourceOver,
        None,
    );
    let alpha = |x: u32, y: u32| pixmap.data()[((y * 100 + x) * 4 + 3) as usize];
    assert_eq!(alpha(85, 50), 255);
    assert_eq!(alpha(50, 75), 0);
}

/// §8.10.1–8.10.2, §11.4.6: each element of a knockout group is
/// painted inside the clip at Do and in the state it inherits — a fill
/// with no colour of its own takes the inherited red, and nothing lands
/// outside the clip.
#[test]
fn test_knockout_group_paints_inside_the_clip_in_the_inherited_state() {
    let mut renderer = PageRenderer::new(RenderOptions::default());
    let doc = fixture_doc();
    let mut pixmap = Pixmap::new(40, 40).unwrap();
    pixmap.fill(tiny_skia::Color::WHITE);
    let mut clip = tiny_skia::Mask::new(40, 40).unwrap();
    clip.data_mut()[..40 * 20].fill(255);
    let mut inherited = GraphicsState::new();
    inherited.fill_color_space = "DeviceRGB".to_string();
    inherited.fill_color_components = smallvec![1.0, 0.0, 0.0];
    inherited.fill_color_rgb = (1.0, 0.0, 0.0);
    let ops = [
        Operator::Rectangle {
            x: 0.0,
            y: 0.0,
            width: 40.0,
            height: 40.0,
        },
        Operator::Fill,
    ];
    renderer
        .execute_knockout_group(
            &mut pixmap,
            Transform::identity(),
            &ops,
            &doc,
            0,
            &Object::Dictionary(HashMap::new()),
            Some(&clip),
            Some(&inherited),
        )
        .unwrap();
    let px = |x: u32, y: u32| {
        let o = ((y * 40 + x) * 4) as usize;
        (pixmap.data()[o], pixmap.data()[o + 1], pixmap.data()[o + 2])
    };
    assert_eq!(px(20, 5), (255, 0, 0), "inside the clip, the inherited red");
    assert_eq!(px(20, 35), (255, 255, 255), "outside the clip, untouched");
}

/// Table 146: a /Matte pre-blend is undone — 0.5 grey at α 0.5 over a
/// white matte is stored as 0.75 and comes back as 0.5 — and a pixel
/// the mask hides entirely, or a mask of another size, is left alone.
#[test]
fn test_unpremultiply_matte_undoes_the_pre_blend() {
    let mut rgba = image::RgbaImage::from_pixel(2, 1, image::Rgba([191, 191, 191, 255]));
    let mask = image::GrayImage::from_raw(2, 1, vec![128, 0]).unwrap();
    unpremultiply_matte(&mut rgba, &mask, (1.0, 1.0, 1.0));
    assert!(rgba.get_pixel(0, 0)[0].abs_diff(128) <= 2, "{:?}", rgba.get_pixel(0, 0));
    assert_eq!(rgba.get_pixel(1, 0)[0], 191);
    let small = image::GrayImage::from_raw(1, 1, vec![128]).unwrap();
    unpremultiply_matte(&mut rgba, &small, (1.0, 1.0, 1.0));
    assert_eq!(rgba.get_pixel(1, 0)[0], 191);
}

/// Table 58: /TR as a function serves every component; /Identity and
/// /Default are the identity; an array gives one function per
/// component, an /Identity entry leaving its component alone.
#[test]
fn test_transfer_tables_read_a_function_names_and_an_array() {
    let doc = fixture_doc();
    let invert = Object::Dictionary(HashMap::from([
        ("FunctionType".to_string(), Object::Integer(2)),
        (
            "Domain".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
        ),
        ("C0".to_string(), Object::Array(vec![Object::Integer(1)])),
        ("C1".to_string(), Object::Array(vec![Object::Integer(0)])),
        ("N".to_string(), Object::Integer(1)),
    ]));
    let t = transfer_tables(&doc, &invert).expect("a function is a table");
    assert_eq!(t.map_bytes([0, 0, 0]), [255, 255, 255]);
    assert!(transfer_tables(&doc, &Object::Name("Identity".into())).is_none());
    assert!(transfer_tables(&doc, &Object::Name("Default".into())).is_none());
    let identity = Object::Name("Identity".into());
    let array = Object::Array(vec![invert, identity.clone(), identity.clone(), identity]);
    let t = transfer_tables(&doc, &array).expect("one inverting component");
    assert_eq!(t.map_bytes([0, 0, 0]), [255, 0, 0]);
}

/// §11.6.7: a pattern cell blends with the page when its graphics states
/// set a blend mode other than Normal or Compatible.
#[test]
fn test_resources_set_a_blend_mode_reads_the_graphics_states() {
    let doc = fixture_doc();
    let resources = |mode: Object| {
        Object::Dictionary(HashMap::from([(
            "ExtGState".to_string(),
            Object::Dictionary(HashMap::from([(
                "G0".to_string(),
                Object::Dictionary(HashMap::from([("BM".to_string(), mode)])),
            )])),
        )]))
    };
    assert!(resources_set_a_blend_mode(&resources(Object::Name("Multiply".into())), &doc));
    assert!(!resources_set_a_blend_mode(&resources(Object::Name("Normal".into())), &doc));
    assert!(!resources_set_a_blend_mode(&resources(Object::Name("Compatible".into())), &doc));
    let array = Object::Array(vec![Object::Name("Screen".into())]);
    assert!(resources_set_a_blend_mode(&resources(array), &doc));
    assert!(!resources_set_a_blend_mode(&Object::Dictionary(HashMap::new()), &doc));
}

/// Table 95: a /BBox of zero area clips the whole form away.
#[test]
fn form_bbox_clip_of_zero_area_hides_everything() {
    let pixmap = Pixmap::new(20, 20).unwrap();
    let bbox = |b: [i64; 4]| {
        HashMap::from([(
            "BBox".to_string(),
            Object::Array(b.iter().map(|&v| Object::Integer(v)).collect()),
        )])
    };
    let mask = form_bbox_clip_padded(&bbox([0, 0, 0, 10]), &pixmap, Transform::identity(), 0.0)
        .expect("a clip, not no clip");
    assert!(mask.0.data().iter().all(|&a| a == 0));
    let mask =
        form_bbox_clip_padded(&bbox([0, 0, 10, 10]), &pixmap, Transform::identity(), 0.0).unwrap();
    assert!(mask.0.data().iter().any(|&a| a > 0));
}

/// §7.3.10: an indirect /Matrix and /BBox, and indirect elements of
/// them, are read as direct arrays.
#[test]
fn with_direct_geometry_resolves_indirect_entries() {
    let pdf = {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
            "[2 0 0 2 100 50]",
            "7",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        pdf
    };
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let r = |n| Object::Reference(crate::object::ObjectRef::new(n, 0));
    let dict = HashMap::from([
        ("Matrix".to_string(), r(4)),
        (
            "BBox".to_string(),
            Object::Array(vec![Object::Integer(0), Object::Integer(0), r(5), r(5)]),
        ),
    ]);
    let out = with_direct_geometry(&dict, &doc);
    assert_eq!(out.get("Matrix").and_then(Object::as_array).map(Vec::len), Some(6));
    assert_eq!(
        out.get("BBox")
            .and_then(Object::as_array)
            .and_then(|a| a[2].as_integer()),
        Some(7)
    );
}

/// `type3_font_matrix` returns the explicit `/FontMatrix` when well-formed,
/// and falls back to the Type 1 default for missing / malformed entries.
#[test]
fn type3_font_matrix_parse() {
    // Explicit, well-formed matrix is honoured.
    let mut d: HashMap<String, Object> = HashMap::new();
    d.insert(
        "FontMatrix".into(),
        Object::Array(vec![
            Object::Real(0.01),
            Object::Integer(0),
            Object::Integer(0),
            Object::Real(0.02),
            Object::Integer(5),
            Object::Integer(6),
        ]),
    );
    let m = type3_font_matrix(&d);
    assert!((m.sx - 0.01).abs() < 1e-9 && (m.sy - 0.02).abs() < 1e-9);
    assert!((m.tx - 5.0).abs() < 1e-6 && (m.ty - 6.0).abs() < 1e-6);

    // Missing entry → 1/1000 default.
    let empty: HashMap<String, Object> = HashMap::new();
    let def = type3_font_matrix(&empty);
    assert!((def.sx - 0.001).abs() < 1e-9 && (def.sy - 0.001).abs() < 1e-9);

    // Wrong arity → default.
    let mut bad: HashMap<String, Object> = HashMap::new();
    bad.insert("FontMatrix".into(), Object::Array(vec![Object::Real(0.5)]));
    let badm = type3_font_matrix(&bad);
    assert!((badm.sx - 0.001).abs() < 1e-9);
}

/// Build a minimal single-page PDF with a Type 3 font whose only glyph
/// (`/rect`, code 65) is a `d1` stencil that fills a 700×700 glyph-space
/// rectangle. The page shows it once, at font size 100, after setting the
/// fill colour to red.
fn build_type3_rect_pdf() -> Vec<u8> {
    let mut pdf = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n\
              << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
                 /Contents 4 0 R\n\
                 /Resources << /Font << /T3 5 0 R >> >>\n\
              >>\nendobj\n\n",
    );

    // Page content: red fill, then show code 65 at size 100 near (10,10).
    let content = b"BT /T3 100 Tf 1 0 0 rg 10 10 Td (A) Tj ET";
    offsets.push(pdf.len());
    let hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
    pdf.extend_from_slice(hdr.as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

    // Type 3 font dictionary.
    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"5 0 obj\n\
              << /Type /Font /Subtype /Type3 /FontBBox [0 0 750 750]\n\
                 /FontMatrix [0.001 0 0 0.001 0 0]\n\
                 /FirstChar 65 /LastChar 65 /Widths [700]\n\
                 /Encoding 6 0 R /CharProcs 7 0 R >>\nendobj\n\n",
    );

    // Encoding: code 65 → glyph name /rect.
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"6 0 obj\n<< /Type /Encoding /Differences [65 /rect] >>\nendobj\n\n");

    // CharProcs: /rect → glyph stream 8.
    offsets.push(pdf.len());
    pdf.extend_from_slice(b"7 0 obj\n<< /rect 8 0 R >>\nendobj\n\n");

    // Glyph description: d1 stencil filling a 700×700 glyph-space rect.
    let glyph = b"700 0 0 0 700 700 d1 0 0 700 700 re f";
    offsets.push(pdf.len());
    let ghdr = format!("8 0 obj\n<< /Length {} >>\nstream\n", glyph.len());
    pdf.extend_from_slice(ghdr.as_bytes());
    pdf.extend_from_slice(glyph);
    pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

    let xref_offset = pdf.len();
    let n_obj = offsets.len() + 1;
    let mut xref = format!("xref\n0 {}\n", n_obj);
    xref.push_str("0000000000 65535 f \n");
    for off in &offsets {
        xref.push_str(&format!("{:010} 00000 n \n", off));
    }
    pdf.extend_from_slice(xref.as_bytes());
    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        n_obj, xref_offset
    );
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}

/// The Type 3 `d1` glyph paints a filled rectangle that takes the current
/// (red) fill colour, producing non-blank red pixels in the glyph cell.
#[test]
fn type3_d1_glyph_renders_filled_rect() {
    use crate::document::PdfDocument;

    let pdf = build_type3_rect_pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("parse Type3 PDF");

    let opts = RenderOptions {
        format: ImageFormat::RawRgba8,
        ..RenderOptions::with_dpi(150)
    };
    let mut renderer = PageRenderer::new(opts);
    let img = renderer.render_page(&doc, 0).expect("render page");

    assert_eq!(img.format, ImageFormat::RawRgba8);
    assert_eq!(img.data.len(), (img.width * img.height * 4) as usize);

    // Count red pixels: R high, G/B low. A blank page (glyph not painted)
    // yields zero; the d1 stencil taking the current fill colour yields a
    // solid red rectangle.
    let mut red = 0usize;
    for px in img.data.as_chunks::<4>().0 {
        if px[0] > 200 && px[1] < 80 && px[2] < 80 {
            red += 1;
        }
    }
    assert!(
        red > 200,
        "expected a red Type3 d1 glyph rectangle, found {red} red pixels \
             in a {}x{} image",
        img.width,
        img.height
    );
}

/// Build a minimal single-page PDF whose only content is a `Do` of an
/// image XObject declaring `/Height 0`. The image decodes to an empty
/// buffer, so the blit dimensions computed by `render_image` are
/// degenerate.
fn build_zero_height_image_pdf() -> Vec<u8> {
    let mut pdf = Vec::new();
    let mut offsets: Vec<usize> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"3 0 obj\n\
              << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100]\n\
                 /Contents 4 0 R\n\
                 /Resources << /XObject << /Im0 5 0 R >> >>\n\
              >>\nendobj\n\n",
    );

    let content = b"q 100 0 0 100 0 0 cm /Im0 Do Q";
    offsets.push(pdf.len());
    let hdr = format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len());
    pdf.extend_from_slice(hdr.as_bytes());
    pdf.extend_from_slice(content);
    pdf.extend_from_slice(b"\nendstream\nendobj\n\n");

    offsets.push(pdf.len());
    pdf.extend_from_slice(
        b"5 0 obj\n\
              << /Type /XObject /Subtype /Image /Width 4 /Height 0\n\
                 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 0 >>\n\
              stream\n\nendstream\nendobj\n\n",
    );

    let xref_offset = pdf.len();
    let n_obj = offsets.len() + 1;
    let mut xref = format!("xref\n0 {}\n", n_obj);
    xref.push_str("0000000000 65535 f \n");
    for off in &offsets {
        xref.push_str(&format!("{:010} 00000 n \n", off));
    }
    pdf.extend_from_slice(xref.as_bytes());
    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        n_obj, xref_offset
    );
    pdf.extend_from_slice(trailer.as_bytes());
    pdf
}

/// `IntSize::from_wh` rejects a zero dimension, so a degenerate image must
/// take the same quiet-skip path as any other pixmap that cannot be built.
#[test]
fn zero_dimension_image_blit_is_skipped() {
    use crate::document::PdfDocument;

    let pdf = build_zero_height_image_pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("parse degenerate-image PDF");

    let opts = RenderOptions {
        format: ImageFormat::RawRgba8,
        ..RenderOptions::with_dpi(72)
    };
    let mut renderer = PageRenderer::new(opts);
    let img = renderer.render_page(&doc, 0).expect("render page");

    assert_eq!(img.data.len(), (img.width * img.height * 4) as usize);
}

// ========================================================================
// A validity failure and a budget are different questions
// ========================================================================

/// A `/TR` sampled function with `size` samples, all mid-grey.
fn transfer_function(size: usize) -> Object {
    use std::collections::HashMap;
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("FunctionType".to_string(), Object::Integer(0));
    dict.insert(
        "Domain".to_string(),
        Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
    );
    dict.insert("Range".to_string(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
    dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(size as i64)]));
    dict.insert("BitsPerSample".to_string(), Object::Integer(8));
    Object::Stream {
        dict: dict.clone(),
        data: bytes::Bytes::from(vec![128u8; size]),
    }
}

/// The `/TR` function `transfer_function(size)` parsed against a document
/// that holds nothing else.
fn parse_tr(size: usize) -> SMaskTransfer {
    let doc = pdf_doc_with_extra_object(None);
    parse_transfer_function(&doc, &transfer_function(size)).expect("a transfer function")
}

/// The validity half, and the specification states it: ISO 32000-1:2008
/// Table 39 requires `/Size` to be "an array of m **positive** integers",
/// so a zero-sample table is malformed and the transfer is the identity.
#[test]
fn test_zero_sample_transfer_function_is_the_identity() {
    assert!(matches!(parse_tr(0), SMaskTransfer::Identity));
}

/// A legal large `/Size` is accepted; no cap set here rejects it.
#[test]
fn test_legal_large_transfer_function_is_accepted() {
    let parsed = parse_tr(131_072);
    assert!(matches!(parsed, SMaskTransfer::Sampled { .. }), "{parsed:?}");
    assert!((parsed.eval(0.3) - 128.0 / 255.0).abs() < 1e-3);
}

/// The allocation is bounded by the data that exists: a `/Size` larger
/// than the stream does not evaluate, and the transfer is the identity.
#[test]
fn test_transfer_function_larger_than_its_stream_is_the_identity() {
    let doc = pdf_doc_with_extra_object(None);
    let Object::Stream { mut dict, data } = transfer_function(16) else {
        unreachable!()
    };
    dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(1_000_000)]));
    let obj = Object::Stream { dict, data };
    assert!(matches!(parse_transfer_function(&doc, &obj), Some(SMaskTransfer::Identity)));
}

/// An ordinary size evaluates to its samples.
#[test]
fn test_ordinary_transfer_function_evaluates_its_samples() {
    let parsed = parse_tr(256);
    assert!((parsed.eval(0.0) - 128.0 / 255.0).abs() < 1e-3);
    assert!((parsed.eval(1.0) - 128.0 / 255.0).abs() < 1e-3);
}

/// §7.10: `/Encode` and a `/BitsPerSample` other than 8 are honoured.
/// Two 16-bit samples, 0 and 65535, read in reverse through /Encode.
#[test]
fn test_transfer_function_honours_encode_and_16_bit_samples() {
    use std::collections::HashMap;
    let doc = pdf_doc_with_extra_object(None);
    let mut dict: HashMap<String, Object> = HashMap::new();
    dict.insert("FunctionType".to_string(), Object::Integer(0));
    dict.insert(
        "Domain".to_string(),
        Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
    );
    dict.insert("Range".to_string(), Object::Array(vec![Object::Integer(0), Object::Integer(1)]));
    dict.insert("Size".to_string(), Object::Array(vec![Object::Integer(2)]));
    dict.insert("BitsPerSample".to_string(), Object::Integer(16));
    dict.insert(
        "Encode".to_string(),
        Object::Array(vec![Object::Integer(1), Object::Integer(0)]),
    );
    let obj = Object::Stream {
        dict,
        data: bytes::Bytes::from(vec![0u8, 0, 0xFF, 0xFF]),
    };
    let tr = parse_transfer_function(&doc, &obj).unwrap();
    assert!((tr.eval(0.0) - 1.0).abs() < 1e-3, "{tr:?}");
    assert!(tr.eval(1.0).abs() < 1e-3, "{tr:?}");
}

/// A soft mask folded into an image's alpha is the per-pixel mean of the
/// mask samples each image pixel covers, scaled into the alpha it had —
/// written out here as the plainest loop that says so, and the function
/// must match it byte for byte on a mask at the image's own grid, on a
/// coarser mask, and on a finer one.
///
/// The mask on the image's own grid is the case that costs: a 3498 x 2298
/// figure with a same-sized `/SMask` is 8 M pixels, and three of them on
/// one arXiv page took the fold from 0.76 s to 1.3 s when each pixel began
/// paying two 64-bit divisions for a span that is always one sample wide.
/// Whatever the fold does to earn that back, this is what it must equal.
#[test]
fn folding_a_mask_into_alpha_is_the_mean_of_the_samples_each_pixel_covers() {
    fn reference(rgba: &image::RgbaImage, mask: &image::GrayImage) -> image::RgbaImage {
        let (iw, ih) = (rgba.width(), rgba.height());
        let (mw, mh) = (mask.width(), mask.height());
        let mut out = rgba.clone();
        for y in 0..ih {
            let my0 = (y as u64 * mh as u64 / ih as u64) as u32;
            let my1 = (((y + 1) as u64 * mh as u64 / ih as u64) as u32).max(my0 + 1);
            for x in 0..iw {
                let mx0 = (x as u64 * mw as u64 / iw as u64) as u32;
                let mx1 = (((x + 1) as u64 * mw as u64 / iw as u64) as u32).max(mx0 + 1);
                let (mut acc, mut n) = (0u32, 0u32);
                for my in my0.min(mh - 1)..my1.min(mh) {
                    for mx in mx0.min(mw - 1)..mx1.min(mw) {
                        acc += u32::from(mask.get_pixel(mx, my)[0]);
                        n += 1;
                    }
                }
                let p = out.get_pixel_mut(x, y);
                p[3] = ((p[3] as u32 * (acc / n)) / 255) as u8;
            }
        }
        out
    }
    // Deterministic pseudo-random samples: an LCG so the fixture needs no
    // dependency and every run sees the same bytes.
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) as u8
    };
    let (iw, ih) = (37u32, 23u32);
    let rgba =
        image::RgbaImage::from_fn(iw, ih, |_, _| image::Rgba([next(), next(), next(), next()]));
    for (mw, mh, name) in [
        (37u32, 23u32, "mask on the image's own grid"),
        (7, 5, "coarser mask"),
        (37, 5, "same width, coarser height"),
    ] {
        let mask = image::GrayImage::from_fn(mw, mh, |_, _| image::Luma([next()]));
        let expected = reference(&rgba, &mask);
        let mut got = rgba.clone();
        // No device target: the image is never upsampled here, so the fold
        // runs on the image's grid and the reference applies as written.
        assert!(fold_mask_into_alpha(&mut got, &mask, None), "{name}: the mask applies");
        assert_eq!(got.dimensions(), expected.dimensions(), "{name}");
        assert!(
            got.as_raw() == expected.as_raw(),
            "{name}: the fold must equal the per-pixel mean of the covered samples"
        );
    }
}

/// The Lab conversion a Lab fill is painted with and the one a Lab image
/// sample is decoded with give one colour for the same L*a*b*, white point
/// and black point (§8.6.5.4): within a step of 8-bit rounding.
#[test]
fn test_lab_fills_and_lab_images_convert_alike() {
    let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
    for (white, black) in [
        ([0.9505, 1.0, 1.089], [0.0, 0.0, 0.0]),
        ([0.9642, 1.0, 0.8249], [0.0, 0.0, 0.0]),
        ([0.9642, 1.0, 0.8249], [0.02, 0.02, 0.015]),
    ] {
        let dict = Object::Dictionary(std::collections::HashMap::from([
            ("WhitePoint".to_string(), reals(&white)),
            ("BlackPoint".to_string(), reals(&black)),
        ]));
        for lab in [
            [0.0f32, 0.0, 0.0],
            [50.0, 0.0, 0.0],
            [62.0, 20.0, -35.0],
            [90.0, -60.0, 70.0],
        ] {
            let (r, g, b) = project_lab_to_rgb(&dict, &lab).unwrap();
            let image = crate::extractors::images::lab_star_to_rgb(
                f64::from(lab[0]),
                f64::from(lab[1]),
                f64::from(lab[2]),
                white,
                black.map(|v| v as f32),
            );
            for (fill, img) in [r, g, b].iter().zip(image) {
                let fill = (fill * 255.0).round();
                assert!(
                    (fill - f32::from(img)).abs() <= 1.0,
                    "{lab:?} white {white:?}: fill {fill}, image {img}"
                );
            }
        }
    }
}

/// A transparency group's `/Group` naming a two-ink DeviceN over
/// DeviceRGB whose tint transform is `function`.
fn devicen_group_form(function: Object) -> std::collections::HashMap<String, Object> {
    let cs = Object::Array(vec![
        Object::Name("DeviceN".into()),
        Object::Array(vec![Object::Name("A".into()), Object::Name("B".into())]),
        Object::Name("DeviceRGB".into()),
        function,
    ]);
    let group = std::collections::HashMap::from([("CS".to_string(), cs)]);
    std::collections::HashMap::from([("Group".to_string(), Object::Dictionary(group))])
}

fn two_input_sampled(bits: i64, data: &[u8]) -> Object {
    let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
    Object::Stream {
        dict: std::collections::HashMap::from([
            ("FunctionType".to_string(), Object::Integer(0)),
            ("Domain".to_string(), reals(&[0.0, 1.0, 0.0, 1.0])),
            ("Range".to_string(), reals(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
            ("Size".to_string(), Object::Array(vec![Object::Integer(2), Object::Integer(2)])),
            ("BitsPerSample".to_string(), Object::Integer(bits)),
        ]),
        data: data.to_vec().into(),
    }
}

/// A soft mask's DeviceN backdrop runs its tint transform through the
/// function evaluator every other colour uses: the backdrop is the
/// colour the shared evaluator gives for the same tints.
#[test]
fn test_a_devicen_backdrop_agrees_with_the_shared_function_evaluator() {
    let doc = crate::rendering::resolution::test_support::fixture_doc();
    let function = two_input_sampled(8, &[0, 0, 0, 255, 0, 0, 0, 255, 0, 40, 80, 255]);
    let form = devicen_group_form(function.clone());
    for bc in [[0.0f32, 0.0], [0.25, 0.5], [1.0, 0.3], [0.6, 1.0]] {
        let want = crate::functions::pdf_function::eval_pdf_function(
            &function,
            &doc,
            &bc,
            &crate::functions::pdf_function::PreparedFunction::Nothing,
        )
        .expect("the shared evaluator evaluates it");
        let want = (
            (want[0] * 255.0).round() as u8,
            (want[1] * 255.0).round() as u8,
            (want[2] * 255.0).round() as u8,
        );
        assert_eq!(evaluate_devicen_bc_to_rgb(&form, &bc, &doc), Some(want), "at {bc:?}");
    }
}

/// Table 39 allows a sampled function samples of 16 bits as much as of
/// 8; a DeviceN backdrop whose tint transform has them is evaluated, not
/// dropped to black.
#[test]
fn test_a_devicen_backdrop_with_sixteen_bit_samples_is_evaluated() {
    let doc = crate::rendering::resolution::test_support::fixture_doc();
    // Corner (1,1) is white; the others black.
    let mut data = vec![0u8; 24];
    data[18..24].fill(0xFF);
    let form = devicen_group_form(two_input_sampled(16, &data));
    assert_eq!(evaluate_devicen_bc_to_rgb(&form, &[1.0, 1.0], &doc), Some((255, 255, 255)));
    assert_eq!(evaluate_devicen_bc_to_rgb(&form, &[0.5, 0.5], &doc), Some((64, 64, 64)));
}

/// Every four spot inks a page keeps beside its colours count as one more
/// raster against the pixel budget. An opaque page keeps none, unless its plates
/// are made.
#[test]
fn test_the_spot_inks_of_a_transparent_page_share_its_pixel_budget() {
    let planned = |inks: usize, alpha: f32, makes_plates: bool| {
        let tint = "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>";
        let spaces: String = (0..inks)
            .map(|i| format!("/S{i} [/Separation /Ink{i} /DeviceCMYK {tint}] "))
            .collect();
        let page = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R \
             /Resources << /ExtGState << /G << /ca {alpha} >> >> /ColorSpace << {spaces} >> >> >>"
        );
        let doc = doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            &page,
            "<< /Length 3 >>\nstream\nq Q\nendstream",
        ]);
        let mut options = RenderOptions::with_dpi(72).as_raw();
        options.max_output_pixels = 3_000;
        let mut renderer = PageRenderer::new(options);
        renderer.force_cmyk_sidecar = makes_plates;
        renderer.output_size(&doc, 0).unwrap().width
    };
    // 3,000 pixels are 54 x 54; a half of them 38 x 38, a third 31 x 31.
    assert_eq!([0, 3, 4, 7, 8].map(|inks| planned(inks, 0.5, true)), [54, 54, 38, 38, 31]);
    assert_eq!((planned(8, 1.0, true), planned(8, 1.0, false)), (31, 54));
}

/// The budgets for pattern cells and tiles are for one page: what the last one
/// left does not matter.
#[test]
fn test_each_page_has_the_whole_budget_for_patterns() {
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Contents 4 0 R \
         /Resources << /Pattern << /P 5 0 R >> >> >>",
        "<< /Length 38 >>\nstream\n/Pattern cs /P scn 0 0 20 20 re f     \nendstream",
        "<< /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 5 5] /XStep 5 /YStep 5 \
         /Resources << >> /Length 21 >>\nstream\n1 0 0 rg 0 0 5 5 re f\nendstream",
    ]);
    let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72).as_raw());
    let fresh = renderer.render_page(&doc, 0).unwrap().data;
    assert_eq!(fresh[..4], [255, 0, 0, 255]);
    renderer.tiled_pixels_left = 0;
    assert!(renderer.render_page(&doc, 0).unwrap().data == fresh);
    renderer.pattern_cell_pixels_left = 0;
    assert!(renderer.render_page(&doc, 0).unwrap().data == fresh);
}

/// A mask over the limit of any image is taken when most of its samples are
/// there, up to a limit of its own; a few bytes do not back one.
#[test]
fn test_a_large_mask_needs_half_of_its_samples() {
    assert!(check_mask_size(20_000, 20_000, 50_000_000).is_ok());
    assert!(check_mask_size(20_000, 20_000, 49_999_999).is_ok());
    assert!(check_mask_size(20_000, 20_000, 24_999_999).is_err());
    assert!(check_mask_size(16_384, 16_384, 4).is_ok());
    assert!(check_mask_size(65_536, 32_768, 256 << 20).is_err());
    assert!(check_mask_size(u32::MAX, u32::MAX, usize::MAX).is_err());
}

/// A long, narrow image under a wide mask is not enlarged to a grid of
/// gigabytes: the mask is averaged onto the image's own.
#[test]
fn test_an_image_is_not_enlarged_past_the_limit_for_its_mask() {
    let mut base = image::RgbaImage::from_pixel(1, 40_000, image::Rgba([9, 9, 9, 255]));
    let mask = image::GrayImage::from_fn(40_000, 1, |x, _| image::Luma([(x % 2) as u8 * 200]));
    assert!(fold_mask_into_alpha(&mut base, &mask, Some((40_000, 40_000))));
    assert_eq!(base.dimensions(), (1, 40_000));
    assert!(base.pixels().all(|pixel| pixel.0 == [9, 9, 9, 100]));
}

mod gradient_stops {
    use super::super::{needed_stops, shading_ramp};

    const RED: (f32, f32, f32, f32) = (1.0, 0.0, 0.0, 1.0);
    const BLUE: (f32, f32, f32, f32) = (0.0, 0.0, 1.0, 1.0);

    /// `count` stops from red to blue over `from..=to`.
    fn straight(from: f32, to: f32, count: u16) -> Vec<(f32, (f32, f32, f32, f32))> {
        (0..=count)
            .map(|k| {
                let t = f32::from(k) / f32::from(count);
                (from + (to - from) * t, (1.0 - t, 0.0, t, 1.0))
            })
            .collect()
    }

    #[test]
    fn test_a_straight_ramp_needs_its_ends() {
        assert_eq!(needed_stops(straight(0.0, 1.0, 64)), [(0.0, RED), (1.0, BLUE)]);
    }

    #[test]
    fn test_a_hard_edge_keeps_both_its_stops() {
        let mut ramp = straight(0.0, 0.5, 32);
        ramp.extend(straight(0.5, 1.0, 32));
        let needed = [(0.0, RED), (0.5, BLUE), (0.5, RED), (1.0, BLUE)];
        assert_eq!(needed_stops(ramp), needed);
    }

    #[test]
    fn test_short_ramps_stay_as_they_are() {
        for ramp in [vec![], vec![(0.5, RED)], vec![(0.0, RED), (1.0, BLUE)]] {
            assert_eq!(needed_stops(ramp.clone()), ramp);
        }
    }

    /// Table 80: a component out of range is adjusted to the nearest valid
    /// value. The ramp is full red up to the middle and falls from there.
    #[test]
    fn test_a_ramp_that_starts_past_full_colour_is_cut_at_full_colour() {
        let ramp = (0..=4u8).map(|k| {
            let t = f32::from(k) / 4.0;
            (t, (2.0 - 2.0 * t, -1.0, 0.0, 1.0))
        });
        let ramp = shading_ramp(Some(ramp.collect())).expect("a ramp");
        assert_eq!(needed_stops(ramp), [(0.0, RED), (0.5, RED), (1.0, (0.0, 0.0, 0.0, 1.0))]);
    }

    /// A function may give what is no number, as a root of a negative one.
    #[test]
    fn test_a_colour_that_is_no_number_ends_the_line() {
        let nan = f32::NAN;
        for bad in 0..=4usize {
            let mut ramp = straight(0.0, 1.0, 4);
            ramp[bad].1 = (nan, f32::INFINITY, f32::NEG_INFINITY, nan);
            assert!(needed_stops(ramp.clone()).len() <= ramp.len() + 1);
            let ramp = shading_ramp(Some(ramp)).expect("a ramp");
            assert_eq!(ramp[bad].1, (0.0, 1.0, 0.0, 0.0));
            assert!(needed_stops(ramp).contains(&(bad as f32 / 4.0, (0.0, 1.0, 0.0, 0.0))));
        }
    }

    /// Every stop left out lies within an eighth of a colour step of the line
    /// between the stops kept around it.
    #[test]
    fn test_a_curve_is_followed() {
        let ramp: Vec<_> = (0..=1024u16)
            .map(|k| {
                let t = f32::from(k) / 1024.0;
                (t, (t * t, (t * 9.0).sin().abs(), 0.25, 1.0))
            })
            .collect();
        let needed = needed_stops(ramp.clone());
        assert!(needed.len() < 200, "{} stops", needed.len());
        for (t, colour) in ramp {
            let after = needed.iter().position(|stop| stop.0 >= t).expect("a stop");
            let (b, a) = (needed[after], needed[after.saturating_sub(1)]);
            let share = if b.0 > a.0 {
                (t - a.0) / (b.0 - a.0)
            } else {
                1.0
            };
            let between = |x: f32, y: f32| x + (y - x) * share;
            let [red, green] = [between(a.1 .0, b.1 .0), between(a.1 .1, b.1 .1)];
            for (drawn, wanted) in [(red, colour.0), (green, colour.1)] {
                assert!((drawn - wanted).abs() <= 1.0 / 2000.0, "{drawn} for {wanted} at {t}");
            }
        }
    }
}

/// A page may paint one shading at every operator, by `sh` or through a pattern, and its
/// dictionary and function may hold any number of values that are not read: neither is
/// copied, nor the function's samples decoded, for each paint.
#[test]
fn test_a_shading_painted_often_is_read_once() {
    const PAINTS: usize = 2_000;
    let page = |unread: usize, paints: usize| {
        let pad = "0 ".repeat(unread);
        let samples = "40".repeat(unread.max(1)) + "C0>";
        let size = unread.max(1) + 1;
        let function = format!(
            "<< /FunctionType 3 /Domain [0 1] /Bounds [] /Encode [0 1] /Functions [8 0 R] \
             /Pad [{pad}] >>"
        );
        let shading =
            format!("/ColorSpace /DeviceGray /Coords 7 0 R /Extend [true true] /Pad [{pad}]");
        let content =
            "/S1 sh /S2 sh /Pattern cs /P1 scn 0 0 9 9 re f /P2 scn 0 0 9 9 re f ".repeat(paints);
        doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R /Resources << \
             /Shading << /S1 5 0 R /S2 6 0 R >> /Pattern << /P1 9 0 R /P2 11 0 R >> >> >>",
            &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            &format!("<< /ShadingType 2 {shading} /Function {function} >>"),
            &format!("<< /ShadingType 3 {shading} /Function 8 0 R >>"),
            "[0 0 9 9 0 9]",
            &format!(
                "<< /FunctionType 0 /Domain [0 1] /Range [0 1] /Size [{size}] /BitsPerSample 8 \
                 /Filter /ASCIIHexDecode /Length {} >>\nstream\n{samples}\nendstream",
                samples.len()
            ),
            &format!(
                "<< /PatternType 2 /Shading 5 0 R /Matrix 10 0 R /ExtGState << /TR 8 0 R >> \
                 /Pad [{pad}] >>"
            ),
            "[1 0 0 1 0 0]",
            &format!(
                "<< /PatternType 2 /Shading << /ShadingType 2 {shading} /Function {function} >> >>"
            ),
        ])
    };
    let painted = |document: &PdfDocument| {
        let options = crate::rendering::RenderOptions {
            dpi: 72,
            format: crate::rendering::ImageFormat::RawRgba8,
            ..Default::default()
        };
        crate::rendering::render_page(document, 0, &options)
            .unwrap()
            .data
    };
    assert_eq!(painted(&page(100_000, 1)), painted(&page(100_000, 2)));
    let time = |document: PdfDocument| {
        let started = crate::test_clock::thread_cpu();
        painted(&document);
        crate::test_clock::thread_cpu().saturating_sub(started)
    };
    let plain = time(page(0, PAINTS));
    let before = crate::decoders::bytes_decoded();
    let padded = time(page(100_000, PAINTS));
    // The samples are decoded for each thing that holds the function, and not for each paint.
    let decoded = crate::decoders::bytes_decoded() - before;
    assert!(decoded < 20 * 100_000 + 200 * PAINTS as u64, "{decoded} bytes");
    assert!(padded < plain * 4 + std::time::Duration::from_secs(2), "{padded:?}, {plain:?}");
}

/// What the function of the shading `named` gives for 0.5.
fn half_of_the_shading(renderer: &PageRenderer, doc: &PdfDocument, named: &Object) -> Option<f32> {
    let shading = doc.resolve_shared(named).unwrap();
    let function = renderer.shading_function((named, None), shading.as_dict().unwrap(), doc)?;
    Some(function.eval(&[0.5], doc)?[0])
}

/// Shadings that name one function keep it once. One there is no room for has no value, and
/// takes none from a small exponential function that is read after it, nor from the tint
/// transforms of the page.
#[test]
fn test_a_large_shading_function_leaves_the_other_gradients_of_a_page() {
    let samples = "80".repeat(50_000);
    let sampled = format!(
        "<< /FunctionType 0 /Domain [0 1] /Range [0 1] /Size [2] /BitsPerSample 8 \
         /Filter /ASCIIHexDecode /Length {} >>\nstream\n{samples}>\nendstream",
        samples.len() + 1
    );
    let shading = |function: u32| format!("<< /ShadingType 2 /Function {function} 0 R >>");
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        &sampled,
        &sampled,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0.5] /N 1 >>",
        &shading(3),
        &shading(3),
        &shading(4),
        &shading(5),
        "<< /ShadingType 2 /Function 11 0 R >>",
    ]);
    let mut renderer = PageRenderer::new(RenderOptions::default());
    // One of the two sampled functions, which is held with its data, fits.
    renderer.shading_room = Room::of(200_000);
    let values: Vec<_> = (6..=10)
        .map(|id| half_of_the_shading(&renderer, &doc, &Object::Reference(ObjectRef::new(id, 0))))
        .collect();
    assert_eq!(
        values,
        [
            Some(128.0 / 255.0),
            Some(128.0 / 255.0),
            None,
            Some(0.25),
            None
        ]
    );
    assert!(renderer.tint_program_cache.room().take(1_000_000));
}

/// A function that no object holds is read for each paint, as far as the shadings of a page
/// may cost.
#[test]
fn test_a_function_written_in_place_is_read_within_the_budget_of_the_page() {
    let function = "<< /FunctionType 2 /Domain [0 1] /C0 [0] /C1 [0.5] /N 1 >>";
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        &format!("<< /ShadingType 2 /Function {function} >>"),
    ]);
    let in_place = (*doc
        .resolve_shared(&Object::Reference(ObjectRef::new(3, 0)))
        .unwrap())
    .clone();
    let renderer = PageRenderer::new(RenderOptions::default());
    assert_eq!(half_of_the_shading(&renderer, &doc, &in_place), Some(0.25));
    renderer.in_place_budget.take(u64::MAX);
    assert_eq!(half_of_the_shading(&renderer, &doc, &in_place), None);
}

/// One renderer used for two documents reads the functions of each, also where they have the
/// same object numbers.
#[test]
fn test_a_renderer_used_for_two_documents_reads_the_shading_functions_of_each() {
    let document = |grey: f32| {
        doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2 2] /Contents 4 0 R /Resources << \
             /Shading << /S1 5 0 R >> >> >>",
            "<< /Length 6 >>\nstream\n/S1 sh\nendstream",
            "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 2 0] /Extend [true true] \
             /Function 6 0 R >>",
            &format!("<< /FunctionType 2 /Domain [0 1] /C0 [{grey}] /C1 [{grey}] /N 1 >>"),
        ])
    };
    let options = RenderOptions {
        dpi: 72,
        format: crate::rendering::ImageFormat::RawRgba8,
        ..Default::default()
    };
    let mut renderer = PageRenderer::new(options);
    let mut pixels = |grey: f32| renderer.render_page(&document(grey), 0).unwrap().data;
    assert_eq!(pixels(0.2), [51, 51, 51, 255].repeat(4));
    assert_eq!(pixels(0.6), [153, 153, 153, 255].repeat(4));
}

/// The same for graphics states, which are kept by the object that holds them.
#[test]
fn test_a_renderer_used_for_two_documents_reads_the_graphics_states_of_each() {
    let document = |alpha: f32| {
        doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2 2] /Contents 4 0 R /Resources << \
             /ExtGState << /G 5 0 R >> >> >>",
            "<< /Length 21 >>\nstream\n/G gs 0 g 0 0 2 2 re f\nendstream",
            &format!("<< /ca {alpha} >>"),
        ])
    };
    let options = RenderOptions {
        dpi: 72,
        format: crate::rendering::ImageFormat::RawRgba8,
        ..Default::default()
    };
    let mut renderer = PageRenderer::new(options);
    let mut pixels = |alpha: f32| renderer.render_page(&document(alpha), 0).unwrap().data;
    assert_eq!(pixels(1.0), [0, 0, 0, 255].repeat(4));
    assert_eq!(pixels(0.2), [204, 204, 204, 255].repeat(4));
}

/// One graphics state used under two transformations: its soft mask is placed by the one at
/// each `gs`, whatever was read before.
#[test]
fn test_a_graphics_state_kept_for_a_page_is_placed_where_it_is_used() {
    let states = |first: &str, second: &str| {
        let content = format!(
            "q /{first} gs 0 g 0 0 4 2 re f Q q 1 0 0 1 2 0 cm /{second} gs 1 0 0 rg \
             -2 0 4 2 re f Q"
        );
        let mask = "1 g 0 0 1 2 re f";
        let state = "<< /SMask << /Type /Mask /S /Luminosity /G 6 0 R >> >>";
        doc_from_objects(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 4 2] /Contents 4 0 R /Resources << \
             /ExtGState << /A 5 0 R /B 7 0 R >> >> >>",
            &format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            state,
            &format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 1 2] /Group << /S /Transparency \
                 /CS /DeviceGray >> /Length {} >>\nstream\n{mask}\nendstream",
                mask.len()
            ),
            state,
        ])
    };
    let pixels = |doc: PdfDocument| {
        let options = RenderOptions {
            dpi: 72,
            format: crate::rendering::ImageFormat::RawRgba8,
            ..Default::default()
        };
        crate::rendering::render_page(&doc, 0, &options)
            .unwrap()
            .data
    };
    let [white, black, red] = [[255, 255, 255, 255], [0, 0, 0, 255], [255, 0, 0, 255]];
    let expected = [black, white, red, white].concat().repeat(2);
    assert_eq!(pixels(states("A", "A")), expected);
    assert_eq!(pixels(states("A", "B")), expected);
}

/// Graphics states there is no room for are left out, and what was kept of a page is let go
/// at its end.
#[test]
fn test_the_graphics_states_kept_for_a_page_are_bounded() {
    let doc = doc_from_objects(&[
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /ca 0.5 >>",
        "<< /ca 0.25 >>",
    ]);
    let mut renderer = PageRenderer::new(RenderOptions::default());
    renderer.ext_g_state_room = Room::of(10_000);
    let alpha = |renderer: &PageRenderer, id: u32| {
        let named = Object::Reference(ObjectRef::new(id, 0));
        renderer
            .ext_g_state(&named, None, &doc)
            .and_then(|read| read.fill_alpha)
    };
    assert_eq!([3, 4, 3].map(|id| alpha(&renderer, id)), [Some(0.5), None, Some(0.5)]);
    renderer.drop_page_caches();
    assert!(renderer.ext_g_states.lock_or_recover().is_empty());
    assert_eq!(alpha(&renderer, 4), Some(0.25));
}

/// A page of 40 x 10 points that draws the object `/Im0` at each of `places`, in cells of
/// ten points. Each is of a size of its own, so that none is drawn from what was made for
/// another.
fn page_drawing_an_image_at(places: &[u32], image: &str, samples: &[u8]) -> PdfDocument {
    let stream = |entries: &str, data: &[u8]| {
        let mut body = format!("<< {entries} /Length {} >>\nstream\n", data.len()).into_bytes();
        body.extend_from_slice(data);
        body.extend_from_slice(b"\nendstream");
        body
    };
    let draws: String = places
        .iter()
        .map(|cell| format!("q {0} 0 0 {0} {1} 0 cm /Im0 Do Q ", 10 - cell, 10 * cell))
        .collect();
    let content = format!("0 0 0 1 k {draws}");
    PdfDocument::from_bytes(assemble_pdf(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 10] /Contents 4 0 R \
          /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_vec(),
        stream("", content.as_bytes()),
        stream(&format!("/Type /XObject /Subtype /Image /Width 2 /Height 2 {image}"), samples),
    ]))
    .expect("opens")
}

/// Which cells of the page are dark, and what was reported, where an image may be read again
/// for six samples. An image of four is counted as five.
fn cells_within_six_samples(doc: &PdfDocument, with_inks: bool) -> (Vec<bool>, Vec<String>) {
    super::super::repeated_images::SAMPLES_READ_AGAIN.set(6);
    let mut renderer = PageRenderer::new(RenderOptions::with_dpi(72).as_raw());
    renderer.force_cmyk_sidecar = with_inks;
    let page = renderer.render_page(doc, 0);
    super::super::repeated_images::SAMPLES_READ_AGAIN.set(1 << 30);
    let page = page.expect("renders");
    let row = &page.data[5 * 40 * 4..][..40 * 4];
    let dark = (0..4).map(|cell| row[(10 * cell + 5) * 4] < 128).collect();
    let warnings = doc.structured_warnings().into_iter().map(|w| w.message);
    (dark, warnings.collect())
}

/// The ink of an image is read beside its picture: that is not its second reading.
#[test]
fn test_the_ink_of_an_image_is_not_counted_as_a_second_reading() {
    let images = [
        ("/ColorSpace /DeviceCMYK /BitsPerComponent 8", vec![255u8; 16]),
        ("/ColorSpace /DeviceRGB /BitsPerComponent 8", vec![0u8; 12]),
        ("/ImageMask true /BitsPerComponent 1", vec![0u8; 2]),
    ];
    for (image, samples) in images {
        let doc = page_drawing_an_image_at(&[0, 1], image, &samples);
        let drawn = cells_within_six_samples(&doc, true);
        assert_eq!(drawn, (vec![true, true, false, false], vec![]), "{image}");
    }
}

/// Past the limit an image, also one that is a mask, is left out of the page, and that is
/// said; what was drawn before stays.
#[test]
fn test_an_image_past_the_limit_is_left_out_of_the_page() {
    let images = [
        ("/ColorSpace /DeviceGray /BitsPerComponent 8", vec![0u8; 4]),
        ("/ImageMask true /BitsPerComponent 1", vec![0u8; 2]),
    ];
    let warning = "the page draws its images again more often than a page's budget allows; \
                   not all of them are drawn";
    for (image, samples) in images {
        let doc = page_drawing_an_image_at(&[0, 1, 2], image, &samples);
        let drawn = cells_within_six_samples(&doc, false);
        assert_eq!(drawn, (vec![true, true, false, false], vec![warning.to_string()]), "{image}");
    }
}
