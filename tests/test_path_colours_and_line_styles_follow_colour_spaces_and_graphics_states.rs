//! Paths report the colour set through a colour space and the line style set
//! through a graphics state dictionary.
//!
//! ISO 32000-1:2008 §8.6.8 (Table 74): `cs`/`CS` select a colour space and
//! `sc`/`scn` give the components in it. §8.4.5 (Table 58): `gs` sets `/LW`,
//! `/LC`, `/LJ`, `/ML` and `/D` from the named dictionary. Path extraction
//! read only the device colour operators and the line operators, so a path
//! filled after `/CS0 cs 1 sc` reported black, and a path stroked under
//! `/GS1 gs` reported the previous width and dash. The renderer and the text
//! extractor read them already.
//!
//! The page: a Separation colour space whose tint 1 is red, a graphics state
//! of width 5 and dash `[3 1] 0`, used on the page and inside a form XObject.
//! Further pages try the stroke side, the colour a space starts with, a
//! device colour that leaves the space, `q`/`Q`, a Pattern colour and CMYK.

mod common;

use pdf_oxide::PdfDocument;

const RESOURCES: &str = "<< /ColorSpace << /CS0 [/Separation /Red /DeviceRGB \
                         << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>] \
                         /CS1 /DeviceCMYK \
                         /CS4 [/Separation /Broken /DeviceRGB << /FunctionType 99 >>] \
                         /CS3 [/DeviceN [/A /B] /DeviceRGB \
                         << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>] >> \
                         /ExtGState << /GS1 << /LW 5 /D [[3 1] 0] /LC 1 /LJ 2 /ML 4 >> \
                         /GS2 << /LC 7 /LW 3 >> /GS9 [1 2] >> >>";

/// A one-page file: `content` on the page, and when `form` is given, a form
/// XObject `/Fm1` that holds it, with the same resources of its own.
fn page(content: &str, form: Option<&str>) -> Vec<u8> {
    page_with_form_resources(content, form.map(|f| (f, RESOURCES)))
}

/// As [`page`], with the resources the form carries given.
fn page_with_form_resources(content: &str, form: Option<(&str, &str)>) -> Vec<u8> {
    build_page(content, RESOURCES, form)
}

/// As [`page_with_form_resources`], with the page's own resources given.
fn build_page(content: &str, resources: &str, form: Option<(&str, &str)>) -> Vec<u8> {
    build_page_with_objects(content, resources, form, &[])
}

/// As [`build_page`], with further objects numbered from 6.
fn build_page_with_objects(
    content: &str,
    resources: &str,
    form: Option<(&str, &str)>,
    extra: &[String],
) -> Vec<u8> {
    let page_resources = if form.is_some() {
        // The form goes in before the closing `>>` of the resource dictionary.
        let open = resources.strip_suffix(">>").expect("a resource dictionary");
        format!("{open} /XObject << /Fm1 5 0 R >> >>")
    } else {
        resources.to_string()
    };
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources {page_resources} >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        match form {
            Some((f, form_resources)) => format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources {form_resources} \
                 /Length {} >>\nstream\n{f}\nendstream",
                f.len()
            ),
            None => "<< >>".to_string(),
        },
    ];
    objects.extend(extra.iter().cloned());
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn paths(content: &str) -> Vec<pdf_oxide::elements::PathContent> {
    PdfDocument::from_bytes(page(content, None))
        .unwrap()
        .extract_paths(0)
        .unwrap()
}

fn rgb(c: Option<pdf_oxide::layout::Color>) -> (f32, f32, f32) {
    let c = c.expect("the path has the colour");
    (c.r, c.g, c.b)
}

const RED: (f32, f32, f32) = (1.0, 0.0, 0.0);

const DRAWING: &str = "/CS0 cs 1 sc 0 0 10 10 re f /GS1 gs 20 0 10 10 re S";

#[test]
fn test_path_colours_and_line_styles_follow_colour_spaces_and_graphics_states() {
    // On the page, then the same drawing inside a form XObject.
    let content = format!("{DRAWING} q 1 0 0 1 100 100 cm /Fm1 Do Q");
    let doc = PdfDocument::from_bytes(page(&content, Some(DRAWING))).unwrap();
    let paths = doc.extract_paths(0).unwrap();
    assert_eq!(paths.len(), 4, "{paths:?}");
    for pair in paths.chunks(2) {
        assert_eq!(rgb(pair[0].fill_color), RED, "tint 1 of the separation is red");
        assert_eq!(pair[1].stroke_width, 5.0, "the graphics state's /LW");
        let dash = pair[1]
            .dash_pattern
            .as_ref()
            .expect("the graphics state's /D");
        assert_eq!((dash.0.as_slice(), dash.1), (&[3.0f32, 1.0][..], 0.0));
    }
}

#[test]
fn test_a_stroke_colour_in_a_colour_space_is_reported() {
    let p = paths("/CS0 CS 1 SC 0 0 10 10 re S");
    assert_eq!(rgb(p[0].stroke_color), RED);
}

#[test]
fn test_a_colour_space_starts_with_its_initial_colour() {
    // §8.6.8, Table 74: a Separation space starts at the full tint.
    let p = paths("/CS0 cs 0 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), RED);
}

#[test]
fn test_a_device_colour_leaves_the_colour_space_and_q_restores_it() {
    let p = paths("/CS0 cs 1 sc q 0 1 0 rg 0 0 10 10 re f Q 20 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), (0.0, 1.0, 0.0), "rg is a device colour");
    assert_eq!(rgb(p[1].fill_color), RED, "Q restores the separation colour");
}

#[test]
fn test_a_graphics_state_is_undone_by_q() {
    let p = paths("q /GS1 gs 0 0 10 10 re S Q 20 0 10 10 re S");
    assert_eq!(p[0].stroke_width, 5.0);
    assert_eq!(p[1].stroke_width, 1.0, "the width before q");
    assert!(p[1].dash_pattern.is_none(), "the dash before q");
}

#[test]
fn test_a_graphics_state_sets_cap_join_and_miter_limit() {
    use pdf_oxide::elements::{LineCap, LineJoin};
    let p = paths("/GS1 gs 0 0 10 10 re S");
    assert_eq!(p[0].line_cap, LineCap::Round);
    assert_eq!(p[0].line_join, LineJoin::Bevel);
    assert_eq!(p[0].miter_limit, 4.0);
}

#[test]
fn test_a_pattern_colour_leaves_the_colour_as_it_was() {
    let p = paths("1 0 0 rg /Pattern cs /P1 scn 0 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), RED, "a pattern has no colour to report");
}

#[test]
fn test_a_cmyk_colour_space_reports_the_colour_k_gives() {
    let p = paths(
        "/CS1 cs 0 0 0 1 sc 0 0 10 10 re f 0 0 0 1 k 20 0 10 10 re f \
         /CS1 cs 0 1 1 0 sc 40 0 10 10 re f 0 1 1 0 k 60 0 10 10 re f",
    );
    assert_eq!(rgb(p[0].fill_color), rgb(p[1].fill_color), "black ink");
    assert_eq!(rgb(p[2].fill_color), rgb(p[3].fill_color), "magenta and yellow ink");
    assert_ne!(rgb(p[0].fill_color), rgb(p[2].fill_color));
}

#[test]
fn test_a_colour_space_that_cannot_be_found_is_reported_and_read_by_component_count() {
    let doc = PdfDocument::from_bytes(page("/Nowhere cs 0 1 0 sc 0 0 10 10 re f", None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(rgb(p[0].fill_color), (0.0, 1.0, 0.0));
    let _ = doc.extract_paths(0);
    let told: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("/Nowhere"))
        .map(|w| w.message)
        .collect();
    assert_eq!(told.len(), 1, "told once: {told:?}");
}

/// Resources whose `/CS0` is a different space from the page's: tint 1 is green.
const GREEN_RESOURCES: &str = "<< /ColorSpace << /CS0 [/Separation /Green /DeviceRGB \
                               << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [0 1 0] /N 1 >>] >> >>";

#[test]
fn test_a_colour_space_name_means_what_the_resources_in_scope_say() {
    let content = "/CS0 cs 1 sc 0 0 10 10 re f q /Fm1 Do Q /CS0 cs 1 sc 40 0 10 10 re f";
    let form = "/CS0 cs 1 sc 20 0 10 10 re f";
    let doc =
        PdfDocument::from_bytes(page_with_form_resources(content, Some((form, GREEN_RESOURCES))))
            .unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(p.len(), 3);
    assert_eq!(rgb(p[0].fill_color), RED, "the page's /CS0");
    assert_eq!(rgb(p[1].fill_color), (0.0, 1.0, 0.0), "the form's own /CS0");
    assert_eq!(rgb(p[2].fill_color), RED, "the page's /CS0 again after the form");
}

#[test]
fn test_a_component_given_in_a_pattern_space_leaves_the_colour_as_it_was() {
    let p = paths("1 0 0 rg /Pattern cs 0.5 sc 0 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), RED, "a pattern space has no gray");
}

#[test]
fn test_a_colour_the_space_cannot_convert_is_reported_and_leaves_the_colour() {
    // A two-colorant space given one component.
    let doc =
        PdfDocument::from_bytes(page("1 0 0 rg /CS3 cs 0.5 sc 0 0 10 10 re f", None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_ne!(rgb(p[0].fill_color), (0.5, 0.5, 0.5), "not read as a gray");
    let told = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("cannot be converted"))
        .count();
    assert_eq!(told, 1);
}

#[test]
fn test_a_graphics_state_entry_of_a_wrong_value_is_reported_and_the_rest_is_kept() {
    let doc = PdfDocument::from_bytes(page("/GS2 gs 0 0 10 10 re S", None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(p[0].stroke_width, 3.0, "the valid /LW is kept");
    let told: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("/GS2"))
        .map(|w| w.message)
        .collect();
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].contains("LC"), "{told:?}");
}

#[test]
fn test_a_colour_space_whose_initial_colour_cannot_be_worked_out_leaves_the_colour() {
    let doc = PdfDocument::from_bytes(page("0 0 1 rg /CS4 cs 0 0 10 10 re f", None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(rgb(p[0].fill_color), (0.0, 0.0, 1.0), "the colour before cs");
    let told = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("/CS4"))
        .count();
    assert_eq!(told, 1);
}

#[test]
fn test_components_that_do_not_fit_the_device_space_are_reported_and_leave_the_colour() {
    // rg selected DeviceRGB: one component is not a colour in it.
    let doc = PdfDocument::from_bytes(page("1 0 0 rg 0.5 sc 0 0 10 10 re f", None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(rgb(p[0].fill_color), RED);
    let told: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("device colour space"))
        .map(|w| w.message)
        .collect();
    assert_eq!(told.len(), 1, "{told:?}");
    // Components that fit are read: three after rg, one after g, four after k.
    let p = paths("1 0 0 rg 0 1 0 sc 0 0 10 10 re f 0.25 g 0.5 sc 20 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), (0.0, 1.0, 0.0));
    assert_eq!(rgb(p[1].fill_color), (0.5, 0.5, 0.5));
}

#[test]
fn test_the_device_colour_space_comes_back_with_q_and_goes_with_a_space_that_was_not_found() {
    // q ... Q brings back the DeviceGray a page starts in: one component fits.
    let p = paths("q 1 0 0 rg Q 0.5 sc 0 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), (0.5, 0.5, 0.5));
    // After a space that was not found, the components are read as given.
    let p = paths("/Nowhere cs 0 1 1 sc 0 0 10 10 re f");
    assert_eq!(rgb(p[0].fill_color), (0.0, 1.0, 1.0));
}

#[test]
fn test_a_form_takes_the_device_colour_space_of_the_page_that_draws_it() {
    // The page sets DeviceRGB; the form's `sc` has three components.
    let content = "0 0 1 rg /Fm1 Do";
    let form = "1 0 0 sc 0 0 10 10 re f";
    let doc = PdfDocument::from_bytes(page(content, Some(form))).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(rgb(p[0].fill_color), RED);
}

#[test]
fn test_a_graphics_state_that_is_not_a_dictionary_is_reported() {
    // /GS9 names an array.
    let doc = PdfDocument::from_bytes(page("/GS9 gs 0 0 10 10 re S", None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(p[0].stroke_width, 1.0, "nothing was set");
    let told = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("/GS9"))
        .count();
    assert_eq!(told, 1);
}

#[test]
fn test_a_graphics_state_with_a_huge_dash_array_does_not_cost_its_length_at_each_use() {
    // A state written in place with a 100,000-entry dash array, named 20,000
    // times: each use must not read the array.
    let dash = "1 ".repeat(100_000);
    let resources =
        RESOURCES.replace("/GS9 [1 2]", &format!("/GS9 [1 2] /GS7 << /D [[{dash}] 0] /LW 4 >>"));
    let content = format!("{} 0 0 10 10 re S", "/GS7 gs ".repeat(20_000));
    let started = common::cost::thread_cpu();
    let doc = PdfDocument::from_bytes(build_page(&content, &resources, None)).unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(20),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
    assert_eq!(p[0].stroke_width, 4.0, "the rest of the state is applied");
    assert!(p[0].dash_pattern.is_none(), "past the limit it is a solid line");
}

#[test]
fn test_an_indirect_huge_dash_array_is_read_once_not_at_each_use() {
    // The state is written in place, its /D is an indirect object holding a
    // 100,000-entry array, and the state is named 20,000 times.
    let dash = "1 ".repeat(100_000);
    let resources = RESOURCES.replace("/GS9 [1 2]", "/GS9 [1 2] /GS7 << /D 6 0 R /LW 4 >>");
    let content = format!("{} 0 0 10 10 re S", "/GS7 gs ".repeat(20_000));
    let extra = [format!("[[{dash}] 0]")];
    let started = common::cost::thread_cpu();
    let doc = PdfDocument::from_bytes(build_page_with_objects(&content, &resources, None, &extra))
        .unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(20),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
    assert_eq!(p[0].stroke_width, 4.0);
    assert!(p[0].dash_pattern.is_none(), "past the limit it is a solid line");
}

#[test]
fn test_a_dash_array_past_the_limit_is_reported_as_a_solid_line() {
    let dash = "1 ".repeat(300);
    let resources =
        RESOURCES.replace("/GS9 [1 2]", &format!("/GS9 [1 2] /GS7 << /D [[{dash}] 0] >>"));
    let doc = PdfDocument::from_bytes(build_page_with_objects(
        "/GS7 gs 0 0 10 10 re S /GS7 gs 20 0 10 10 re S",
        &resources,
        None,
        &[],
    ))
    .unwrap();
    let _ = doc.extract_paths(0).unwrap();
    let told: Vec<String> = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("/GS7"))
        .map(|w| w.message)
        .collect();
    assert_eq!(told.len(), 1, "{told:?}");
    assert!(told[0].contains("solid line"), "{told:?}");
}

#[test]
fn test_two_states_sharing_a_dash_array_keep_their_own_phases() {
    // Both states write /D in place as [lengths phase] with the lengths in the
    // same indirect array: only the phase differs between them.
    let resources = RESOURCES
        .replace("/GS9 [1 2]", "/GS9 [1 2] /GS7 << /D [6 0 R 0] >> /GS8 << /D [6 0 R 4] >>");
    let content = "/GS7 gs 0 0 10 10 re S /GS8 gs 20 0 10 10 re S";
    let extra = ["[3 1]".to_string()];
    let doc = PdfDocument::from_bytes(build_page_with_objects(content, &resources, None, &extra))
        .unwrap();
    let p = doc.extract_paths(0).unwrap();
    let dash = |i: usize| {
        let d = p[i].dash_pattern.as_ref().expect("a dash");
        (d.0.clone(), d.1)
    };
    assert_eq!(dash(0), (vec![3.0, 1.0], 0.0));
    assert_eq!(dash(1), (vec![3.0, 1.0], 4.0));
}

#[test]
fn test_a_colour_space_resource_named_rgb_is_the_resource_not_a_device_space() {
    // Only the full device names identify device spaces (Table 74); /RGB is an
    // inline-image abbreviation and here the name of a Separation space.
    let resources = RESOURCES.replace(
        "/CS1 /DeviceCMYK",
        "/CS1 /DeviceCMYK /RGB [/Separation /Spot /DeviceRGB \
         << /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0 0] /N 1 >>]",
    );
    let doc = PdfDocument::from_bytes(build_page("/RGB cs 1 sc 0 0 10 10 re f", &resources, None))
        .unwrap();
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(rgb(p[0].fill_color), (1.0, 0.0, 0.0), "tint 1 of the spot colour");
}
