//! A colour or graphics-state operator written inside a text object is still
//! in force for the paths painted after it.
//!
//! ISO 32000-1:2008 §8.6.8: colour operators may appear at the page
//! description level or inside text objects; §9.1: most graphics-state
//! parameters may be set inside or outside the text object. `BT`/`ET` are not a
//! graphics-state scope (only `q`/`Q` are), so what a text object sets is
//! there when `ET` has passed. Path extraction skipped the text object whole
//! and reported the colour and line style from before it.

mod common;

use pdf_oxide::PdfDocument;

fn page(content: &str) -> PdfDocument {
    page_with_form(content, None)
}

/// As [`page`], with a form XObject `/Fm1` (object 6) holding `form` when given.
fn page_with_form(content: &str, form: Option<&str>) -> PdfDocument {
    let xobject = if form.is_some() {
        "/XObject << /Fm1 6 0 R >>"
    } else {
        ""
    };
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> /ExtGState << /GS1 << /LW 4 /LC 1 >> >> \
             {xobject} >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    if let Some(f) = form {
        objects.push(format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{f}\nendstream",
            f.len()
        ));
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        off.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for o in &off {
        pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

fn fills(content: &str) -> Vec<(f32, f32, f32)> {
    page(content)
        .extract_paths(0)
        .unwrap()
        .iter()
        .filter_map(|p| p.fill_color.map(|c| (c.r, c.g, c.b)))
        .collect()
}

#[test]
fn test_a_fill_colour_set_inside_a_text_object_is_the_colour_after_it() {
    let f = fills("1 1 1 rg BT 0 0 0 rg /F1 10 Tf (x) Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.0, 0.0, 0.0)]);
}

#[test]
fn test_a_gray_and_a_colour_space_colour_set_inside_a_text_object_reach_the_paths_after_it() {
    let f = fills("1 g BT 0.5 g /F1 10 Tf (x) Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.5, 0.5, 0.5)]);
    let f = fills("BT /DeviceRGB cs 0 1 0 sc /F1 10 Tf (x) Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.0, 1.0, 0.0)]);
}

#[test]
fn test_a_stroke_colour_and_line_width_set_inside_a_text_object_reach_the_paths_after_it() {
    let doc = page("BT 1 0 0 RG 5 w /F1 10 Tf (x) Tj ET 0 0 10 10 re S");
    let p = doc.extract_paths(0).unwrap();
    let s = p[0].stroke_color.expect("stroked");
    assert_eq!((s.r, s.g, s.b), (1.0, 0.0, 0.0));
    assert_eq!(p[0].stroke_width, 5.0);
}

#[test]
fn test_a_graphics_state_named_inside_a_text_object_reaches_the_paths_after_it() {
    let doc = page("BT /GS1 gs /F1 10 Tf (x) Tj ET 0 0 10 10 re S");
    assert_eq!(doc.extract_paths(0).unwrap()[0].stroke_width, 4.0);
}

#[test]
fn test_what_a_text_object_sets_inside_q_goes_with_the_q() {
    // Red inside q ... Q, then black again after Q: ET restores nothing, Q does.
    let f = fills("q BT 1 0 0 rg ET 0 0 5 5 re f Q 20 0 5 5 re f");
    assert_eq!(f, vec![(1.0, 0.0, 0.0), (0.0, 0.0, 0.0)]);
}

#[test]
fn test_text_that_looks_like_an_operator_sets_nothing() {
    // The string holds "1 0 0 rg"; only the operator outside it counts.
    let f = fills("0 0 1 rg BT /F1 10 Tf (1 0 0 rg) Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.0, 0.0, 1.0)]);
}

#[test]
fn test_a_text_object_that_sets_no_colour_leaves_the_colour_alone() {
    let f = fills("0 1 0 rg BT /F1 10 Tf (x) Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.0, 1.0, 0.0)]);
}

#[test]
fn test_a_run_of_text_object_openers_before_one_end_is_read_in_linear_time() {
    // 100,000 `BT` and then one `ET` that follows a colour: a scan from each
    // `BT` to the same `ET` would read the stream a hundred thousand times.
    let content = format!("{}0 1 0 rg ET 0 0 10 10 re f", "BT ".repeat(100_000));
    let started = common::cost::thread_cpu();
    let f = fills(&content);
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(20),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
    assert_eq!(f, vec![(0.0, 1.0, 0.0)]);
}

#[test]
fn test_a_colour_set_in_a_text_object_written_without_white_space_is_read() {
    // Producers write `rg/F1`, `g/F1` and `w[` without a space after the operator.
    let f = fills("1 1 1 rg BT 0 1 0 rg/F1 10 Tf(x)Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.0, 1.0, 0.0)]);
    let f = fills("1 g BT 0.25 g/F1 10 Tf(x)Tj ET 0 0 10 10 re f");
    assert_eq!(f, vec![(0.25, 0.25, 0.25)]);
    let doc = page("BT 6 w[(a)]TJ ET 0 0 10 10 re S");
    assert_eq!(doc.extract_paths(0).unwrap()[0].stroke_width, 6.0);
}

#[test]
fn test_the_quote_text_operators_do_not_disturb_a_text_object_that_sets_a_colour() {
    let doc = page("BT 0 1 0 rg /F1 10 Tf (a) ' 1 2 (b) \" ET 0 0 10 10 re f");
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(p.len(), 1);
    let c = p[0].fill_color.unwrap();
    assert_eq!((c.r, c.g, c.b), (0.0, 1.0, 0.0));
}

#[test]
fn test_a_dash_and_a_miter_limit_set_inside_a_text_object_reach_the_paths_after_it() {
    let doc = page("BT [3 1] 0 d 2 M ET 0 0 10 10 re S");
    let p = doc.extract_paths(0).unwrap();
    assert_eq!(p[0].dash_pattern.as_ref().map(|d| d.0.clone()), Some(vec![3.0, 1.0]));
    assert_eq!(p[0].miter_limit, 2.0);
}

#[test]
fn test_a_colour_set_in_a_text_object_of_a_form_is_the_colour_after_it_in_the_form() {
    let doc = page_with_form("/Fm1 Do", Some("BT 1 0 0 rg /F1 10 Tf (x) Tj ET 0 0 10 10 re f"));
    let p = doc.extract_paths(0).unwrap();
    let c = p[0].fill_color.unwrap();
    assert_eq!((c.r, c.g, c.b), (1.0, 0.0, 0.0));
}

#[test]
fn test_openers_hidden_from_the_scan_by_a_digit_before_them_are_read_in_linear_time() {
    // `1BT` is a text-object opener to the reader but not to the scan, which
    // sees an operator only after white space or the end of a string, array
    // or name. They sit in the operands of the colour that follows them.
    let content = format!("BT {}0 1 0 rg ET 0 0 10 10 re f", "1BT ".repeat(100_000));
    let started = common::cost::thread_cpu();
    let f = fills(&content);
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(20),
        "{:?}",
        common::cost::thread_cpu().saturating_sub(started)
    );
    assert_eq!(f, vec![(0.0, 1.0, 0.0)]);
}
