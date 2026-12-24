//! Every rule the PDF/X validator declares is checked: each one is raised by
//! a document that breaks it and not by one that keeps it.
//!
//! Seventeen declared rules — alternate images, DeviceN spaces, embedded
//! files, external streams, font widths and subset glyphs, form XObjects,
//! halftones, Lab colour, OPI, PostScript, pre-separated pages, printer's
//! marks, reference XObjects, image soft masks, transfer functions and trap
//! networks — were never evaluated, so a file breaking one of them was never
//! reported for it.

mod common;

use pdf_oxide::compliance::{
    validate_pdf_x, PdfXLevel, PdfXValidator, XErrorCode, PDFX_UNAUDITED_CLAUSES,
    PDFX_UNCHECKED_RULES,
};
use pdf_oxide::PdfDocument;

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

/// A one-page document: catalog (1, with `catalog_extra`), page tree (2),
/// page (3, with `page_extra` and `resources`), content (4); `extra` are
/// objects 5 onwards.
fn pdf(
    catalog_extra: &str,
    page_extra: &str,
    resources: &str,
    content: &str,
    extra: &[Vec<u8>],
) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /TrimBox [0 0 200 200] \
             /Contents 4 0 R /Resources << {resources} >> {page_extra} >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
    ];
    objects.extend(extra.iter().cloned());
    let mut out = b"%PDF-1.6\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

fn count(bytes: Vec<u8>, level: PdfXLevel, code: XErrorCode) -> usize {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let result = validate_pdf_x(&doc, level).expect("validate");
    result.errors.iter().filter(|e| e.code == code).count()
}

/// A page drawing XObject X0 (object 5) whose dictionary has `entries`.
fn xobject(entries: &str, content: &str) -> Vec<u8> {
    pdf(
        "",
        "",
        "/XObject << /X0 5 0 R >>",
        &format!("/X0 Do {content}"),
        &[stream(&format!("/Type /XObject {entries}"), &[0])],
    )
}

const IMAGE: &str =
    "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8";
const FORM: &str = "/Subtype /Form /BBox [0 0 1 1]";

#[test]
fn test_an_image_with_alternates_is_reported() {
    let code = XErrorCode::AlternateImageNotAllowed;
    assert_eq!(count(xobject(IMAGE, ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(xobject(&format!("{IMAGE} /Alternates []"), ""), PdfXLevel::X4, code), 1);
}

#[test]
fn test_opi_on_an_image_or_form_is_reported() {
    let code = XErrorCode::OpiNotAllowed;
    assert_eq!(count(xobject(FORM, ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(xobject(&format!("{FORM} /OPI << >>"), ""), PdfXLevel::X4, code), 1);
    assert_eq!(count(xobject(&format!("{IMAGE} /OPI << >>"), ""), PdfXLevel::X1a2003, code), 1);
}

#[test]
fn test_postscript_xobjects_and_operators_are_reported() {
    let code = XErrorCode::PostScriptXObjectNotAllowed;
    assert_eq!(count(xobject(FORM, ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(xobject("/Subtype /PS", ""), PdfXLevel::X4, code), 1);
    assert_eq!(count(xobject(&format!("{FORM} /Subtype2 /PS"), ""), PdfXLevel::X4, code), 1);
    assert_eq!(count(xobject(FORM, "(x) PS"), PdfXLevel::X4, code), 1);
}

#[test]
fn test_a_reference_xobject_is_reported_except_where_admitted() {
    let code = XErrorCode::ReferenceXObjectNotAllowed;
    let reference = format!("{FORM} /Ref << /F (other.pdf) /Page 0 >>");
    assert_eq!(count(xobject(FORM, ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(xobject(&reference, ""), PdfXLevel::X4, code), 1);
    assert_eq!(count(xobject(&reference, ""), PdfXLevel::X5g, code), 0);
}

#[test]
fn test_a_form_without_a_bounding_box_is_reported() {
    let code = XErrorCode::FormXObjectInvalid;
    assert_eq!(count(xobject(FORM, ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(xobject("/Subtype /Form", ""), PdfXLevel::X4, code), 1);
    assert_eq!(count(xobject(&format!("{FORM} /FormType 2"), ""), PdfXLevel::X4, code), 1);
}

/// A page using extended graphics state GS0 with `entries`.
fn gstate(entries: &str) -> Vec<u8> {
    pdf(
        "",
        "",
        &format!("/ExtGState << /GS0 << /Type /ExtGState {entries} >> >>"),
        "/GS0 gs",
        &[],
    )
}

#[test]
fn test_a_transfer_function_is_reported() {
    let code = XErrorCode::TransferFunctionNotAllowed;
    assert_eq!(count(gstate("/LW 1"), PdfXLevel::X4, code), 0);
    assert_eq!(count(gstate("/TR2 /Default"), PdfXLevel::X4, code), 0);
    assert_eq!(count(gstate("/TR /Identity"), PdfXLevel::X4, code), 1);
    assert_eq!(count(gstate("/TR2 /Identity"), PdfXLevel::X1a2003, code), 1);
}

#[test]
fn test_a_halftone_other_than_type_one_or_five_is_reported() {
    let code = XErrorCode::HalftoneTypeNotAllowed;
    let screen = "/Frequency 60 /Angle 45 /SpotFunction /Round";
    assert_eq!(
        count(gstate(&format!("/HT << /HalftoneType 1 {screen} >>")), PdfXLevel::X4, code),
        0
    );
    assert_eq!(count(gstate("/HT /Default"), PdfXLevel::X4, code), 0);
    assert_eq!(
        count(gstate("/HT << /HalftoneType 6 /Width 1 /Height 1 >>"), PdfXLevel::X4, code),
        1
    );
    assert_eq!(
        count(
            gstate(&format!("/HT << /HalftoneType 1 /HalftoneName (x) {screen} >>")),
            PdfXLevel::X4,
            code
        ),
        1
    );
    assert_eq!(
        count(
            gstate("/HT << /HalftoneType 5 /Default << /HalftoneType 10 >> >>"),
            PdfXLevel::X4,
            code
        ),
        1
    );
}

#[test]
fn test_lab_colour_is_reported_in_pdfx1a_only() {
    let code = XErrorCode::LabColorNotAllowed;
    let lab = pdf(
        "",
        "",
        "/ColorSpace << /CS0 [/Lab << /WhitePoint [0.95 1 1.09] >>] >>",
        "/CS0 cs 50 0 0 sc 0 0 10 10 re f",
        &[],
    );
    assert_eq!(count(lab.clone(), PdfXLevel::X1a2003, code), 1);
    assert_eq!(count(lab, PdfXLevel::X32003, code), 0);
}

/// A page filling with DeviceN space CS0 `[/DeviceN names /DeviceCMYK fn attrs]`.
fn devicen(names: &str, attributes: &str) -> Vec<u8> {
    pdf(
        "",
        "",
        &format!(
            "/ColorSpace << /CS0 [/DeviceN {names} /DeviceCMYK \
             << /FunctionType 2 /Domain [0 1] /N 1 >> {attributes}] >>"
        ),
        "0 0 10 10 re f",
        &[],
    )
}

#[test]
fn test_a_malformed_devicen_space_is_reported() {
    let code = XErrorCode::DeviceNInvalid;
    assert_eq!(count(devicen("[/Spot1 /Spot2]", ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(devicen("[/Spot1 /Spot1]", ""), PdfXLevel::X4, code), 1);
    assert_eq!(count(devicen("[]", ""), PdfXLevel::X4, code), 1);
    let nchannel = |colorants: &str| {
        devicen(
            "[/Cyan /Spot1]",
            &format!(
                "<< /Subtype /NChannel /Process << /ColorSpace /DeviceCMYK /Components \
                 [/Cyan /Magenta /Yellow /Black] >> {colorants} >>"
            ),
        )
    };
    assert_eq!(
        count(nchannel("/Colorants << /Spot1 [/Separation /Spot1 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /N 1 >>] >>"), PdfXLevel::X4, code),
        0
    );
    assert_eq!(count(nchannel(""), PdfXLevel::X4, code), 1);
}

#[test]
fn test_embedded_files_are_reported_in_pdfx1a_and_pdfx3_and_left_unchecked_later() {
    let code = XErrorCode::EmbeddedFileNotAllowed;
    let with = pdf(
        "/Names << /EmbeddedFiles << /Names [(a.txt) 5 0 R] >> >>",
        "",
        "",
        "",
        &[
            b"<< /Type /Filespec /F (a.txt) /EF << /F 6 0 R >> >>".to_vec(),
            stream("/Type /EmbeddedFile", b"a"),
        ],
    );
    let without = pdf("", "", "", "", &[]);
    assert_eq!(count(without, PdfXLevel::X1a2003, code), 0);
    assert_eq!(count(with.clone(), PdfXLevel::X1a2003, code), 1);
    assert_eq!(count(with.clone(), PdfXLevel::X32002, code), 1);
    let doc = PdfDocument::from_bytes(with).unwrap();
    let x4 = validate_pdf_x(&doc, PdfXLevel::X4).unwrap();
    assert!(x4
        .unchecked_rules
        .iter()
        .any(|r| r == "EmbeddedFileNotAllowed"));
    assert!(!x4.is_compliant);
}

#[test]
fn test_a_stream_held_in_an_external_file_is_reported() {
    let code = XErrorCode::ExternalContentNotAllowed;
    assert_eq!(count(xobject(IMAGE, ""), PdfXLevel::X4, code), 0);
    assert_eq!(count(xobject(&format!("{IMAGE} /F (image.raw)"), ""), PdfXLevel::X4, code), 1);
}

#[test]
fn test_a_simple_font_without_widths_is_reported() {
    let code = XErrorCode::FontMissingWidths;
    let font = |widths: &str| {
        pdf(
            "",
            "",
            "/Font << /F1 5 0 R >>",
            "BT /F1 12 Tf (a) Tj ET",
            &[format!("<< /Type /Font /Subtype /Type1 /BaseFont /Body {widths} >>").into_bytes()],
        )
    };
    assert_eq!(
        count(font("/FirstChar 97 /LastChar 98 /Widths [500 500]"), PdfXLevel::X4, code),
        0
    );
    assert_eq!(count(font(""), PdfXLevel::X4, code), 1);
    assert_eq!(count(font("/FirstChar 97 /LastChar 98 /Widths [500]"), PdfXLevel::X4, code), 1);
}

/// A subset Type 1 font with a CFF program and `char_set`, drawing `text`.
fn type1_subset(char_set: &str, text: &str) -> Vec<u8> {
    pdf(
        "",
        "",
        "/Font << /F1 5 0 R >>",
        &format!("BT /F1 12 Tf ({text}) Tj ET"),
        &[
            b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Body /FirstChar 65 /LastChar 67 \
              /Widths [500 500 500] /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
                .to_vec(),
            format!(
                "<< /Type /FontDescriptor /FontName /ABCDEF+Body /Flags 32 /FontBBox [0 0 1 1] \
                 /ItalicAngle 0 /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile3 7 0 R {char_set} >>"
            )
            .into_bytes(),
            stream("/Subtype /Type1C", b"cff"),
        ],
    )
}

/// A subset TrueType CIDFont of three glyphs, drawn with CID `cid`.
fn cid_subset(cid: u16) -> Vec<u8> {
    let mut program = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0];
    program.extend_from_slice(b"maxp");
    program.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 28, 0, 0, 0, 6]);
    program.extend_from_slice(&[0, 0, 0x50, 0, 0, 3]);
    pdf(
        "",
        "",
        "/Font << /F1 5 0 R >>",
        &format!("BT /F1 12 Tf <{cid:04X}> Tj ET"),
        &[
            b"<< /Type /Font /Subtype /Type0 /BaseFont /ABCDEF+Body /Encoding /Identity-H \
              /DescendantFonts [6 0 R] >>"
                .to_vec(),
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /ABCDEF+Body /CIDToGIDMap /Identity \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /FontDescriptor 7 0 R >>"
                .to_vec(),
            b"<< /Type /FontDescriptor /FontName /ABCDEF+Body /Flags 4 /FontBBox [0 0 1 1] \
              /ItalicAngle 0 /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile2 8 0 R >>"
                .to_vec(),
            stream("", &program),
        ],
    )
}

#[test]
fn test_a_subset_font_drawing_a_glyph_it_lacks_is_reported() {
    let code = XErrorCode::FontSubsetIncomplete;
    assert_eq!(count(type1_subset("/CharSet (/A/B)", "AB"), PdfXLevel::X4, code), 0);
    assert_eq!(count(type1_subset("/CharSet (/A/B)", "AC"), PdfXLevel::X4, code), 1);
    assert_eq!(count(cid_subset(2), PdfXLevel::X4, code), 0);
    assert_eq!(count(cid_subset(5), PdfXLevel::X4, code), 1);
}

#[test]
fn test_a_subset_font_whose_glyphs_cannot_be_resolved_leaves_the_rule_unchecked() {
    let doc = PdfDocument::from_bytes(type1_subset("", "AB")).unwrap();
    let result = validate_pdf_x(&doc, PdfXLevel::X1a2003).unwrap();
    assert!(result
        .unchecked_rules
        .iter()
        .any(|r| r == "FontSubsetIncomplete"));
    assert!(!result.is_compliant);
}

#[test]
fn test_an_image_soft_mask_is_reported_where_transparency_is_not_allowed() {
    let code = XErrorCode::SoftMaskNotAllowed;
    let masked = xobject(&format!("{IMAGE} /SMask 6 0 R"), "");
    assert_eq!(count(xobject(IMAGE, ""), PdfXLevel::X1a2003, code), 0);
    assert_eq!(count(masked.clone(), PdfXLevel::X1a2003, code), 1);
    assert_eq!(count(masked, PdfXLevel::X4, code), 0);
    // Table 89: the entry means nothing where the data is not JPEG 2000.
    let in_data = |filter: &str| xobject(&format!("{IMAGE} {filter} /SMaskInData 1"), "");
    assert_eq!(count(in_data("/Filter /JPXDecode"), PdfXLevel::X32003, code), 1);
    assert_eq!(count(in_data(""), PdfXLevel::X32003, code), 0);
}

#[test]
fn test_a_preseparated_page_is_reported() {
    let code = XErrorCode::PreseparatedNotAllowed;
    assert_eq!(count(pdf("", "", "", "", &[]), PdfXLevel::X4, code), 0);
    assert_eq!(
        count(
            pdf("", "/SeparationInfo << /Pages [3 0 R] /DeviceColorant /Cyan >>", "", "", &[]),
            PdfXLevel::X4,
            code
        ),
        1
    );
}

/// A page whose annotations are `annots`, each with appearance object 5.
fn annotated(annots: &[&str]) -> Vec<u8> {
    let list = annots.join(" ");
    pdf(
        "",
        &format!("/Annots [{list}]"),
        "",
        "",
        &[stream("/Type /XObject /Subtype /Form /BBox [0 0 1 1]", b"")],
    )
}

#[test]
fn test_a_printers_mark_without_appearance_is_reported() {
    let code = XErrorCode::PrinterMarkInvalid;
    let ok = "<< /Type /Annot /Subtype /PrinterMark /Rect [0 0 5 5] /F 4 /AP << /N 5 0 R >> >>";
    let bad = "<< /Type /Annot /Subtype /PrinterMark /Rect [0 0 5 5] /F 4 >>";
    assert_eq!(count(annotated(&[ok]), PdfXLevel::X4, code), 0);
    assert_eq!(count(annotated(&[bad]), PdfXLevel::X4, code), 1);
}

#[test]
fn test_a_trap_network_annotation_is_checked() {
    let code = XErrorCode::TrapNetInvalid;
    let ok = "<< /Type /Annot /Subtype /TrapNet /Rect [0 0 200 200] /F 4 /LastModified (D:20240101) /AP << /N 5 0 R >> >>";
    let undated =
        "<< /Type /Annot /Subtype /TrapNet /Rect [0 0 200 200] /F 4 /AP << /N 5 0 R >> >>";
    let link = "<< /Type /Annot /Subtype /Link /Rect [0 0 5 5] /Dest [3 0 R /Fit] >>";
    assert_eq!(count(annotated(&[link, ok]), PdfXLevel::X4, code), 0);
    assert_eq!(count(annotated(&[undated]), PdfXLevel::X4, code), 1);
    assert_eq!(count(annotated(&[ok, link]), PdfXLevel::X4, code), 1, "not the last annotation");
    assert!(count(annotated(&[ok, ok]), PdfXLevel::X4, code) >= 1, "two on one page");
}

#[test]
fn test_the_pdfx_validator_checks_every_rule_it_declares() {
    assert!(PDFX_UNCHECKED_RULES.is_empty(), "{PDFX_UNCHECKED_RULES:?}");
    // Every declared rule is checked; the standard's other clauses are
    // named as not audited, so no level reads as fully checked.
    assert_eq!(PdfXValidator::unchecked_rules(PdfXLevel::X1a2003), [PDFX_UNAUDITED_CLAUSES]);
    assert_eq!(
        PdfXValidator::unchecked_rules(PdfXLevel::X4),
        [PDFX_UNAUDITED_CLAUSES, "EmbeddedFileNotAllowed"]
    );
}

#[test]
fn test_an_xobject_no_content_draws_is_not_judged() {
    let unused = pdf(
        "",
        "",
        "/XObject << /X0 5 0 R >>",
        "0 0 1 1 re f",
        &[stream("/Type /XObject /Subtype /PS", b"")],
    );
    assert_eq!(count(unused, PdfXLevel::X4, XErrorCode::PostScriptXObjectNotAllowed), 0);
}

#[test]
fn test_a_trailer_size_far_past_the_objects_is_not_walked() {
    let mut bytes = pdf("", "", "", "", &[]);
    let at = bytes
        .windows(8)
        .position(|w| w == b"/Size 5 ")
        .expect("trailer");
    bytes.splice(at..at + 8, b"/Size 2147483648 ".iter().copied());
    let started = common::cost::thread_cpu();
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    validate_pdf_x(&doc, PdfXLevel::X4).expect("validate");
    assert!(
        common::cost::thread_cpu().saturating_sub(started) < std::time::Duration::from_secs(10)
    );
}

/// A colour space may be an object of its own, reached through another.
#[test]
fn test_a_device_colour_space_behind_references_is_reported() {
    let code = XErrorCode::DeviceColorWithoutIntent;
    let named = |target: &str| {
        let resources = "/ColorSpace << /CS0 5 0 R >>";
        pdf("", "", resources, "", &[b"6 0 R".to_vec(), target.as_bytes().to_vec()])
    };
    assert_eq!(count(named("/DeviceRGB"), PdfXLevel::X4, code), 1);
    assert_eq!(count(named("[/DeviceCMYK]"), PdfXLevel::X4, code), 1);
    let calibrated = "[/CalGray << /WhitePoint [0.95 1 1.09] >>]";
    assert_eq!(count(named(calibrated), PdfXLevel::X4, code), 0);
}
