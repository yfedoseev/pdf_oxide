//! Every rule the PDF/A validator declares is checked: each one is raised by
//! a document that breaks it and not by one that keeps it.
//!
//! The validator listed ten rules it never evaluated — font tables and
//! encodings, ICC profiles and their versions, image dictionaries,
//! multimedia, actions, the PDF/A-3 file relationship, PostScript and
//! reference XObjects — so a document breaking any of them was reported only
//! as incomplete, never as failing that rule.

use pdf_oxide::compliance::{ErrorCode, PdfALevel, PdfAValidator, PDFA_UNCHECKED_RULES};
use pdf_oxide::PdfDocument;

/// A stream object: its dictionary entries and data.
fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\nendstream");
    out
}

/// A one-page document. Objects 1 to 4 are the catalog (with
/// `catalog_extra`), the page tree, the page (with `page_extra` and
/// `resources`) and its content; `extra` are objects 5 onwards.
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
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
             /Resources << {resources} >> {page_extra} >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
    ];
    objects.extend(extra.iter().cloned());
    let mut out = b"%PDF-1.7\n".to_vec();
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

/// How many errors of `code` validation against `level` raises.
fn count(bytes: Vec<u8>, level: PdfALevel, code: ErrorCode) -> usize {
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let result = PdfAValidator::new()
        .validate(&doc, level)
        .expect("validate");
    result.errors.iter().filter(|e| e.code == code).count()
}

/// A TrueType/OpenType program holding only a table directory of `tags`;
/// a `cmap` among them holds the subtables `encodings`.
fn sfnt(tags: &[&[u8; 4]], encodings: &[(u16, u16)]) -> Vec<u8> {
    let mut d = vec![0, 1, 0, 0];
    d.extend_from_slice(&(tags.len() as u16).to_be_bytes());
    d.extend_from_slice(&[0; 6]);
    let cmap_at = 12 + tags.len() * 16;
    for t in tags {
        d.extend_from_slice(*t);
        d.extend_from_slice(&[0; 4]);
        let offset = if *t == b"cmap" { cmap_at as u32 } else { 0 };
        d.extend_from_slice(&offset.to_be_bytes());
        d.extend_from_slice(&[0; 4]);
    }
    if tags.contains(&b"cmap") {
        d.extend_from_slice(&[0, 0]);
        d.extend_from_slice(&(encodings.len() as u16).to_be_bytes());
        for (p, e) in encodings {
            d.extend_from_slice(&p.to_be_bytes());
            d.extend_from_slice(&e.to_be_bytes());
            d.extend_from_slice(&[0; 4]);
        }
    }
    d
}

const FULL: &[&[u8; 4]] = &[
    b"cmap", b"glyf", b"head", b"hhea", b"hmtx", b"loca", b"maxp",
];

/// A page drawing with TrueType font F1 (object 5), whose descriptor (6) has
/// `flags` and whose program (7) is `program`.
fn truetype(font_extra: &str, flags: i64, program: Vec<u8>) -> Vec<u8> {
    pdf(
        "",
        "",
        "/Font << /F1 5 0 R >>",
        "BT /F1 12 Tf (a) Tj ET",
        &[
            format!(
                "<< /Type /Font /Subtype /TrueType /BaseFont /T /FirstChar 97 /LastChar 97 \
                 /Widths [500] /FontDescriptor 6 0 R {font_extra} >>"
            )
            .into_bytes(),
            format!(
                "<< /Type /FontDescriptor /FontName /T /Flags {flags} /FontBBox [0 0 1 1] \
                 /ItalicAngle 0 /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile2 7 0 R >>"
            )
            .into_bytes(),
            stream("", &program),
        ],
    )
}

#[test]
fn test_a_truetype_program_without_glyph_tables_is_reported() {
    let ok = truetype("/Encoding /WinAnsiEncoding", 32, sfnt(FULL, &[(3, 1)]));
    assert_eq!(count(ok, PdfALevel::A2b, ErrorCode::FontMissingTables), 0);
    let no_glyf = truetype(
        "/Encoding /WinAnsiEncoding",
        32,
        sfnt(&[b"cmap", b"head", b"hhea", b"hmtx", b"maxp"], &[(3, 1)]),
    );
    assert_eq!(count(no_glyf, PdfALevel::A2b, ErrorCode::FontMissingTables), 1);
    let not_sfnt = truetype("/Encoding /WinAnsiEncoding", 32, b"not a font".to_vec());
    assert_eq!(count(not_sfnt, PdfALevel::A1b, ErrorCode::FontMissingTables), 1);
}

#[test]
fn test_a_nonsymbolic_truetype_font_needs_a_permitted_encoding() {
    let ok = truetype("/Encoding /WinAnsiEncoding", 32, sfnt(FULL, &[(3, 1)]));
    assert_eq!(count(ok, PdfALevel::A2b, ErrorCode::FontInvalidEncoding), 0);
    let standard = truetype("/Encoding /StandardEncoding", 32, sfnt(FULL, &[(3, 1)]));
    assert_eq!(count(standard, PdfALevel::A2b, ErrorCode::FontInvalidEncoding), 1);
    let unlisted = truetype(
        "/Encoding << /BaseEncoding /WinAnsiEncoding /Differences [97 /notaglyphname] >>",
        32,
        sfnt(FULL, &[(3, 1)]),
    );
    assert_eq!(count(unlisted, PdfALevel::A2b, ErrorCode::FontInvalidEncoding), 1);
}

#[test]
fn test_a_symbolic_truetype_font_has_no_encoding_and_one_cmap_subtable() {
    let ok = truetype("", 4, sfnt(FULL, &[(3, 0)]));
    assert_eq!(count(ok, PdfALevel::A2b, ErrorCode::FontInvalidEncoding), 0);
    let with_encoding = truetype("/Encoding /WinAnsiEncoding", 4, sfnt(FULL, &[(3, 0)]));
    assert_eq!(count(with_encoding, PdfALevel::A2b, ErrorCode::FontInvalidEncoding), 1);
    let two = truetype("", 4, sfnt(FULL, &[(1, 0), (3, 1)]));
    assert_eq!(count(two, PdfALevel::A2b, ErrorCode::FontInvalidEncoding), 1);
}

/// A Type 0 font F1 with `/Encoding encoding`, over a CIDFontType2 (6).
fn type0(encoding: &str, extra: &[Vec<u8>]) -> Vec<u8> {
    let mut objects = vec![
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /T /Encoding {encoding} \
             /DescendantFonts [6 0 R] /ToUnicode 9 0 R >>"
        )
        .into_bytes(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /T /CIDToGIDMap /Identity \
          /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
          /FontDescriptor 7 0 R >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /T /Flags 4 /FontBBox [0 0 1 1] /ItalicAngle 0 \
          /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile2 8 0 R >>"
            .to_vec(),
        stream("", &sfnt(&[b"glyf", b"head", b"hhea", b"hmtx", b"loca", b"maxp"], &[])),
        stream("", b""),
    ];
    objects.extend(extra.iter().cloned());
    pdf("", "", "/Font << /F1 5 0 R >>", "BT /F1 12 Tf <0001> Tj ET", &objects)
}

#[test]
fn test_a_type0_font_names_a_predefined_cmap_or_embeds_a_consistent_one() {
    assert_eq!(
        count(type0("/Identity-H", &[]), PdfALevel::A2b, ErrorCode::FontInvalidEncoding),
        0
    );
    assert_eq!(
        count(type0("/Custom-H", &[]), PdfALevel::A2b, ErrorCode::FontInvalidEncoding),
        1
    );
    let cmap = |wmode: i64| {
        stream(
            &format!("/Type /CMap /CMapName /X /WMode {wmode}"),
            b"/CMapName /X def /WMode 0 def",
        )
    };
    assert_eq!(
        count(type0("10 0 R", &[cmap(0)]), PdfALevel::A2b, ErrorCode::FontInvalidEncoding),
        0
    );
    assert_eq!(
        count(type0("10 0 R", &[cmap(1)]), PdfALevel::A2b, ErrorCode::FontInvalidEncoding),
        1
    );
}

/// An ICC profile header: `space` data colour space, `class`, version `major`.
fn icc(class: &[u8; 4], space: &[u8; 4], major: u8, signature: &[u8; 4]) -> Vec<u8> {
    let mut d = vec![0u8; 132];
    d[0..4].copy_from_slice(&132u32.to_be_bytes());
    d[8] = major;
    d[12..16].copy_from_slice(class);
    d[16..20].copy_from_slice(space);
    d[36..40].copy_from_slice(signature);
    d
}

/// A page filling with ICCBased colour space CS0 of `n` components over
/// `profile`.
fn icc_page(n: i64, profile: Vec<u8>) -> Vec<u8> {
    pdf(
        "",
        "",
        "/ColorSpace << /CS0 [/ICCBased 5 0 R] >>",
        "/CS0 cs 0 0 1 sc 0 0 10 10 re f",
        &[stream(&format!("/N {n}"), &profile)],
    )
}

#[test]
fn test_an_icc_profile_must_be_valid_and_match_its_component_count() {
    let ok = icc_page(3, icc(b"mntr", b"RGB ", 2, b"acsp"));
    assert_eq!(count(ok, PdfALevel::A2b, ErrorCode::InvalidIccProfile), 0);
    let wrong_n = icc_page(4, icc(b"mntr", b"RGB ", 2, b"acsp"));
    assert_eq!(count(wrong_n, PdfALevel::A2b, ErrorCode::InvalidIccProfile), 1);
    let no_signature = icc_page(3, icc(b"mntr", b"RGB ", 2, b"none"));
    assert_eq!(count(no_signature, PdfALevel::A2b, ErrorCode::InvalidIccProfile), 1);
}

#[test]
fn test_an_output_intent_profile_is_a_printer_or_monitor_profile() {
    let doc = |class: &[u8; 4]| {
        pdf(
            "/OutputIntents [<< /Type /OutputIntent /S /GTS_PDFA1 /OutputConditionIdentifier (x) \
             /DestOutputProfile 5 0 R >>]",
            "",
            "",
            "0 0 10 10 re f",
            &[stream("/N 3", &icc(class, b"RGB ", 2, b"acsp"))],
        )
    };
    assert_eq!(count(doc(b"mntr"), PdfALevel::A2b, ErrorCode::InvalidIccProfile), 0);
    assert_eq!(count(doc(b"scnr"), PdfALevel::A2b, ErrorCode::InvalidIccProfile), 1);
}

#[test]
fn test_an_icc_profile_version_is_within_the_parts_limit() {
    let v = |major| icc_page(3, icc(b"mntr", b"RGB ", major, b"acsp"));
    assert_eq!(count(v(4), PdfALevel::A2b, ErrorCode::IccProfileVersionMismatch), 0);
    assert_eq!(count(v(5), PdfALevel::A2b, ErrorCode::IccProfileVersionMismatch), 1);
    assert_eq!(count(v(2), PdfALevel::A1b, ErrorCode::IccProfileVersionMismatch), 0);
    assert_eq!(count(v(4), PdfALevel::A1b, ErrorCode::IccProfileVersionMismatch), 1);
}

/// A page drawing image Im0 whose dictionary has `entries`.
fn image(entries: &str) -> Vec<u8> {
    pdf(
        "",
        "",
        "/XObject << /Im0 5 0 R >>",
        "q 10 0 0 10 0 0 cm /Im0 Do Q",
        &[stream(
            &format!("/Type /XObject /Subtype /Image /Width 1 /Height 1 {entries}"),
            &[0],
        )],
    )
}

#[test]
fn test_an_image_dictionary_is_checked() {
    let code = ErrorCode::InvalidImageColorSpace;
    assert_eq!(
        count(image("/ColorSpace /DeviceGray /BitsPerComponent 8"), PdfALevel::A2b, code),
        0
    );
    assert_eq!(
        count(image("/ColorSpace /DeviceGray /BitsPerComponent 3"), PdfALevel::A2b, code),
        1
    );
    assert_eq!(count(image("/BitsPerComponent 8"), PdfALevel::A2b, code), 1);
    assert_eq!(count(image("/ImageMask true /BitsPerComponent 1"), PdfALevel::A2b, code), 0);
    assert_eq!(
        count(
            image("/ImageMask true /ColorSpace /DeviceGray /BitsPerComponent 1"),
            PdfALevel::A2b,
            code
        ),
        1
    );
    assert_eq!(
        count(
            image("/ColorSpace /DeviceGray /BitsPerComponent 8 /Interpolate true"),
            PdfALevel::A2b,
            code
        ),
        1
    );
}

#[test]
fn test_a_media_action_is_reported_as_multimedia() {
    let open = |action: &str| pdf(&format!("/OpenAction {action}"), "", "", "", &[]);
    let code = ErrorCode::MultimediaNotAllowed;
    assert_eq!(count(open("[3 0 R /Fit]"), PdfALevel::A2b, code), 0);
    assert_eq!(count(open("<< /S /Sound /Sound 5 0 R >>"), PdfALevel::A2b, code), 1);
    assert_eq!(count(open("<< /S /Rendition /OP 0 >>"), PdfALevel::A2b, code), 1);
    // Chained through /Next.
    assert_eq!(
        count(
            open("<< /S /URI /URI (x) /Next << /S /Movie /T (m) >> >>"),
            PdfALevel::A1b,
            code
        ),
        1
    );
}

#[test]
fn test_actions_and_additional_actions_pdfa_forbids_are_reported() {
    let open = |action: &str| pdf(&format!("/OpenAction {action}"), "", "", "", &[]);
    let code = ErrorCode::InvalidAction;
    assert_eq!(count(open("<< /S /Named /N /NextPage >>"), PdfALevel::A2b, code), 0);
    assert_eq!(count(open("<< /S /Named /N /Print >>"), PdfALevel::A2b, code), 1);
    assert_eq!(count(open("<< /S /ResetForm >>"), PdfALevel::A1b, code), 1);
    assert_eq!(count(open("<< /S /SetOCGState /State [] >>"), PdfALevel::A2b, code), 1);
    let catalog_aa = pdf("/AA << /WC << /S /Named /N /NextPage >> >>", "", "", "", &[]);
    assert_eq!(count(catalog_aa, PdfALevel::A2b, code), 1);
    let page_aa = pdf("", "/AA << /O << /S /Named /N /NextPage >> >>", "", "", &[]);
    assert_eq!(count(page_aa, PdfALevel::A2b, code), 1);
}

/// A PDF/A-3 document embedding one file whose specification has `entries`
/// and is listed in the catalog's `/AF`.
fn embedded(entries: &str) -> Vec<u8> {
    pdf(
        "/Names << /EmbeddedFiles << /Names [(a.txt) 5 0 R] >> >> /AF [5 0 R]",
        "",
        "",
        "",
        &[
            format!("<< /Type /Filespec /F (a.txt) /UF (a.txt) /EF << /F 6 0 R >> {entries} >>")
                .into_bytes(),
            stream("/Type /EmbeddedFile /Subtype /text#2Fplain", b"a"),
        ],
    )
}

#[test]
fn test_a_pdfa3_embedded_file_states_its_relationship() {
    let code = ErrorCode::MissingAfRelationship;
    assert_eq!(count(embedded("/AFRelationship /Data"), PdfALevel::A3b, code), 0);
    assert_eq!(count(embedded(""), PdfALevel::A3b, code), 1);
    // Any name states a relationship; ISO 19005-3 does not restrict it.
    assert_eq!(count(embedded("/AFRelationship /Unspecified"), PdfALevel::A3b, code), 0);
    assert_eq!(count(embedded("/AFRelationship (Data)"), PdfALevel::A3b, code), 1);
}

/// A page drawing form XObject Fm0 whose dictionary has `entries`.
fn form(entries: &str, content: &str) -> Vec<u8> {
    pdf(
        "",
        "",
        "/XObject << /Fm0 5 0 R >>",
        &format!("/Fm0 Do {content}"),
        &[stream(&format!("/Type /XObject {entries}"), b"")],
    )
}

#[test]
fn test_postscript_in_an_xobject_or_a_content_stream_is_reported() {
    let code = ErrorCode::PostScriptNotAllowed;
    assert_eq!(count(form("/Subtype /Form /BBox [0 0 1 1]", ""), PdfALevel::A2b, code), 0);
    assert_eq!(
        count(form("/Subtype /Form /BBox [0 0 1 1] /Subtype2 /PS", ""), PdfALevel::A2b, code),
        1
    );
    assert_eq!(count(form("/Subtype /PS", ""), PdfALevel::A1b, code), 1);
    assert_eq!(count(form("/Subtype /Form /BBox [0 0 1 1]", "(x) PS"), PdfALevel::A2b, code), 1);
}

#[test]
fn test_a_reference_xobject_is_reported() {
    let code = ErrorCode::ReferenceXObjectNotAllowed;
    assert_eq!(count(form("/Subtype /Form /BBox [0 0 1 1]", ""), PdfALevel::A2b, code), 0);
    assert_eq!(
        count(
            form("/Subtype /Form /BBox [0 0 1 1] /Ref << /F (other.pdf) /Page 0 >>", ""),
            PdfALevel::A2b,
            code
        ),
        1
    );
}

#[test]
fn test_the_pdfa_validator_checks_every_rule_it_declares() {
    assert!(PDFA_UNCHECKED_RULES.is_empty(), "{PDFA_UNCHECKED_RULES:?}");
    // What it still does not check are clauses of the standard, named by
    // clause, never a declared rule.
    for level in [PdfALevel::A1b, PdfALevel::A2b, PdfALevel::A3b] {
        let unchecked = PdfAValidator::unchecked_rules(level);
        assert!(!unchecked.is_empty());
        assert!(unchecked.iter().all(|c| c.starts_with("ISO 19005-")), "{unchecked:?}");
    }
}

#[test]
fn test_an_xobject_no_content_draws_is_not_judged() {
    // A form carrying PostScript that sits in the resources but is never
    // painted with Do draws nothing; conforming validators pass it.
    let unused = pdf(
        "",
        "",
        "/XObject << /Fm0 5 0 R >>",
        "0 0 1 1 re f",
        &[stream(
            "/Type /XObject /Subtype /Form /BBox [0 0 1 1] /Subtype2 /PS",
            b"",
        )],
    );
    assert_eq!(count(unused, PdfALevel::A2b, ErrorCode::PostScriptNotAllowed), 0);
}

/// JPEG 2000 data: a JP2 header with `nc` components of `bpc` bits less one
/// and colour boxes `colr` of (METH, APPROX, EnumCS).
fn jp2(nc: u16, bpc: u8, colr: &[(u8, u8, u32)]) -> Vec<u8> {
    let mut boxes = Vec::new();
    let mut ihdr = vec![0, 0, 0, 22];
    ihdr.extend_from_slice(b"ihdr");
    ihdr.extend_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1]);
    ihdr.extend_from_slice(&nc.to_be_bytes());
    ihdr.extend_from_slice(&[bpc, 7, 0, 0]);
    boxes.extend(ihdr);
    for (meth, approx, cs) in colr {
        boxes.extend_from_slice(&[0, 0, 0, 15]);
        boxes.extend_from_slice(b"colr");
        boxes.extend_from_slice(&[*meth, 0, *approx]);
        boxes.extend_from_slice(&cs.to_be_bytes());
    }
    let mut out = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
    out.extend_from_slice(&((8 + boxes.len()) as u32).to_be_bytes());
    out.extend_from_slice(b"jp2h");
    out.extend(boxes);
    out
}

fn jpx_image(data: Vec<u8>) -> Vec<u8> {
    pdf(
        "",
        "",
        "/XObject << /Im0 5 0 R >>",
        "q 10 0 0 10 0 0 cm /Im0 Do Q",
        &[stream(
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /Filter /JPXDecode",
            &data,
        )],
    )
}

#[test]
fn test_jpeg2000_colour_data_is_checked() {
    let code = ErrorCode::InvalidImageColorSpace;
    let srgb = (1, 0, 16);
    assert_eq!(count(jpx_image(jp2(3, 7, &[srgb])), PdfALevel::A2b, code), 0);
    assert_eq!(count(jpx_image(jp2(2, 7, &[srgb])), PdfALevel::A2b, code), 1, "two channels");
    assert_eq!(count(jpx_image(jp2(3, 40, &[srgb])), PdfALevel::A2b, code), 1, "41-bit depth");
    assert_eq!(
        count(jpx_image(jp2(3, 7, &[srgb, (1, 0, 17)])), PdfALevel::A2b, code),
        1,
        "no APPROX 1"
    );
    assert_eq!(count(jpx_image(jp2(3, 7, &[(4, 0, 0)])), PdfALevel::A2b, code), 1, "method 4");
    assert_eq!(count(jpx_image(jp2(3, 7, &[(1, 0, 19)])), PdfALevel::A2b, code), 1, "CIEJab");
}

#[test]
fn test_an_inline_image_is_checked_like_an_image_xobject() {
    let inline = |entries: &str| {
        pdf("", "", "", &format!("BI /W 1 /H 1 /CS /G /BPC 8 {entries} ID A EI"), &[])
    };
    let code = ErrorCode::InvalidImageColorSpace;
    assert_eq!(count(inline(""), PdfALevel::A2b, code), 0);
    assert_eq!(count(inline("/I true"), PdfALevel::A2b, code), 1);
}

#[test]
fn test_an_embedded_cmap_building_on_an_undefined_cmap_is_reported() {
    let cmap = |used: &str| {
        stream(&format!("/Type /CMap /CMapName /X /UseCMap /{used}"), b"/CMapName /X def")
    };
    let code = ErrorCode::FontInvalidEncoding;
    assert_eq!(count(type0("10 0 R", &[cmap("Identity-H")]), PdfALevel::A2b, code), 0);
    assert_eq!(count(type0("10 0 R", &[cmap("Custom-H")]), PdfALevel::A2b, code), 1);
}

#[test]
fn test_output_intents_naming_different_profiles_are_reported() {
    let intent = |n: u32| {
        format!(
            "<< /Type /OutputIntent /S /GTS_PDFA1 /OutputConditionIdentifier (x) \
             /DestOutputProfile {n} 0 R >>"
        )
    };
    let doc = |second: u32| {
        pdf(
            &format!("/OutputIntents [{} {}]", intent(5), intent(second)),
            "",
            "",
            "",
            &[
                stream("/N 3", &icc(b"mntr", b"RGB ", 2, b"acsp")),
                stream("/N 3", &icc(b"mntr", b"RGB ", 2, b"acsp")),
            ],
        )
    };
    assert_eq!(count(doc(5), PdfALevel::A2b, ErrorCode::InvalidIccProfile), 0);
    assert_eq!(count(doc(6), PdfALevel::A2b, ErrorCode::InvalidIccProfile), 1);
}

#[test]
fn test_a_launch_action_outside_an_annotation_is_reported() {
    let open = |action: &str| pdf(&format!("/OpenAction {action}"), "", "", "", &[]);
    let code = ErrorCode::LaunchActionNotAllowed;
    assert_eq!(count(open("<< /S /Named /N /NextPage >>"), PdfALevel::A2b, code), 0);
    assert_eq!(count(open("<< /S /Launch /F (x.exe) >>"), PdfALevel::A2b, code), 1);
}

#[test]
fn test_a_launch_action_chained_after_an_annotations_action_is_reported() {
    let annotated = |action: &str| {
        pdf(
            "",
            &format!(
                "/Annots [<< /Type /Annot /Subtype /Link /Rect [0 0 5 5] /F 4 /A {action} >>]"
            ),
            "",
            "",
            &[],
        )
    };
    let code = ErrorCode::LaunchActionNotAllowed;
    assert_eq!(count(annotated("<< /S /URI /URI (x) >>"), PdfALevel::A2b, code), 0);
    assert_eq!(
        count(
            annotated("<< /S /URI /URI (x) /Next << /S /Launch /F (a) >> >>"),
            PdfALevel::A2b,
            code
        ),
        1
    );
    assert_eq!(count(annotated("<< /S /Launch /F (a) >>"), PdfALevel::A2b, code), 1);
}

#[test]
fn test_an_image_drawn_by_a_form_that_uses_the_pages_resources_is_checked() {
    let doc = |entries: &str| {
        pdf(
            "",
            "",
            "/XObject << /Fm1 5 0 R /Im1 6 0 R >>",
            "/Fm1 Do",
            &[
                stream("/Type /XObject /Subtype /Form /BBox [0 0 1 1]", b"/Im1 Do"),
                stream(
                    &format!(
                        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
                         /BitsPerComponent 8 {entries}"
                    ),
                    &[0],
                ),
            ],
        )
    };
    let code = ErrorCode::InvalidImageColorSpace;
    assert_eq!(count(doc(""), PdfALevel::A2b, code), 0);
    assert_eq!(count(doc("/Interpolate true"), PdfALevel::A2b, code), 1);
}

#[test]
fn test_a_cidfont_program_needs_only_its_glyph_tables() {
    let doc = |tags: &[&[u8; 4]]| {
        pdf(
            "",
            "",
            "/Font << /F1 5 0 R >>",
            "BT /F1 12 Tf <0001> Tj ET",
            &[
                b"<< /Type /Font /Subtype /Type0 /BaseFont /T /Encoding /Identity-H \
                  /DescendantFonts [6 0 R] >>"
                    .to_vec(),
                b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /T /CIDToGIDMap /Identity \
                  /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                  /FontDescriptor 7 0 R >>"
                    .to_vec(),
                b"<< /Type /FontDescriptor /FontName /T /Flags 4 /FontBBox [0 0 1 1] /ItalicAngle 0 \
                  /Ascent 1 /Descent 0 /CapHeight 1 /StemV 1 /FontFile2 8 0 R >>"
                    .to_vec(),
                stream("", &sfnt(tags, &[])),
            ],
        )
    };
    let code = ErrorCode::FontMissingTables;
    assert_eq!(count(doc(&[b"glyf", b"head", b"loca", b"maxp"]), PdfALevel::A2b, code), 0);
    assert_eq!(count(doc(&[b"head", b"loca", b"maxp"]), PdfALevel::A2b, code), 1);
}

#[test]
fn test_jpeg2000_data_without_a_readable_header_leaves_the_rule_unchecked() {
    // A bare codestream: no JP2 boxes to read the colour data from.
    let doc = PdfDocument::from_bytes(jpx_image(b"\xff\x4f\xff\x51\0\0".to_vec())).unwrap();
    let result = PdfAValidator::new().validate(&doc, PdfALevel::A2b).unwrap();
    assert!(result
        .unchecked_rules
        .iter()
        .any(|r| r == "InvalidImageColorSpace"));
    assert!(!result.is_compliant);
}

#[test]
fn test_an_icc_profile_that_cannot_be_read_is_not_passed() {
    let doc = pdf(
        "",
        "",
        "/ColorSpace << /CS0 [/ICCBased 9 0 R] >>",
        "/CS0 cs 0 0 1 sc 0 0 10 10 re f",
        &[],
    );
    assert!(count(doc, PdfALevel::A2b, ErrorCode::UnreadableContent) >= 1);
}
