//! Drawing text does each piece of font work once, not once per glyph shown
//! or per run: a font program is parsed once, a glyph's outline is built once, a face
//! and its shaper are made once, no glyph allocates its text, and text that
//! paints nothing is not rasterised. Counted with the library's deterministic
//! work counts, never with time.

#![cfg(all(feature = "rendering", feature = "test-support"))]

mod common;

use pdf_oxide::fonts::type1_program::synth::{build_pfa, num};
use pdf_oxide::rendering::{render_page, render_page_region, RenderOptions};
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");
const MONO: &[u8] = include_bytes!("fixtures/fonts/DejaVuSansMono.ttf");

/// A document of one letter-size page per entry of `contents`, sharing the
/// page resources `resources`, with `extra` objects (numbered from 10).
fn document(contents: &[String], resources: &str, extra: Vec<(u32, Vec<u8>)>) -> PdfDocument {
    let first_page = extra.iter().map(|(id, _)| *id).max().unwrap_or(9) + 1;
    let page_id = |k: u32| first_page + 2 * k;
    let pages = contents.len() as u32;
    let kids: Vec<String> = (0..pages).map(|k| format!("{} 0 R", page_id(k))).collect();
    let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (
            2,
            0,
            format!("<< /Type /Pages /Kids [{}] /Count {pages} >>", kids.join(" ")).into_bytes(),
        ),
    ];
    for (k, content) in contents.iter().enumerate() {
        let k = k as u32;
        objects.push((
            page_id(k),
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources {resources} \
                 /Contents {} 0 R >>",
                page_id(k) + 1
            )
            .into_bytes(),
        ));
        objects.push((page_id(k) + 1, 0, common::stream_body("", content.as_bytes())));
    }
    for (id, body) in extra {
        assert!(
            objects.iter().all(|(taken, _, _)| *taken != id),
            "object {id} is numbered twice"
        );
        objects.push((id, 0, body));
    }
    PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
}

fn raw() -> RenderOptions {
    RenderOptions::with_dpi(72).as_raw()
}

/// The work of kind `w` rendering `pages` of `doc` on this thread does, and
/// the last page's pixels.
fn work_of_renders(doc: &PdfDocument, pages: &[usize], w: Work) -> (usize, Vec<u8>) {
    let (counts, last) = works_of_renders(doc, pages, &[w]);
    (counts[0], last)
}

/// The work of each kind in `ws` that one rendering of `pages` does, and the
/// last page's pixels. One rendering for every kind: what a font keeps from
/// the first rendering would make a second one's counts zero.
fn works_of_renders(doc: &PdfDocument, pages: &[usize], ws: &[Work]) -> (Vec<usize>, Vec<u8>) {
    work::reset();
    let mut last = Vec::new();
    for &p in pages {
        last = render_page(doc, p, &raw()).expect("render").data;
    }
    (ws.iter().map(|&w| work::count(w)).collect(), last)
}

/// Whether the page has any pixel that is not white.
fn has_ink(pixels: &[u8]) -> bool {
    pixels.iter().any(|&b| b != 255)
}

/// A rectangle charstring: hsbw, then the four sides.
fn rect_charstring(width: i32, x0: i32, w: i32, h: i32) -> Vec<u8> {
    let mut cs = Vec::new();
    cs.extend(num(0));
    cs.extend(num(width));
    cs.push(13); // hsbw
    cs.extend(num(x0));
    cs.extend(num(0));
    cs.push(21); // rmoveto
    cs.extend(num(w));
    cs.push(6); // hlineto
    cs.extend(num(h));
    cs.push(7); // vlineto
    cs.extend(num(-w));
    cs.push(6); // hlineto
    cs.push(9); // closepath
    cs.push(14); // endchar
    cs
}

/// A Type 1 font (objects 10–12) whose program draws `a` as a square and `b`
/// as a bar, with `extra_glyphs` more glyphs `g0`… at codes from 33.
fn type1_font(extra_glyphs: usize, to_unicode: Option<u32>) -> Vec<(u32, Vec<u8>)> {
    let mut glyphs: Vec<(String, Vec<u8>)> = vec![
        ("a".to_string(), rect_charstring(600, 50, 500, 500)),
        ("b".to_string(), rect_charstring(600, 50, 150, 600)),
    ];
    let mut encoding: Vec<(u8, String)> = vec![(97, "a".to_string()), (98, "b".to_string())];
    for k in 0..extra_glyphs {
        glyphs.push((format!("g{k}"), rect_charstring(600, 50 + k as i32, 400, 400)));
        encoding.push((33 + k as u8, format!("g{k}")));
    }
    let glyphs_ref: Vec<(&str, Vec<u8>)> = glyphs
        .iter()
        .map(|(n, c)| (n.as_str(), c.clone()))
        .collect();
    let encoding_ref: Vec<(u8, &str)> = encoding.iter().map(|(c, n)| (*c, n.as_str())).collect();
    let program = build_pfa(&glyphs_ref, &encoding_ref);
    let clear_len = program
        .windows(5)
        .position(|w| w == b"eexec")
        .map_or(0, |p| p + 6);
    let mut program_obj = format!(
        "<< /Length {} /Length1 {clear_len} /Length2 {} /Length3 0 >>\nstream\n",
        program.len(),
        program.len() - clear_len
    )
    .into_bytes();
    program_obj.extend_from_slice(&program);
    program_obj.extend_from_slice(b"\nendstream");
    let to_unicode_entry = if to_unicode.is_some() {
        " /ToUnicode 13 0 R"
    } else {
        ""
    };
    let mut objects = vec![
        (
            10,
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+TestFont \
                 /FontDescriptor 11 0 R{to_unicode_entry} >>"
            )
            .into_bytes(),
        ),
        (
            11,
            b"<< /Type /FontDescriptor /FontName /ABCDEF+TestFont /Flags 4 \
              /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
              /CapHeight 700 /StemV 80 /FontFile 12 0 R >>"
                .to_vec(),
        ),
        (12, program_obj),
    ];
    if let Some(first) = to_unicode {
        let mut cmap = String::from(
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
             /CMapName /TestPrivate def 1 begincodespacerange <00> <FF> endcodespacerange\n",
        );
        cmap.push_str(&format!("{extra_glyphs} beginbfchar\n"));
        for k in 0..extra_glyphs {
            cmap.push_str(&format!("<{:02X}> <{:04X}>\n", 33 + k, first + k as u32));
        }
        cmap.push_str("endbfchar endcmap CMapName currentdict /CMap defineresource pop end end");
        objects.push((13, common::stream_body("", cmap.as_bytes())));
    }
    objects
}

/// An embedded simple TrueType font (objects 20–22) with WinAnsi codes. Its
/// name carries a subset tag, so the font is this document's own and never
/// one a process-wide cache shares between tests.
fn truetype_font() -> Vec<(u32, Vec<u8>)> {
    vec![
        (
            20,
            b"<< /Type /Font /Subtype /TrueType /BaseFont /AAAAAA+DejaVuSans \
              /Encoding /WinAnsiEncoding /FontDescriptor 21 0 R >>"
                .to_vec(),
        ),
        (
            21,
            b"<< /Type /FontDescriptor /FontName /AAAAAA+DejaVuSans /Flags 32 \
              /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
              /CapHeight 729 /StemV 80 /FontFile2 22 0 R >>"
                .to_vec(),
        ),
        (22, common::stream_body(&format!("/Length1 {}", DEJAVU.len()), DEJAVU)),
    ]
}

/// An embedded Identity-H CIDFontType2 font (objects 30–33), subset-tagged.
fn cid_font() -> Vec<(u32, Vec<u8>)> {
    vec![
        (
            30,
            b"<< /Type /Font /Subtype /Type0 /BaseFont /BBBBBB+DejaVuSans /Encoding /Identity-H \
              /DescendantFonts [31 0 R] >>"
                .to_vec(),
        ),
        (
            31,
            b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /BBBBBB+DejaVuSans \
              /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
              /FontDescriptor 32 0 R /CIDToGIDMap /Identity /DW 600 >>"
                .to_vec(),
        ),
        (
            32,
            b"<< /Type /FontDescriptor /FontName /BBBBBB+DejaVuSans /Flags 32 \
              /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
              /CapHeight 729 /StemV 80 /FontFile2 33 0 R >>"
                .to_vec(),
        ),
        (33, common::stream_body(&format!("/Length1 {}", DEJAVU.len()), DEJAVU)),
    ]
}

/// `runs` text runs of `text` in font `font` at 12 pt, one per line.
fn runs(font: &str, text: &str, runs: usize) -> String {
    (0..runs)
        .map(|k| format!("BT /{font} 12 Tf 40 {} Td {text} Tj ET\n", 760 - 12 * (k % 60)))
        .collect()
}

#[test]
fn test_a_type1_program_is_parsed_once_for_the_pages_that_use_it() {
    let page = runs("F1", "(abab)", 3);
    let doc = document(&[page.clone(), page], "<< /Font << /F1 10 0 R >> >>", type1_font(0, None));
    let (parses, _) = work_of_renders(&doc, &[0, 1], Work::Type1ProgramParses);
    assert_eq!(parses, 1, "one Type 1 program drawn on two pages was parsed {parses} times");
}

#[test]
fn test_a_type1_glyph_outline_is_built_once_however_often_it_is_shown() {
    let content =
        format!("{}{}", runs("F1", &format!("({})", "a".repeat(100)), 10), runs("F1", "(b)", 1));
    let doc = document(&[content], "<< /Font << /F1 10 0 R >> >>", type1_font(0, None));
    let (built, image) = work_of_renders(&doc, &[0], Work::GlyphOutlinesBuilt);
    assert!(has_ink(&image), "the Type 1 glyphs were drawn");
    assert_eq!(built, 2, "two Type 1 glyphs shown 1,001 times had {built} outlines built");
}

#[test]
fn test_an_embedded_truetype_face_and_its_shaper_are_made_once_for_its_runs() {
    let page = runs("F2", "(Hello)", 25);
    let doc = document(&[page.clone(), page], "<< /Font << /F2 20 0 R >> >>", truetype_font());
    let (counts, image) = works_of_renders(
        &doc,
        &[0, 1],
        &[
            Work::RenderFaceParses,
            Work::ShaperFontsBuilt,
            Work::GlyphOutlinesBuilt,
        ],
    );
    let [faces, shapers, outlines] = counts[..] else {
        unreachable!()
    };
    assert!(has_ink(&image), "the embedded face was drawn");
    assert_eq!(faces, 1, "one embedded face drawn in 50 runs was parsed {faces} times");
    assert_eq!(shapers, 1, "one embedded face drawn in 50 runs built {shapers} shaper fonts");
    assert_eq!(outlines, 4, "four distinct glyphs in 50 runs had {outlines} outlines built");
}

/// Choosing the lookups to shape a script with takes longer than shaping a
/// line of it, and every run did it again.
#[test]
fn test_the_runs_of_an_embedded_face_are_shaped_with_one_plan() {
    let page = runs("F2", "(Hello)", 25);
    let doc = document(&[page.clone(), page], "<< /Font << /F2 20 0 R >> >>", truetype_font());
    let (plans, image) = work_of_renders(&doc, &[0, 1], Work::ShapePlansBuilt);
    assert!(has_ink(&image), "the embedded face was drawn");
    assert_eq!(plans, 1, "50 runs of one script made {plans} shaping plans");
}

/// A region of a page is drawn from the whole page's content, and the glyphs
/// that are not in it are not rasterised. The region's pixels are those the
/// page has there.
#[test]
fn test_a_region_fills_only_the_glyphs_that_reach_it() {
    // Lines 12 points apart, the first at 760; the region holds the third.
    let content = runs("F2", "(HHHHH)", 40);
    let doc = document(&[content], "<< /Font << /F2 20 0 R >> >>", truetype_font());
    work::reset();
    let region = render_page_region(&doc, 0, (0.0, 736.0, 612.0, 8.0), &raw()).expect("region");
    assert_eq!(work::count(Work::GlyphFills), 5, "glyphs filled for one line of five");

    let page = render_page(&doc, 0, &raw()).expect("page");
    let row = 4 * page.width as usize;
    let top = (792 - 744) * row;
    assert_eq!((region.width, region.height), (612, 8));
    assert!(region.data == page.data[top..top + 8 * row], "the region is a part of the page");
}

#[test]
fn test_an_embedded_cid_face_is_parsed_once_and_each_glyph_outlined_once() {
    let page = runs("F3", "<0024002500260027>", 25);
    let doc = document(&[page.clone(), page], "<< /Font << /F3 30 0 R >> >>", cid_font());
    let (counts, image) =
        works_of_renders(&doc, &[0, 1], &[Work::RenderFaceParses, Work::GlyphOutlinesBuilt]);
    let [faces, outlines] = counts[..] else {
        unreachable!()
    };
    assert!(has_ink(&image), "the embedded CID face was drawn");
    assert_eq!(faces, 1, "one embedded CID face drawn in 50 runs was parsed {faces} times");
    assert_eq!(outlines, 4, "four distinct CID glyphs in 50 runs had {outlines} outlines built");
}

#[test]
fn test_cid_glyphs_are_drawn_without_making_a_string_of_their_text() {
    let glyphs: String = (0..100)
        .map(|k| format!("{:04X}", 0x24 + (k % 26)))
        .collect();
    let content = runs("F3", &format!("<{glyphs}>"), 10);
    let doc = document(&[content], "<< /Font << /F3 30 0 R >> >>", cid_font());
    let (strings, image) = work_of_renders(&doc, &[0], Work::GlyphTextStrings);
    assert!(has_ink(&image), "the CID glyphs were drawn");
    assert_eq!(strings, 0, "1,000 CID glyphs drawn made {strings} strings of their text");
}

#[test]
fn test_a_page_draws_the_same_whatever_page_was_drawn_before_it() {
    // Two fonts of one base name, each on its own page and each with its own
    // program: a monospaced TrueType font on the first, a proportional Identity-H
    // font on the second. Drawing the first page before the second must leave the
    // second as it is drawn alone: no font takes anything from a font another page
    // loaded.
    let build = || {
        let mut objects: Vec<(u32, u16, Vec<u8>)> = vec![
            (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
            (2, 0, b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>".to_vec()),
            (
                3,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                  /Resources << /Font << /F2 20 0 R >> >> /Contents 4 0 R >>"
                    .to_vec(),
            ),
            (4, 0, common::stream_body("", runs("F2", "(first page)", 3).as_bytes())),
            (
                5,
                0,
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                  /Resources << /Font << /F4 40 0 R >> >> /Contents 6 0 R >>"
                    .to_vec(),
            ),
            (6, 0, common::stream_body("", runs("F4", "<002400250026>", 3).as_bytes())),
            (
                40,
                0,
                b"<< /Type /Font /Subtype /Type0 /BaseFont /AAAAAA+DejaVuSans \
                  /Encoding /Identity-H /DescendantFonts [42 0 R] >>"
                    .to_vec(),
            ),
            (
                42,
                0,
                b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /AAAAAA+DejaVuSans \
                  /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                  /FontDescriptor 43 0 R /CIDToGIDMap /Identity /DW 600 >>"
                    .to_vec(),
            ),
            (
                43,
                0,
                b"<< /Type /FontDescriptor /FontName /AAAAAA+DejaVuSans /Flags 32 \
                  /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
                  /CapHeight 729 /StemV 80 /FontFile2 44 0 R >>"
                    .to_vec(),
            ),
            (44, 0, common::stream_body(&format!("/Length1 {}", DEJAVU.len()), DEJAVU)),
        ];
        // The first page's program is a monospaced face under the second
        // page's base name: a face, cmap or glyph carried from one page to
        // the other would draw the second page in different glyphs than its
        // own substitute does.
        objects.extend([
            (
                20,
                0,
                b"<< /Type /Font /Subtype /TrueType /BaseFont /AAAAAA+DejaVuSans \
                  /Encoding /WinAnsiEncoding /FontDescriptor 21 0 R >>"
                    .to_vec(),
            ),
            (
                21,
                0,
                b"<< /Type /FontDescriptor /FontName /AAAAAA+DejaVuSans /Flags 32 \
                  /FontBBox [-558 -375 718 1028] /ItalicAngle 0 /Ascent 928 /Descent -236 \
                  /CapHeight 729 /StemV 80 /FontFile2 22 0 R >>"
                    .to_vec(),
            ),
            (22, 0, common::stream_body(&format!("/Length1 {}", MONO.len()), MONO)),
        ]);
        PdfDocument::from_bytes(common::build_pdf_from_objects(&objects)).expect("open")
    };
    let alone = render_page(&build(), 1, &raw()).expect("render").data;
    assert!(has_ink(&alone), "the second page draws its text");
    let doc = build();
    render_page(&doc, 0, &raw()).expect("render");
    let after = render_page(&doc, 1, &raw()).expect("render").data;
    assert!(alone == after, "the second page changed when the first was drawn before it");
}

#[test]
fn test_fill_and_stroke_text_under_transparency_makes_no_page_buffer_per_glyph() {
    let resources = "<< /Font << /F2 20 0 R >> /ExtGState << /GS0 51 0 R >> >>";
    let mut extra = truetype_font();
    // Text knockout off, so each glyph is drawn on the page itself.
    extra.push((51, b"<< /Type /ExtGState /ca 0.5 /CA 0.5 /TK false >>".to_vec()));
    let content: String = (0..10)
        .map(|k| {
            format!(
                "/GS0 gs 2 Tr 1 0 0 rg 0 0 1 RG BT /F2 12 Tf 20 {} Td (ABCDEFGHIJABCDEFGHIJABCDEFGHIJ) Tj ET\n",
                760 - 14 * k
            )
        })
        .collect();
    let doc = document(&[content], resources, extra);
    let (buffers, image) = work_of_renders(&doc, &[0], Work::GlyphPageBuffers);
    assert!(has_ink(&image), "the fill-and-stroke glyphs were drawn");
    assert_eq!(
        buffers, 1,
        "300 fill-and-stroke glyphs under transparency made {buffers} page buffers"
    );
}

#[test]
fn test_invisible_text_is_not_rasterised() {
    let resources = "<< /Font << /F5 50 0 R >> >>";
    let extra = vec![(50, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec())];
    let line = "ABCDEFGHIJ".repeat(10);
    let content: String = (0..20)
        .map(|k| format!("3 Tr BT /F5 10 Tf 20 {} Td ({line}) Tj ET\n", 760 - 12 * k))
        .collect();
    let doc = document(&[content], resources, extra);
    let (fills, image) = work_of_renders(&doc, &[0], Work::GlyphFills);
    assert_eq!(fills, 0, "2,000 invisible glyphs were filled {fills} times");
    assert!(image.iter().all(|&b| b == 255), "invisible text left ink on the page");
}

/// The private-use code points the Adobe Glyph List gives these glyph
/// names (bracket and brace pieces, sans and serif symbols).
const NAMED_PRIVATE_USE: [(&str, u32); 20] = [
    ("radicalex", 0xF8E5),
    ("arrowvertex", 0xF8E6),
    ("arrowhorizex", 0xF8E7),
    ("registersans", 0xF8E8),
    ("copyrightsans", 0xF8E9),
    ("trademarksans", 0xF8EA),
    ("parenlefttp", 0xF8EB),
    ("parenleftex", 0xF8EC),
    ("parenleftbt", 0xF8ED),
    ("bracketlefttp", 0xF8EE),
    ("bracketleftex", 0xF8EF),
    ("bracketleftbt", 0xF8F0),
    ("bracelefttp", 0xF8F1),
    ("braceleftmid", 0xF8F2),
    ("braceleftbt", 0xF8F3),
    ("braceex", 0xF8F4),
    ("integralex", 0xF8F5),
    ("parenrighttp", 0xF8F6),
    ("parenrightex", 0xF8F7),
    ("parenrightbt", 0xF8F8),
];

#[test]
fn test_extracting_text_parses_a_type1_program_once_for_its_codes() {
    // 20 glyphs whose ToUnicode maps them to the private-use code points their
    // names stand for, so extraction asks the program for each code's glyph
    // name to recover the character.
    let glyphs: Vec<(&str, Vec<u8>)> = NAMED_PRIVATE_USE
        .iter()
        .map(|(name, _)| (*name, rect_charstring(600, 50, 400, 400)))
        .collect();
    let encoding: Vec<(u8, &str)> = NAMED_PRIVATE_USE
        .iter()
        .enumerate()
        .map(|(k, (name, _))| (33 + k as u8, *name))
        .collect();
    let program = build_pfa(&glyphs, &encoding);
    let clear_len = program
        .windows(5)
        .position(|w| w == b"eexec")
        .map_or(0, |p| p + 6);
    let mut program_obj = format!(
        "<< /Length {} /Length1 {clear_len} /Length2 {} /Length3 0 >>\nstream\n",
        program.len(),
        program.len() - clear_len
    )
    .into_bytes();
    program_obj.extend_from_slice(&program);
    program_obj.extend_from_slice(b"\nendstream");
    let mut cmap = String::from(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
         /CMapName /TestPrivate def 1 begincodespacerange <00> <FF> endcodespacerange\n",
    );
    cmap.push_str(&format!("{} beginbfchar\n", NAMED_PRIVATE_USE.len()));
    for (k, (_, cp)) in NAMED_PRIVATE_USE.iter().enumerate() {
        cmap.push_str(&format!("<{:02X}> <{cp:04X}>\n", 33 + k));
    }
    cmap.push_str("endbfchar endcmap CMapName currentdict /CMap defineresource pop end end");
    let extra = vec![
        (
            10,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+TestFont \
              /FontDescriptor 11 0 R /ToUnicode 13 0 R >>"
                .to_vec(),
        ),
        (
            11,
            b"<< /Type /FontDescriptor /FontName /ABCDEF+TestFont /Flags 4 \
              /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
              /CapHeight 700 /StemV 80 /FontFile 12 0 R >>"
                .to_vec(),
        ),
        (12, program_obj),
        (13, common::stream_body("", cmap.as_bytes())),
    ];
    let codes: String = (0..NAMED_PRIVATE_USE.len())
        .map(|k| format!("{:02X}", 33 + k))
        .collect();
    let content = format!("BT /F1 12 Tf 40 700 Td <{codes}> Tj ET");
    let doc = document(&[content], "<< /Font << /F1 10 0 R >> >>", extra);
    work::reset();
    let text = doc.extract_text(0).expect("text");
    let parses = work::count(Work::Type1ProgramParses);
    assert!(
        text.contains('\u{23AA}'),
        "the brace piece is recovered from its glyph name: {text:?}"
    );
    assert!(
        parses <= 1,
        "extracting 20 codes of one Type 1 font parsed its program {parses} times"
    );
}
