//! A TrueType subset whose program has no `cmap` is read through its own
//! program, never through the `cmap` of another subset of the same family.
//!
//! Input: one page with two Type0 Identity-H fonts, both CIDFontType2 with
//! an embedded TrueType program and no `/ToUnicode`, subsets of one family:
//! `ABCDEF+Sample` and `GHIJKL+Sample`. The first program's (3,1) `cmap`
//! maps `a`, `b`, `c` to glyphs 1, 2, 3. The second program has no `cmap`
//! subtable; its `post` table names glyphs 1, 2, 3 `x`, `y`, `z`. The page
//! shows glyph 1 in the first font and glyphs 1, 2, 3 in the second.
//!
//! Expected: the second font's text is `xyz`, from its own glyph names, and
//! never `abc`; and a subset that embeds no program at all is not read
//! through the other's `cmap` either. Two fonts of one tagged name are one
//! subset (a producer may embed it both as a simple and as a composite
//! font), so there the `cmap` does describe the glyphs. ISO 32000-1:2008 §9.6.4: a subset is its own font, with its
//! own glyph numbering, and §9.10.2 reads a font's codes through that font's
//! own resources. Glyph 3 of one subset says nothing about glyph 3 of
//! another; reading it through the other's `cmap` produces plausible but
//! wrong letters.

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::PdfDocument;
use truetype::{Glyph, Subtable};

/// A page with `/F1` = `ABCDEF+Sample` (program `donor`) showing `<0001>`
/// and `/F2` = `GHIJKL+Sample` (program `own`) showing `<000100020003>`,
/// on separate lines.
fn page(donor: &[u8], own: &[u8]) -> Vec<u8> {
    page_with(donor, own, true)
}

/// [`page`], with `/F2`'s program embedded only when `own_embedded`.
fn page_with(donor: &[u8], own: &[u8], own_embedded: bool) -> Vec<u8> {
    page_tagged(donor, own, own_embedded, "GHIJKL")
}

/// [`page_with`], with `/F2` tagged `tag`.
fn page_tagged(donor: &[u8], own: &[u8], own_embedded: bool, tag: &str) -> Vec<u8> {
    let content = "BT /F1 24 Tf 72 700 Td <0001> Tj ET\n\
                   BT /F2 24 Tf 72 600 Td <000100020003> Tj ET";
    let type0 = |tag: &str, descendant: usize| {
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /{tag}+Sample /Encoding /Identity-H \
             /DescendantFonts [{descendant} 0 R] >>"
        )
        .into_bytes()
    };
    let cidfont = |tag: &str, descriptor: usize| {
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{tag}+Sample \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor {descriptor} 0 R /DW 1000 /CIDToGIDMap /Identity >>"
        )
        .into_bytes()
    };
    let descriptor = |tag: &str, file: Option<usize>| {
        let file = file.map_or(String::new(), |f| format!("/FontFile2 {f} 0 R"));
        format!(
            "<< /Type /FontDescriptor /FontName /{tag}+Sample /Flags 4 \
             /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 {file} >>"
        )
        .into_bytes()
    };
    let stream = |data: &[u8]| {
        let mut s = format!("<< /Length {} >>\nstream\n", data.len()).into_bytes();
        s.extend_from_slice(data);
        s.extend_from_slice(b"\nendstream");
        s
    };
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 9 0 R >> >> >>"
            .to_vec(),
        stream(content.as_bytes()),
        type0("ABCDEF", 6),                          // 5
        cidfont("ABCDEF", 7),                        // 6
        descriptor("ABCDEF", Some(8)),               // 7
        stream(donor),                               // 8
        type0(tag, 10),                              // 9
        cidfont(tag, 11),                            // 10
        descriptor(tag, own_embedded.then_some(12)), // 11
        stream(own),                                 // 12
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(o);
        pdf.extend_from_slice(b"\nendobj\n");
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

/// The donor (`a b c`, with a (3,1) cmap) and the cmap-less subset (`x y
/// z`, glyph names only).
fn programs() -> (Vec<u8>, Vec<u8>) {
    let donor = truetype::font(
        &[
            Glyph {
                name: ".notdef",
                ink: 0,
            },
            Glyph {
                name: "a",
                ink: 400,
            },
            Glyph {
                name: "b",
                ink: 400,
            },
            Glyph {
                name: "c",
                ink: 400,
            },
        ],
        &[Subtable {
            platform: 3,
            encoding: 1,
            map: vec![
                (u16::from(b'a'), 1),
                (u16::from(b'b'), 2),
                (u16::from(b'c'), 3),
            ],
        }],
    );
    let own = truetype::font(
        &[
            Glyph {
                name: ".notdef",
                ink: 0,
            },
            Glyph {
                name: "x",
                ink: 400,
            },
            Glyph {
                name: "y",
                ink: 400,
            },
            Glyph {
                name: "z",
                ink: 400,
            },
        ],
        &[],
    );
    (donor, own)
}

#[test]
fn test_the_cmapless_subset_reads_its_own_glyph_names() {
    let (donor, own) = programs();
    let doc = PdfDocument::from_bytes(page(&donor, &own)).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        !text.contains("abc"),
        "the second subset's glyphs 1-3 were read through the first subset's cmap; \
         its own program names them x, y, z. Got {text:?}"
    );
    assert!(
        text.contains("xyz"),
        "the second subset's own glyph names are x, y, z. Got {text:?}"
    );
}

#[test]
fn test_a_subset_with_no_program_is_not_read_through_another_subsets_cmap() {
    let (donor, own) = programs();
    let doc = PdfDocument::from_bytes(page_with(&donor, &own, false)).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        !text.contains("abc"),
        "GHIJKL+Sample embeds no program; its glyph ids number a subset of its own, \
         not the first subset's glyphs. Got {text:?}"
    );
}

#[test]
fn test_a_font_of_the_same_tagged_name_lends_its_cmap() {
    // The same tag names the same subset: glyphs 1-3 are `a`, `b`, `c` in
    // both, and the second's program, with no cmap and no usable glyph
    // names, is read through the first's cmap.
    let (donor, _) = programs();
    let nameless = truetype::font(
        &[
            Glyph {
                name: ".notdef",
                ink: 0,
            },
            Glyph {
                name: "g1",
                ink: 400,
            },
            Glyph {
                name: "g2",
                ink: 400,
            },
            Glyph {
                name: "g3",
                ink: 400,
            },
        ],
        &[],
    );
    let doc =
        PdfDocument::from_bytes(page_tagged(&donor, &nameless, true, "ABCDEF")).expect("parse");
    let text = doc.extract_text(0).expect("extract");
    assert!(
        text.contains("abc"),
        "both fonts are the subset ABCDEF+Sample; the cmap of one describes the \
         glyphs of the other. Got {text:?}"
    );
}
