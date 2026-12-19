//! No surface emits a Unicode noncharacter.
//!
//! `char::from_u32` returns `Some` for all 66 of them: Rust's `char` is a
//! Unicode *scalar value*, which excludes surrogates and anything above
//! U+10FFFF and nothing else. So a noncharacter arriving at
//! `fallback_char_to_unicode` used to decode to itself and be emitted as
//! ordinary text.
//!
//! **Neither ISO 32000-1 nor any sentence in `docs/spec/pdf.md` settles this.**
//! The governing statements are outside the PDF spec:
//!
//! - Unicode defines a noncharacter as permanently reserved and **never for
//!   interchange** — U+FFFE and U+FFFF in each of the 17 planes, plus the
//!   contiguous run U+FDD0..=U+FDEF.
//! - XML 1.0's `Char` production **excludes them from character data**, so one
//!   of them makes the whole `.html` surface unparseable by any conforming XML
//!   reader. The damage is to the output document, not to the one glyph.
//!
//! The nearest PDF-side licence is §9.10.2's "a conforming reader may supply a
//! mapping of its choosing", which permits the placeholder and does not compel
//! emitting U+FFFF.
//!
//! **On the reported document symptom:** a sweep of the corpus finds no file
//! that emits a noncharacter today, so the fixture here is synthetic and drives
//! the code path directly. The code defect is real independently of whether any
//! document currently reaches it — which is what these tests pin.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::PdfDocument;

/// Identity-H with no `/ToUnicode`, drawing CID 0xFFFF between two words.
///
/// Under Identity-H the code *is* the CID (§9.7.4.2) and there is nothing to
/// map it through, so the decoder reaches the fallback — the one function this
/// issue is about. The surrounding letters take the same path and arrive as
/// themselves, which is what makes them usable as the premise assertion.
fn page_with_a_noncharacter_cid() -> Vec<u8> {
    let mut codes: Vec<u16> = "before".chars().map(|c| c as u16).collect();
    codes.push(0xFFFF);
    codes.extend("after".chars().map(|c| c as u16));
    let hex: String = codes.iter().map(|c| format!("{c:04X}")).collect();
    let content = format!("BT /F1 12 Tf 1 0 0 1 60 700 Tm <{hex}> Tj ET\n");
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /AAAAAA+Test /Encoding /Identity-H \
           /DescendantFonts [6 0 R] >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /AAAAAA+Test \
           /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
           /CIDToGIDMap /Identity /FontDescriptor 7 0 R /DW 600 >>"
            .to_vec(),
        b"<< /Type /FontDescriptor /FontName /AAAAAA+Test /Flags 4 \
           /FontBBox [0 0 1000 1000] /ItalicAngle 0 /Ascent 800 /Descent -200 \
           /CapHeight 700 /StemV 80 >>"
            .to_vec(),
    ])
}

fn build(objs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n".to_vec();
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

/// Unicode's own definition: U+FDD0..=U+FDEF, and U+xFFFE / U+xFFFF in every
/// plane. Written as the two rules rather than as a range, so that U+FFFD —
/// which is assigned, interchangeable, and the character this crate emits to
/// *say* a code was unmappable — is not swept up with them.
fn noncharacters(s: &str) -> Vec<char> {
    s.chars()
        .filter(|c| {
            let u = *c as u32;
            (0xFDD0..=0xFDEF).contains(&u) || (u & 0xFFFE) == 0xFFFE
        })
        .collect()
}

fn all_surfaces(pdf: Vec<u8>) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let o = ConversionOptions::default();
    [
        ("extract_text", doc.extract_text(0).unwrap_or_default()),
        ("to_markdown", doc.to_markdown(0, &o).unwrap_or_default()),
        ("to_html", doc.to_html(0, &o).unwrap_or_default()),
    ]
}

#[test]
fn test_no_surface_emits_a_unicode_noncharacter() {
    let surfaces = all_surfaces(page_with_a_noncharacter_cid());
    // Premise: the real text must arrive, or "no noncharacters" is satisfied by
    // output that lost everything.
    assert!(
        surfaces[0].1.contains("before") && surfaces[0].1.contains("after"),
        "premise: the fixture's text must extract.\nGot: {:?}",
        surfaces[0].1
    );
    for (name, text) in &surfaces {
        let bad = noncharacters(text);
        assert!(
            bad.is_empty(),
            "{name} emitted {} Unicode noncharacter(s) {:?}. They are \
             permanently reserved and never for interchange, and XML 1.0's Char \
             production excludes them from character data — so one of them \
             makes this whole surface unparseable by any conforming XML reader \
            .\nGot: {text:?}",
            bad.len(),
            bad
        );
    }
}

#[test]
fn test_surfaces_agree_about_noncharacters() {
    let surfaces = all_surfaces(page_with_a_noncharacter_cid());
    let counts: Vec<usize> = surfaces
        .iter()
        .map(|(_, t)| noncharacters(t).len())
        .collect();
    assert!(
        counts.iter().all(|c| *c == counts[0]),
        "the three surfaces disagree about noncharacters: {:?} for {:?}",
        counts,
        surfaces.iter().map(|(n, _)| *n).collect::<Vec<_>>()
    );
}

#[test]
fn test_replacement_character_is_not_treated_as_a_noncharacter() {
    // The counter-case, at the surface level rather than the unit level: U+FFFD
    // is one code below U+FFFE and is the opposite of a noncharacter. A guard
    // written as a range instead of as Unicode's two rules would catch it and
    // erase the crate's own way of saying "unmappable".
    assert!(noncharacters("\u{FFFD}").is_empty());
    assert!(noncharacters("\u{FFFC}").is_empty());
    assert_eq!(noncharacters("\u{FFFE}\u{FFFF}\u{FDD0}").len(), 3);
}
