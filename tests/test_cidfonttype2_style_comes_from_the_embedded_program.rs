//! A Type0 / CIDFontType2 font whose descriptor says nothing about weight
//! or slant takes them from the embedded program's own tables.
//!
//! Several document-production tools export text as Type0 + CIDFontType2 +
//! `FontFile2` with anonymised names (`/CIDFont+F1`, `/CIDFont+F2`) and a
//! descriptor of `/Flags 6`, no `/FontWeight`, `/ItalicAngle 0`: regular,
//! bold and italic faces are distinguishable only inside the programs
//! (`OS/2.usWeightClass`, `fsSelection`, `head.macStyle`). Every span from
//! such a file reported `is_bold = false`, `is_italic = false`, so all
//! emphasis on the page was lost, while a simple TrueType font with the
//! same program was read correctly.
//!
//! ISO 32000-1:2008 §9.8.2, Table 122: `/FontWeight` and `/Flags` are
//! optional. When the descriptor is silent, the program is the face that is
//! actually drawn and its tables are the evidence.
//!
//! Of those tables, OS/2 decides when the program has one: `fsSelection`
//! and `head.macStyle` are meant to agree, and where a producer leaves them
//! contradicting each other (`usWeightClass` 400 and `fsSelection` REGULAR,
//! but the `macStyle` bold bit set) OS/2 is the authority, as OpenType
//! specifies. Reading either bit as bold marked a regular face bold.

use pdf_oxide::layout::FontWeight;
use pdf_oxide::PdfDocument;

const REGULAR: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");
const BOLD: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans-Bold.ttf");

/// Two lines, each in its own anonymised Type0 font: line 1 embeds the
/// regular program, line 2 the bold one. Both descriptors are `/Flags 6`
/// with no `/FontWeight`.
fn two_faces() -> Vec<u8> {
    faces(REGULAR, BOLD)
}

/// [`two_faces`] with the programs given.
fn faces(first: &[u8], second: &[u8]) -> Vec<u8> {
    let cmap: &[u8] = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
        1 begincodespacerange <0000> <ffff> endcodespacerange\n\
        1 beginbfrange <0001> <0003> <0041> endbfrange\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let content: &[u8] = b"BT /F1 12 Tf 40 150 Td <000100020003> Tj ET\n\
                           BT /F2 12 Tf 40 100 Td <000100020003> Tj ET\n";
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let last = 13usize;
    let mut off = vec![0usize; last + 1];
    let mut obj = |pdf: &mut Vec<u8>, id: usize, dict: &str, data: Option<&[u8]>| {
        off[id] = pdf.len();
        match data {
            None => pdf.extend_from_slice(format!("{id} 0 obj\n{dict}\nendobj\n").as_bytes()),
            Some(d) => {
                pdf.extend_from_slice(
                    format!("{id} 0 obj\n<< {dict} /Length {} >>\nstream\n", d.len()).as_bytes(),
                );
                pdf.extend_from_slice(d);
                pdf.extend_from_slice(b"\nendstream\nendobj\n");
            },
        }
    };
    obj(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>", None);
    obj(&mut pdf, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>", None);
    obj(
        &mut pdf,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 9 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    // (Type0, CIDFont, descriptor, FontFile2, name, program)
    for (t0, cid, desc, file, name, program) in [
        (5, 6, 7, 8, "CIDFont+F1", first),
        (9, 10, 11, 12, "CIDFont+F2", second),
    ] {
        obj(
            &mut pdf,
            t0,
            &format!(
                "<< /Type /Font /Subtype /Type0 /BaseFont /{name} /Encoding /Identity-H \
                 /DescendantFonts [{cid} 0 R] /ToUnicode 13 0 R >>"
            ),
            None,
        );
        obj(
            &mut pdf,
            cid,
            &format!(
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{name} \
                 /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                 /DW 600 /CIDToGIDMap /Identity /FontDescriptor {desc} 0 R >>"
            ),
            None,
        );
        obj(
            &mut pdf,
            desc,
            &format!(
                "<< /Type /FontDescriptor /FontName /{name} /Flags 6 \
                 /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 \
                 /CapHeight 700 /StemV 80 /FontFile2 {file} 0 R >>"
            ),
            None,
        );
        obj(&mut pdf, file, "", Some(program));
    }
    obj(&mut pdf, 13, "", Some(cmap));
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", last + 1).as_bytes());
    for id in 1..=last {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", off[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", last + 1)
            .as_bytes(),
    );
    pdf
}

#[test]
fn test_bold_program_behind_a_styleless_descriptor_reports_bold() {
    let doc = PdfDocument::from_bytes(two_faces()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let f2 = spans
        .iter()
        .find(|s| s.font_name.contains("F2"))
        .unwrap_or_else(|| panic!("no span in the bold face: {spans:?}"));
    assert_eq!(f2.text.trim(), "ABC");
    assert!(
        f2.font_weight == FontWeight::Bold,
        "the embedded program is Bold (OS/2 weight 700, fsSelection BOLD): {f2:?}"
    );
    assert!(!f2.is_italic, "an upright bold face is not italic");
}

#[test]
fn test_regular_program_behind_the_same_descriptor_stays_regular() {
    // The control: the same descriptor over the regular program must not
    // pick up a weight from anywhere.
    let doc = PdfDocument::from_bytes(two_faces()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let f1 = spans
        .iter()
        .find(|s| s.font_name.contains("F1"))
        .expect("regular span");
    assert_eq!(f1.font_weight, FontWeight::Normal, "regular program reads regular: {f1:?}");
    assert!(!f1.is_italic);
}

#[test]
fn test_chars_carry_the_same_weight_as_spans() {
    let doc = PdfDocument::from_bytes(two_faces()).expect("open");
    let chars = doc.extract_chars(0).expect("chars");
    let (bold, regular): (Vec<_>, Vec<_>) = chars.iter().partition(|c| c.origin_y < 125.0);
    assert!(!bold.is_empty() && !regular.is_empty(), "both lines extracted");
    assert!(bold.iter().all(|c| c.font_weight == FontWeight::Bold), "bold line: {bold:?}");
    assert!(regular.iter().all(|c| c.font_weight == FontWeight::Normal));
}

/// The program with its `head.macStyle` bold bit set and nothing else
/// changed: OS/2 still says weight 400, REGULAR.
fn with_mac_style_bold(program: &[u8]) -> Vec<u8> {
    let mut out = program.to_vec();
    let tables = u16::from_be_bytes([out[4], out[5]]) as usize;
    for i in 0..tables {
        let entry = 12 + 16 * i;
        if &out[entry..entry + 4] == b"head" {
            let offset = u32::from_be_bytes([
                out[entry + 8],
                out[entry + 9],
                out[entry + 10],
                out[entry + 11],
            ]) as usize;
            out[offset + 45] |= 1;
        }
    }
    out
}

#[test]
fn test_a_regular_os2_wins_over_a_contradicting_mac_style_bold_bit() {
    let contradicting = with_mac_style_bold(REGULAR);
    let doc = PdfDocument::from_bytes(faces(&contradicting, BOLD)).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let first = spans
        .iter()
        .find(|s| s.font_name.contains("F1"))
        .expect("line 1");
    assert_eq!(
        first.font_weight,
        FontWeight::Normal,
        "OS/2 says weight 400 and REGULAR; macStyle's bold bit contradicts it: {first:?}"
    );
    let second = spans
        .iter()
        .find(|s| s.font_name.contains("F2"))
        .expect("line 2");
    assert_eq!(second.font_weight, FontWeight::Bold, "the bold program still reads bold");
}
