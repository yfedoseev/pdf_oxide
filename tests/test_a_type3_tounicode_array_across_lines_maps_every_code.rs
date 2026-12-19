//! A Type 3 font's `/ToUnicode` CMap maps every code when its one `bfrange`
//! carries an array of destinations written over many lines, and the font's
//! `/Differences` names are private (`/EX000136`) and resolve to nothing.
//!
//! ISO 32000-1:2008 §9.10.2: "If the font dictionary contains a ToUnicode
//! CMap (see 9.10.3, "ToUnicode CMaps"), use that CMap to convert the
//! character code to Unicode." §9.10.3 allows `srcCode1 srcCode2 [dstString1
//! dstString2 … dstStringm]`: "Consecutive codes starting with srcCode1 and
//! ending with srcCode2 shall be mapped to the destination strings in the
//! array". Nothing there ties an entry to a line; the CMap is PostScript, where
//! a line break is whitespace like any other.
//!
//! A mainframe statement printer writes its text in EBCDIC through one Type 3
//! font: `<01> <FF> [<FFFD> … <0020> … <0061> <0062> …]`, 255 destinations, 8
//! per line. Reading the CMap one line at a time lost the array, the codes
//! fell back to a wrong offset, and a whole page of text came out as `Ī ħ ĵ`
//! letters, where pdftotext, MuPDF and pdfium read the CMap and returned the
//! statement's text.

use pdf_oxide::PdfDocument;

/// The EBCDIC letters and space, the only codes the page uses.
fn ebcdic(code: u8) -> Option<char> {
    let letter = |base: u8, first: char, n: u8| {
        (code >= base && code < base + n).then(|| char::from(first as u8 + (code - base)))
    };
    if code == 0x40 {
        return Some(' ');
    }
    letter(0x81, 'a', 9)
        .or_else(|| letter(0x91, 'j', 9))
        .or_else(|| letter(0xA2, 's', 8))
}

fn statement_page() -> Vec<u8> {
    // One bfrange over the whole byte range, its destinations 8 to a line.
    let mut lines = Vec::new();
    for row in (1u16..=0xFF).step_by(8) {
        let line: String = (row..(row + 8).min(0x100))
            .map(|c| {
                let u = u8::try_from(c)
                    .ok()
                    .and_then(ebcdic)
                    .map_or(0xFFFD, |ch| ch as u32);
                format!("<{u:04X}>")
            })
            .collect();
        lines.push(line);
    }
    let cmap = format!(
        "/CIDInit/ProcSet findresource begin\n12 dict begin begincmap\n\
         /CMapName/Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<00><FF>endcodespacerange\n\
         1 beginbfrange\n<01><FF>[{}]\nendbfrange\n\
         endcmap CMapName currentdict/CMap defineresource pop end end\n",
        lines.join("\n")
    );

    let used: Vec<u8> = (1u8..=0xFF).filter(|&c| ebcdic(c).is_some()).collect();
    let differences: String = used
        .iter()
        .map(|c| format!("{c} /EX{:06} ", u32::from(*c) * 1000))
        .collect();
    let char_procs: String = used
        .iter()
        .map(|c| format!("/EX{:06} 9 0 R ", u32::from(*c) * 1000))
        .collect();
    let widths: String = (1u8..=0xFF)
        .map(|c| if ebcdic(c).is_some() { "500 " } else { "0 " })
        .collect();
    // "hello world" in EBCDIC.
    let content = b"BT /F0 12 Tf 72 700 Td <8885939396 40 A696999384> Tj ET\n";

    let mut pdf = b"%PDF-1.4\n".to_vec();
    let last = 9usize;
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
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F0 5 0 R >> >> >>",
        None,
    );
    obj(&mut pdf, 4, "", Some(content));
    obj(
        &mut pdf,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type3 /Name /C0EX0C40 /FontBBox [0 0 0 0] \
             /FontMatrix [0.0042 0 0 0.0042 0 0] /FirstChar 1 /LastChar 255 \
             /Widths [{widths}] /Encoding << /Differences [{differences}] >> \
             /CharProcs 8 0 R /Resources 6 0 R /ToUnicode 7 0 R >>"
        ),
        None,
    );
    obj(&mut pdf, 6, "<< >>", None);
    obj(&mut pdf, 7, "", Some(cmap.as_bytes()));
    obj(&mut pdf, 8, &format!("<< {char_procs}>>"), None);
    obj(&mut pdf, 9, "", Some(b"500 0 0 0 400 600 d1 0 0 400 600 re f"));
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
fn test_a_type3_tounicode_array_across_lines_maps_every_code() {
    let doc = PdfDocument::from_bytes(statement_page()).expect("open");
    let text = doc.extract_text(0).expect("extract_text");
    assert_eq!(text.trim(), "hello world", "the ToUnicode array was not applied: {text:?}");
}
