//! A Type 0 font's embedded `/Encoding` CMap decides how many bytes each
//! code takes, through its `begincodespacerange`.
//!
//! §9.7.6.2: a show string is segmented by matching its bytes against the
//! CMap's codespace ranges — a byte in a one-byte range is a one-byte code,
//! a byte that begins a two-byte range takes the byte after it. The
//! extractor read the width instead from the ToUnicode CMap (two bytes, if
//! it declared any two-byte code) or from the encoding's *name*
//! (`RKSJ`, `GBK`, `EUC` → a built-in lead-byte table), and an embedded CMap
//! with a mixed codespace — `<20> <7E>` for Latin, `<8140> <9FFC>` for the
//! ideographs, as the Shift-JIS and GBK families are laid out — was read
//! two bytes per code throughout: `A` and the first byte of the ideograph
//! made one code, its second byte and `B` another, and the string decoded
//! to nothing the page shows.
//!
//! The codespace is the authority for segmentation; the ToUnicode CMap is a
//! lookup keyed by the codes it yields.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let encoding_cmap = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CIDSystemInfo << /Registry (Test) /Ordering (Mixed) /Supplement 0 >> def\n\
        /CMapName /Test-Mixed-H def\n/CMapType 1 def\n\
        2 begincodespacerange\n<20> <7E>\n<8140> <9FFC>\nendcodespacerange\n\
        1 begincidrange\n<20> <7E> 1\nendcidrange\n\
        1 begincidchar\n<8140> 200\nendcidchar\n\
        endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend";
    // ToUnicode keyed by the same codes: Latin one byte, the ideograph two.
    let to_unicode = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
        /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
        2 begincodespacerange\n<20> <7E>\n<8140> <9FFC>\nendcodespacerange\n\
        1 beginbfrange\n<20> <7E> <0020>\nendbfrange\n\
        1 beginbfchar\n<8140> <4E00>\nendbfchar\n\
        endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend";
    // `A`, the two-byte ideograph code 0x8140, `B`.
    let content = b"BT /F1 12 Tf 1 0 0 1 72 700 Tm <41 8140 42> Tj ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /MixedSans /Encoding 6 0 R \
           /DescendantFonts [7 0 R] /ToUnicode 8 0 R >>"
            .to_vec(),
        [
            format!("<< /Type /CMap /CMapName /Test-Mixed-H /CIDSystemInfo << /Registry (Test) /Ordering (Mixed) /Supplement 0 >> /Length {} >>\nstream\n", encoding_cmap.len()).into_bytes(),
            encoding_cmap.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MixedSans \
           /CIDSystemInfo << /Registry (Test) /Ordering (Mixed) /Supplement 0 >> \
           /FontDescriptor 9 0 R /DW 600 /CIDToGIDMap /Identity >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", to_unicode.len()).into_bytes(),
            to_unicode.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /FontDescriptor /FontName /MixedSans /Flags 4 /FontBBox [0 -200 1000 900] \
           /ItalicAngle 0 /Ascent 900 /Descent -200 /CapHeight 700 /StemV 80 >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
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

#[test]
fn test_one_byte_and_two_byte_codes_are_read_by_the_codespace() {
    let doc = PdfDocument::from_bytes(page()).expect("opens");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains("A一B"),
        "the codespace makes `A` one byte, the ideograph two, `B` one: {text:?}"
    );
}
