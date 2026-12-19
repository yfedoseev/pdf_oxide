//! Two documents read one after the other in one process, sharing a font,
//! each report the font diagnostics that apply to them and no others.
//!
//! Input: two one-page documents with identical font resources: `/F1`, a
//! non-subset Type0 Identity-H font (`SampleSans`, CIDFontType2, Adobe-
//! Identity, not embedded) with no `/ToUnicode`, and `/F2`, Helvetica.
//! Document A shows CID 0x41 in `/F1`, which can only be read by taking the
//! CID as a Unicode code point. Document B shows text only in `/F2`; `/F1`
//! is in its resources but draws nothing.
//!
//! Expected: both documents report that `SampleSans` has no ToUnicode (each
//! loads the font), and only document A reports that codes of `SampleSans`
//! were read as Unicode code points. ISO 32000-1:2008 §9.10.2: the missing
//! `/ToUnicode` is a property of the font each document carries, while the
//! CID-as-Unicode reading happens only where a code is shown. A font shared
//! through a process-wide cache must not carry document A's guess into
//! document B, nor lose the load diagnostic on a cache hit.

use pdf_oxide::extractors::warnings::Warning;
use pdf_oxide::PdfDocument;

fn document(content: &str) -> Vec<u8> {
    document_with_encoding(content, "/Identity-H")
}

/// [`document`] with the Type0 font's `/Encoding` set to `encoding`.
fn document_with_encoding(content: &str, encoding: &str) -> Vec<u8> {
    document_with(content, encoding, "", &[])
}

/// [`document_with_encoding`] with `type0_extra` added to the Type0 font's
/// dictionary and `more` as objects 9 and on.
fn document_with(content: &str, encoding: &str, type0_extra: &str, more: &[String]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 8 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /SampleSans /Encoding {encoding} \
             /DescendantFonts [6 0 R] {type0_extra} >>"
        ),
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /SampleSans \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
         /FontDescriptor 7 0 R /DW 1000 >>"
            .to_string(),
        "<< /Type /FontDescriptor /FontName /SampleSans /Flags 32 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    objects.extend(more.iter().cloned());
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// The document's warnings about `SampleSans` after extracting page 0.
fn font_warnings(pdf: Vec<u8>) -> Vec<Warning> {
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    doc.extract_text(0).expect("extract");
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("SampleSans"))
        .collect()
}

fn is_guess(w: &Warning) -> bool {
    w.message.contains("read as Unicode")
}

#[test]
fn test_each_document_reports_only_its_own_font_diagnostics() {
    let a = font_warnings(document(
        "BT /F1 24 Tf 72 700 Td <0041> Tj ET\nBT /F2 12 Tf 72 600 Td (Body) Tj ET",
    ));
    assert!(
        a.iter().any(is_guess),
        "document A reads CID 0x41 as U+0041, a guess it reports; got {a:?}"
    );
    assert!(
        a.iter().any(|w| !is_guess(w)),
        "document A loads a Type0 font with no ToUnicode and reports it; got {a:?}"
    );

    let b = font_warnings(document("BT /F2 12 Tf 72 600 Td (Body) Tj ET"));
    assert!(
        !b.iter().any(is_guess),
        "document B shows no code in SampleSans, so it read none as Unicode; the \
         report came from document A through the shared font. Got {b:?}"
    );
    assert!(
        b.iter().any(|w| !is_guess(w)),
        "document B loads SampleSans too, which has no ToUnicode; the load \
         diagnostic was lost when the font came from the cache. Got {b:?}"
    );
}

/// A Type0 font whose `/Encoding` names no CMap of Table 118 is reported in
/// every document that loads it, the second served from the process-wide
/// font cache included.
#[test]
fn test_an_unknown_predefined_cmap_is_reported_in_each_document_using_the_font() {
    let unknown = |pdf: Vec<u8>| {
        let doc = PdfDocument::from_bytes(pdf).expect("parse");
        doc.extract_text(0).expect("extract");
        doc.structured_warnings().into_iter().any(|w| {
            w.message
                .contains("/Sample-Unknown-H is not one of the predefined")
        })
    };
    let pdf = || document_with_encoding("BT /F2 12 Tf 72 600 Td (Body) Tj ET", "/Sample-Unknown-H");
    assert!(unknown(pdf()), "the document that parses the font reports it");
    assert!(unknown(pdf()), "a document served the font from the cache reports it too");
}

fn stream_object(data: &str) -> String {
    format!("<< /Length {} >>\nstream\n{data}\nendstream", data.len())
}

/// The messages of the document's warnings after extracting page 0.
fn messages(pdf: Vec<u8>) -> Vec<String> {
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    doc.extract_text(0).expect("extract");
    doc.structured_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect()
}

/// A ToUnicode CMap that maps more codes than are read (three full
/// two-byte ranges, past the read budget) is reported in every document
/// that uses the font, the second sharing the parsed map through the caches.
#[test]
fn test_a_cut_tounicode_cmap_is_reported_in_each_document_using_the_font() {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                /CMapName /Sample-UCS def\n/CMapType 2 def\n\
                1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                3 beginbfrange\n<0000> <FFFF> <4E00>\n<0000> <FFFF> <4E00>\n\
                <0000> <FFFF> <4E00>\nendbfrange\n\
                endcmap CMapName currentdict /CMap defineresource pop end end";
    let pdf = || {
        document_with(
            "BT /F1 24 Tf 72 700 Td <0041> Tj ET",
            "/Identity-H",
            "/ToUnicode 9 0 R",
            &[stream_object(cmap)],
        )
    };
    let cut = |m: &Vec<String>| {
        m.iter()
            .any(|w| w.contains("SampleSans") && w.contains("maps more codes than are read"))
    };
    assert!(cut(&messages(pdf())), "the document that parses the CMap reports it");
    assert!(cut(&messages(pdf())), "a document sharing the parsed CMap reports it too");
}

/// An embedded Encoding CMap with more notdef mappings than are read is
/// reported in every document that loads the font, the second served from
/// the process-wide font cache included.
#[test]
fn test_an_embedded_cmap_with_too_many_notdef_mappings_is_reported_in_each_document() {
    let mut notdef = String::new();
    for code in 0..4097u32 {
        notdef.push_str(&format!("<{code:04X}> 1\n"));
    }
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
         /CMapName /Sample-Notdef-H def\n/CMapType 1 def\n\
         1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
         1 begincidrange\n<0000> <FFFF> 0\nendcidrange\n\
         4097 beginnotdefchar\n{notdef}endnotdefchar\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    );
    let pdf = || {
        document_with("BT /F2 12 Tf 72 600 Td (Body) Tj ET", "9 0 R", "", &[stream_object(&cmap)])
    };
    let cut = |m: &Vec<String>| {
        m.iter()
            .any(|w| w.contains("SampleSans") && w.contains("notdef mappings; the first"))
    };
    assert!(cut(&messages(pdf())), "the document that parses the CMap reports it");
    assert!(
        cut(&messages(pdf())),
        "a document served the font from the cache reports it too"
    );
}
