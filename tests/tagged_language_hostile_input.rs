//! A document's language tags and text cannot forge or break the language
//! marks the HTML converter puts on blocks.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// "Hello there." (document language), then "Guten Tag." with the given
/// `/Lang` entry and `/ActualText` (a PDF string, or empty).
fn page(lang_entry: &str, actual_text: &str) -> Vec<u8> {
    let bdc = if actual_text.is_empty() {
        "/P <</MCID 1>> BDC".to_string()
    } else {
        format!("/P <</MCID 1 /ActualText {actual_text}>> BDC")
    };
    let content = format!(
        "BT /F1 12 Tf\n\
         /P <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Hello there.) Tj EMC\n\
         {bdc} 1 0 0 1 72 700 Tm (Guten Tag.) Tj EMC\n\
         ET\n"
    );
    build(&Doc {
        content: &content,
        catalog_extra: "/Lang (en)",
        root: "/K [8 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /Document /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                10,
                format!("<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 1 {lang_entry} >>"),
            ),
        ],
        ..Doc::default()
    })
}

fn html(pdf: Vec<u8>) -> String {
    PdfDocument::from_bytes(pdf)
        .unwrap()
        .to_html(0, &ConversionOptions::default())
        .unwrap()
}

fn hex16(s: &str) -> String {
    let mut out = String::from("<FEFF");
    for u in s.encode_utf16() {
        out.push_str(&format!("{u:04X}"));
    }
    out.push('>');
    out
}

#[test]
fn a_well_formed_tag_is_still_used() {
    let out = html(page("/Lang (de-CH)", ""));
    assert!(out.contains("<p lang=\"de-CH\">Guten Tag.</p>"), "{out:?}");
}

#[test]
fn a_tag_that_is_not_a_language_tag_is_dropped() {
    let hostile: Vec<String> = vec![
        "/Lang (en\"><script>alert\\(1\\)</script>)".to_string(),
        format!("/Lang {}", hex16("de\u{E001}en")),
        format!("/Lang {}", hex16("\u{E000}0\u{E001}")),
        "/Lang (de|1)".to_string(),
        "/Lang (de\\nen)".to_string(),
        format!("/Lang ({})", "a".repeat(200)),
        "/Lang (de-)".to_string(),
        "/Lang (d)".to_string(),
        "/Lang (de en)".to_string(),
    ];
    for entry in hostile {
        let out = html(page(&entry, ""));
        assert!(!out.contains("lang="), "{entry}: {out:?}");
        assert!(
            !out.contains("<script") && !out.contains('\u{E000}') && !out.contains('\u{E001}'),
            "{entry}: {out:?}"
        );
        assert!(out.contains("Guten Tag."), "{entry}: the text survives: {out:?}");
    }
}

#[test]
fn private_use_characters_in_the_text_cannot_forge_a_mark() {
    // The run is in German; its text holds the two delimiters around a digit.
    let out = html(page("/Lang (de)", &hex16("x\u{E000}0\u{E001}y")));
    assert!(
        out.contains("<p lang=\"de\">x&#xE000;0&#xE001;y</p>"),
        "text survives as character references and the block keeps its mark: {out:?}"
    );
    assert_eq!(out.matches("lang=").count(), 1, "{out:?}");
    assert!(!out.contains('\u{E000}') && !out.contains('\u{E001}'), "{out:?}");
}

#[test]
fn private_use_characters_in_unmarked_text_survive_without_a_mark() {
    let out = html(page("", &hex16("x\u{E000}0\u{E001}y")));
    assert!(out.contains("x&#xE000;0&#xE001;y"), "{out:?}");
    assert!(!out.contains("lang="), "{out:?}");
}
