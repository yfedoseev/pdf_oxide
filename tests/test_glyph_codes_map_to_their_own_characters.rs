//! A ToUnicode range whose destination array is written over several lines
//! gives each code of the range its own entry: line breaks are white space
//! between entries, not entries. All text is invented.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A one-page PDF of `content` with `/F1` Helvetica and `fonts` as `/F2`
/// onward, each `(font dict, optional ToUnicode stream)`.
fn page(content: &str, fonts: &[(&str, Option<String>)]) -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        String::new(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut names = "/F1 5 0 R".to_string();
    for (i, (dict, cmap)) in fonts.iter().enumerate() {
        let id = objects.len() + 1;
        names.push_str(&format!(" /F{} {id} 0 R", i + 2));
        match cmap {
            Some(cmap) => {
                objects.push(format!("<< {dict} /ToUnicode {} 0 R >>", id + 1));
                objects.push(format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()));
            },
            None => objects.push(format!("<< {dict} >>")),
        }
    }
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << {names} >> >> >>"
    );
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

fn cmap(body: &str) -> String {
    format!(
        "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n/CMapType 2 def\n\
         1 begincodespacerange <00> <FF> endcodespacerange\n{body}\n\
         endcmap CMapName currentdict /CMap defineresource pop end end"
    )
}

#[test]
fn test_a_range_array_written_over_several_lines_maps_each_code_to_its_own_entry() {
    // Every printable code maps to itself, the destinations six to a line.
    let codes: Vec<String> = (0x20u32..0x7F).map(|c| format!("<{c:04X}>")).collect();
    let lines: Vec<String> = codes.chunks(6).map(|r| r.join(" ")).collect();
    let map = cmap(&format!("1 beginbfrange\n<20> <7E> [\n{}\n] endbfrange", lines.join("\n")));
    let line = "Seven swans swim at 4.30 pm, quietly";
    let pdf = page(
        &format!("BT /F2 12 Tf 72 700 Td ({line}) Tj ET"),
        &[("/Type /Font /Subtype /Type1 /BaseFont /Helvetica", Some(map))],
    );
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert_eq!(doc.extract_text(0).expect("text").trim(), line);
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(md.contains(line), "{md}");
}
