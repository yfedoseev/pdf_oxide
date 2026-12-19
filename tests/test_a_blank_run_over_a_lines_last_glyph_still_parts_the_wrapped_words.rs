//! A tagged paragraph whose first line ends under a blank run drawn over the
//! line's last glyph: the blank is the word space at the wrap, and the
//! paragraph's next line, opening on a bracket, is read after a space. A
//! blank run drawn inside a run of ink, with ink after it on the line, parts
//! nothing; one at the line's last glyph ends the line's last word. Invented
//! text.

use pdf_oxide::PdfDocument;

/// Two tagged paragraphs in 9.5 pt Times. The second's first line ends at
/// x 391.3 under a blank Times-Bold run drawn at `blank_x`; its next line
/// opens with `(group`.
fn page(blank_x: f32) -> Vec<u8> {
    let run = |font: &str, tc: f32, x: f32, y: f32, text: &str| {
        format!("BT /{font} 9.5 Tf {tc} Tc 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut c = String::from("/P <</MCID 0>> BDC\n");
    c += &run(
        "F1",
        0.1864,
        107.26,
        318.44,
        "25. member's own task: means a routine or a seasonal task done by the ",
    );
    c += &run("F1", 0.0, 123.93, 307.79, "member;");
    c += &run("F1", 0.0, 162.45, 307.79, " ");
    c += "EMC\n/P <</MCID 1>> BDC\n";
    c += &run(
        "F1",
        0.1925,
        107.26,
        278.76,
        "26. listed task: means a task of a member of the crew on its own or in a",
    );
    c += &run("F2", 0.0, blank_x, 278.76, " ");
    c += &run("F2", 0.0, 123.93, 268.1, "\\(group");
    c += &run("F1", 0.0, 150.0, 268.1, " of tasks, or a task of a group, that is");
    c += &run(
        "F1",
        0.0,
        123.93,
        257.44,
        "planned by a member of the team, including the team's own task.",
    );
    c += "EMC\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /StructParents 0 /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /StructTreeRoot /K [8 0 R 9 0 R] /ParentTree 10 0 R >>".to_vec(),
        b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>".to_vec(),
        b"<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>".to_vec(),
        b"<< /Nums [0 [8 0 R 9 0 R]] >>".to_vec(),
    ];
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

fn text(blank_x: f32) -> String {
    PdfDocument::from_bytes(page(blank_x))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

/// The blank starts 2.76 pt before the line's end, over its last glyph `a`.
#[test]
fn test_a_blank_over_the_last_glyph_parts_the_words_at_the_wrap() {
    let t = text(388.54);
    assert!(!t.contains("in a(group"), "the words at the wrap glue: {t:?}");
    let words = t.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(words.contains("in a (group"), "{t:?}");
}

/// A blank drawn just past the line's end parts the words; this guards it.
#[test]
fn test_a_blank_past_the_lines_end_parts_the_words_at_the_wrap() {
    let t = text(391.8);
    assert!(!t.contains("in a(group"), "the words at the wrap glue: {t:?}");
}
