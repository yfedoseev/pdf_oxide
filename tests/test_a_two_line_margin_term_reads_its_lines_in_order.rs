//! A term set in the margin beside a paragraph, broken over two short lines
//! closer together than an em of its small type, reads as its own lines in
//! their order, top first: the second line, longer and so starting further
//! left, does not come first, and the two are not run together. Invented
//! text.

use pdf_oxide::PdfDocument;

/// A line that resumes at x 259 after a term set off in the body, and
/// beside it, right-aligned to x 145.8 in 7.2 pt bold, the margin term
/// `running` 4 pt above that line's baseline over `commentary` 6.5 pt below
/// it, both drawn after the line in its own text object. The next line,
/// starting at x 160, is shown in two pieces, as justified lines often are.
fn page() -> Vec<u8> {
    let content = "BT /F1 9.96 Tf 259.13 409.14 Td \
                   [(, a plain account of the details of the tools. This prac-)] TJ \
                   /F2 7.22 Tf -138.21 4.017 Td [(r)18(unning)] TJ \
                   -13.96 -6.476 Td [(comm)18(entary)] TJ \
                   /F1 9.96 Tf 53.15 -9.496 Td [(tical method is )] TJ \
                   70.39 0 Td [(used in every step before the next one begins, so)] TJ ET\n";
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 520 600] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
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

fn text() -> String {
    PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
#[ignore = "open: a two-line margin term beside a line shown in two pieces reads its lower line first"]
fn test_a_two_line_margin_term_reads_its_lines_in_order() {
    let t = text();
    assert!(
        !t.contains("commentaryrunning") && !t.contains("commentary running"),
        "the lower line is not read first: {t:?}"
    );
    // The note's lines read as lines of their own (or as one), `running`
    // before `commentary`.
    let lines: Vec<&str> = t.lines().map(str::trim).collect();
    let top = lines
        .iter()
        .position(|l| *l == "running" || *l == "running commentary");
    let bottom = lines
        .iter()
        .position(|l| *l == "commentary" || *l == "running commentary");
    assert!(top.is_some() && top <= bottom, "the top line comes first: {t:?}");
}

#[test]
fn test_the_paragraph_beside_a_margin_term_keeps_its_lines() {
    let t = text();
    for line in [
        "a plain account of the details of the tools",
        "used in every step before the next one begins",
    ] {
        assert!(t.contains(line), "{line:?} reads whole: {t:?}");
    }
}
